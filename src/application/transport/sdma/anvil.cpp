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

#include "mori/application/transport/sdma/anvil.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

#include "mori/application/transport/sdma/sdma_doorbell.hpp"
#include "mori/utils/env_utils.hpp"
#include "mori/utils/mori_log.hpp"
namespace anvil {

namespace {

// MORI_SDMA_ALIGN_DEVICE_DOORBELL=1: on a driver without ee1379e6d7da, park the
// queues of an odd engine whose doorbell a kernel cannot ring (see
// KernelCanRingSdmaDoorbell) until KFD hands out one it can. It holds up to four of
// the engine's slots while connect() builds the link, so it is opt-in.
bool alignDeviceDoorbell() {
  static const bool on = mori::env::IsEnvVarEnabled("MORI_SDMA_ALIGN_DEVICE_DOORBELL");
  return on;
}

#define CHECK_HSA_ERROR(cmd)                                                                 \
  do {                                                                                       \
    if (auto s = (cmd); s != HSA_STATUS_SUCCESS) {                                           \
      const char* hsa_err_msg;                                                               \
      hsa_status_string(s, &hsa_err_msg);                                                    \
      throw std::runtime_error{std::string("HSA error at " __FILE__ ":") +                   \
                               std::to_string(__LINE__) + std::string(" - ") + hsa_err_msg}; \
    }                                                                                        \
  } while (0)

// `call` is evaluated ONCE, into _st. It used to appear twice -- in the test and
// again in the error message -- so every failure ran the KFD call a second time:
// hsaKmtAllocMemory leaked the first block, hsaKmtFreeMemory double-freed,
// hsaKmtCreateQueueExt asked for a second queue, and the code printed was the
// RETRY's, which need not equal the one that actually failed.
#define CHECK_HSAKMT_SUCCESS(call, msg)                                                   \
  do {                                                                                    \
    const HSAKMT_STATUS _st = (call);                                                     \
    if (_st != HSAKMT_STATUS_SUCCESS) {                                                   \
      std::cout << "ERROR code: " << std::dec << _st << " " << msg << " (File: " __FILE__ \
                << ", Line: " << __LINE__ << ")" << std::endl;                            \
      exit(EXIT_FAILURE);                                                                 \
    }                                                                                     \
  } while (0)

// MI308X xGMI SDMA engines; 0 is the general engine and keeps loopback and host
// copies. KFD exposes 8 user-queue slots per engine on gfx942.
constexpr std::array<uint32_t, 3> kMi308xXgmiEngines = {2u, 4u, 6u};
constexpr int kMi308xQueuesPerEngine = 8;

// HSA agents
std::vector<hsa_agent_t> cpuAgents_;
std::vector<hsa_agent_t> gpuAgents_;

hsa_status_t rocm_hsa_agent_callback(hsa_agent_t agent, hsa_device_type_t target_device_type,
                                     [[maybe_unused]] void* vector) {
  std::vector<hsa_agent_t>* agents = static_cast<std::vector<hsa_agent_t>*>(vector);
  hsa_device_type_t device_type{};
  hsa_status_t status{hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type)};
  if (status != HSA_STATUS_SUCCESS) {
    printf("Failure to get device type: 0x%x", status);
    return status;
  }
  if (device_type == target_device_type) {
    agents->push_back(agent);
  }
  return status;
}

hsa_status_t rocm_hsa_gpu_agent_callback(hsa_agent_t agent, [[maybe_unused]] void* context) {
  return rocm_hsa_agent_callback(agent, HSA_DEVICE_TYPE_GPU, context);
}
hsa_status_t rocm_hsa_cpu_agent_callback(hsa_agent_t agent, [[maybe_unused]] void* context) {
  return rocm_hsa_agent_callback(agent, HSA_DEVICE_TYPE_CPU, context);
}

void SetUpKFD() {
  CHECK_HSAKMT_SUCCESS(hsaKmtOpenKFD(), "hsaKmtOpenKFD() failed!");
  HsaSystemProperties m_SystemProperties;
  memset(&m_SystemProperties, 0, sizeof(m_SystemProperties));
  CHECK_HSAKMT_SUCCESS(hsaKmtAcquireSystemProperties(&m_SystemProperties), "Failed!");
}

// void SetUpKFD(uint32_t targetDevice) {
//     HsaNodeProperties m_node_props;
//     CHECK_HSAKMT_SUCCESS(hsaKmtGetNodeProperties(targetDevice, &m_node_props), "Failed!");
//     std::cout << "Num of PCIe SDMA Queues: " << m_node_props.NumSdmaEngines << std::endl;
//     std::cout << "Num of XGMI SDMA Queues: " << m_node_props.NumSdmaXgmiEngines << std::endl;
//     std::cout << "Device Id: " << m_node_props.DeviceId << std::endl;
// }

void CloseKFD() { (void)hsaKmtCloseKFD(); }

// PCI bus id ("domain:bus:dev.func") of a HIP device ordinal.
// Optionally returns the domain.
uint32_t getBusId(int deviceId, uint32_t* pdomain = nullptr) {
  // On most systems, the PCI bus ID comes back as in the 0000:00:00.0
  // format. Still need to allocate proper space in case PCI domain goes
  // higher.
  char busId[] = "00000000:00:00.0";
  CHECK_HIP_ERROR(hipDeviceGetPCIBusId(busId, sizeof(busId), deviceId));
  uint32_t domain = 0, bus = 0, dev = 0, func = 0;
  if (std::sscanf(busId, "%x:%x:%x.%x", &domain, &bus, &dev, &func) != 4) {
    MORI_APP_ERROR("Failed to parse PCI bus ID for device {}", deviceId);
    return ~0u;
  }
  if (pdomain) *pdomain = domain;
  return ((bus & 0xFF) << 8) | ((dev & 0x1F) << 3) | (func & 0x7);
}

std::tuple<uint32_t, uint32_t, bool> locIdAndDomainForNode(int node) {
  char path[128];
  snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
  std::ifstream f(path);
  if (!f.is_open()) return std::tuple{0, 0, false};
  uint32_t locId = ~0u, domain = ~0u;
  std::string key, valStr;
  // Read tokens as strings: some KFD properties (e.g. hive_id) are 64-bit values
  // that would fail a numeric extraction and abort the scan early.
  while (f >> key >> valStr) {
    if (key == "location_id")
      locId = std::strtol(valStr.c_str(), nullptr, 0);
    else if (key == "domain")
      domain = std::strtol(valStr.c_str(), nullptr, 0);
  }
  return std::tuple{locId, domain, true};
}

// "name value" pairs of a KFD sysfs properties file. Empty if the file is missing,
// or if KFD refuses the read (EPERM) because it belongs to a GPU the device cgroup
// keeps from this process.
std::unordered_map<std::string, uint64_t> readKfdProperties(std::istream& in) {
  std::unordered_map<std::string, uint64_t> props;
  std::string key, val;
  while (in >> key >> val) props[key] = std::strtoull(val.c_str(), nullptr, 0);
  return props;
}

std::unordered_map<std::string, uint64_t> readKfdProperties(const std::string& path) {
  std::ifstream f(path);
  return readKfdProperties(f);
}

std::string kfdNodePath(int node) {
  return "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node);
}

uint64_t kfdNodeProperty(int node, const char* name) {
  auto props = readKfdProperties(kfdNodePath(node) + "/properties");
  auto it = props.find(name);
  return it == props.end() ? 0 : it->second;
}

// gpu_id has its own file, not a properties line; 0 for a CPU node.
uint64_t kfdGpuId(int node) {
  std::ifstream f(kfdNodePath(node) + "/gpu_id");
  uint64_t id = 0;
  f >> id;
  return id;
}

struct KfdLink {
  int nodeTo;
  uint32_t recSdmaEngIdMask;
};

// io_links then p2p_links, as libhsakmt lists them, in sysfs node ids. A node's
// own io_links stay readable even to GPUs this process cannot open, which
// libhsakmt drops. A link KFD gates on such a GPU (a p2p link carries the peer's
// device) reads as EPERM and is skipped, as libhsakmt skips it.
std::vector<KfdLink> kfdLinks(int node) {
  std::vector<KfdLink> links;
  for (const char* dir : {"io_links", "p2p_links"}) {
    for (int i = 0;; ++i) {
      std::ifstream f(kfdNodePath(node) + "/" + dir + "/" + std::to_string(i) + "/properties");
      if (!f.is_open()) break;
      auto props = readKfdProperties(f);
      if (props.empty()) continue;
      links.push_back({static_cast<int>(props["node_to"]),
                       static_cast<uint32_t>(props["recommended_sdma_engine_id_mask"])});
    }
  }
  return links;
}

// libhsakmt numbers only the nodes this process can open, 0..NumNodes-1, so in a
// container given some of the host's GPUs its ids are not the sysfs ones. Match
// the GPU by gpu_id.
uint32_t hsakmtNodeForKfdNode(int node) {
  const uint64_t gpuId = kfdGpuId(node);
  HsaSystemProperties sys{};
  if (gpuId != 0 && hsaKmtAcquireSystemProperties(&sys) == HSAKMT_STATUS_SUCCESS) {
    for (uint32_t n = 0; n < sys.NumNodes; ++n) {
      HsaNodeProperties props{};
      if (hsaKmtGetNodeProperties(n, &props) == HSAKMT_STATUS_SUCCESS && props.KFDGpuID == gpuId)
        return n;
    }
  }
  // Exit like a failed hsaKmt call in SdmaQueue: shmem would catch an exception
  // and blame the network, and cco cannot propagate one into Python.
  MORI_APP_ERROR("SDMA: no libhsakmt node has the gpu_id of KFD node {}", node);
  exit(EXIT_FAILURE);
}

// Test hook, MORI_SDMA_TEST_START=<bytes>: NOP the new queue from the host until its 64-bit ring
// pointers reach <bytes>, so tests reach the next 2^32 multiple in seconds. Any failure exits.
void fastForwardForTest(HsaQueueResource& q, void* ring) {
  const char* env = std::getenv("MORI_SDMA_TEST_START");
  if (env == nullptr || *env == '\0') return;
  char* endp = nullptr;
  errno = 0;
  const uint64_t target = std::strtoull(env, &endp, 0) & ~3ull;
  if (errno != 0 || endp == env || *endp != '\0') {
    MORI_APP_ERROR("MORI_SDMA_TEST_START={} is not a byte count", env);
    std::exit(EXIT_FAILURE);
  }
  volatile uint64_t* wptr = reinterpret_cast<volatile uint64_t*>(q.Queue_write_ptr_aql);
  volatile uint64_t* rptr = reinterpret_cast<volatile uint64_t*>(q.Queue_read_ptr_aql);
  volatile uint64_t* doorbell = reinterpret_cast<volatile uint64_t*>(q.Queue_DoorBell_aql);
  // One NOP packet per lap of at most 64 KiB (its COUNT skips the rest), three laps per doorbell.
  constexpr uint64_t kLap = 65536;
  constexpr uint64_t kRingDwords = SDMA_QUEUE_SIZE / sizeof(uint32_t);
  static_assert(kLap / 4 - 1 <= 0x3fff && SDMA_QUEUE_SIZE % kLap == 0 && 3 * kLap < SDMA_QUEUE_SIZE,
                "a lap is one NOP packet; three fit in the ring");
  uint64_t at = *wptr;
  while (at < target) {
    const uint64_t end = std::min(target, at + 3 * kLap - (at % kLap));
    for (uint64_t a = at; a < end;) {
      const uint64_t next = std::min(end, a + kLap - (a % kLap));
      static_cast<uint32_t*>(ring)[(a / 4) % kRingDwords] =
          static_cast<uint32_t>((next - a) / 4 - 1) << 16;  // SDMA_OP_NOP, COUNT
      a = next;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *wptr = end;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *doorbell = end;
    for (uint64_t spin = 0; *rptr < end; ++spin) {
      if (spin == (1ull << 30)) {
        MORI_APP_ERROR("SDMA test fast-forward stuck: rptr {} wptr {}", (uint64_t)*rptr, end);
        std::exit(EXIT_FAILURE);
      }
    }
    at = end;
  }
  MORI_APP_WARN("SDMA test fast-forward: queue {} at rptr {} wptr {}", q.QueueId, (uint64_t)*rptr,
                (uint64_t)*wptr);
}

// Allocates the ring and asks KFD for a queue on `engineId`. On failure the ring is
// freed again and null returned; `*status` says why.
void* createQueue(uint32_t hsakmtNodeId, uint32_t engineId, HsaQueueResource* queue,
                  HSAKMT_STATUS* status) {
  // Allocate SDMA queue buffer on device side, requires ExecuteAccess
  HsaMemFlags memFlags = {};
  memFlags.ui32.NonPaged = 1;
  memFlags.ui32.HostAccess = 1;
  memFlags.ui32.PageSize = HSA_PAGE_SIZE_4KB;
  memFlags.ui32.NoNUMABind = 1;
  memFlags.ui32.ExecuteAccess = 1;
  memFlags.ui32.Uncached = 1;

  void* buffer = nullptr;
  CHECK_HSAKMT_SUCCESS(hsaKmtAllocMemory(hsakmtNodeId, SDMA_QUEUE_SIZE, memFlags, &buffer),
                       "Failed");
  CHECK_HSAKMT_SUCCESS(hsaKmtMapMemoryToGPU(buffer, SDMA_QUEUE_SIZE, NULL), "Failed");

  memset(queue, 0, sizeof(HsaQueueResource));
  *status =
      hsaKmtCreateQueueExt(hsakmtNodeId, HSA_QUEUE_SDMA_BY_ENG_ID, 100, HSA_QUEUE_PRIORITY_MAXIMUM,
                           engineId, buffer, SDMA_QUEUE_SIZE, nullptr, queue);
  if (*status != HSAKMT_STATUS_SUCCESS) {
    CHECK_HSAKMT_SUCCESS(hsaKmtUnmapMemoryToGPU(buffer), "Failed");
    CHECK_HSAKMT_SUCCESS(hsaKmtFreeMemory(buffer, SDMA_QUEUE_SIZE), "Failed");
    return nullptr;
  }
  fastForwardForTest(*queue, buffer);
  return buffer;
}

}  // namespace

SdmaQueue::SdmaQueue(uint32_t hsakmtNodeId, uint32_t engineId) {
  HSAKMT_STATUS status;
  queueBuffer_ = createQueue(hsakmtNodeId, engineId, &queue_, &status);
  CHECK_HSAKMT_SUCCESS(status, "Failed");
  engineId_ = engineId;
  initDeviceHandle();
}

std::unique_ptr<SdmaQueue> SdmaQueue::tryCreate(uint32_t hsakmtNodeId, uint32_t engineId,
                                                HSAKMT_STATUS* status) {
  HsaQueueResource queue;
  void* buffer = createQueue(hsakmtNodeId, engineId, &queue, status);
  if (buffer == nullptr) return nullptr;
  std::unique_ptr<SdmaQueue> q(new SdmaQueue());
  q->queueBuffer_ = buffer;
  q->queue_ = queue;
  q->engineId_ = engineId;
  q->initDeviceHandle();
  return q;
}

void SdmaQueue::initDeviceHandle() {
  // Populate Device Handle
  // TODO uncached
  CHECK_HIP_ERROR(hipMalloc(&deviceHandle_, sizeof(SdmaQueueDeviceHandle)));
  CHECK_HIP_ERROR(
      hipExtMallocWithFlags((void**)&cachedWptr_, sizeof(uint64_t), hipDeviceMallocUncached));
  CHECK_HIP_ERROR(
      hipExtMallocWithFlags((void**)&committedWptr_, sizeof(uint64_t), hipDeviceMallocUncached));

  uint64_t cachedWptr = (uint64_t)*(queue_.Queue_write_ptr_aql);
  uint64_t committedWptr = (uint64_t)*(queue_.Queue_write_ptr_aql);
  SdmaQueueDeviceHandle handle = {
      .queueBuf = static_cast<uint32_t*>(queueBuffer_),
      .rptr = queue_.Queue_read_ptr_aql,
      .wptr = queue_.Queue_write_ptr_aql,
      .doorbell = queue_.Queue_DoorBell_aql,
      .cachedWptr = cachedWptr_,
      .committedWptr = committedWptr_,
      .cachedHwReadIndex = (uint64_t)*(queue_.Queue_read_ptr_aql),
  };

  CHECK_HIP_ERROR(
      hipMemcpy(deviceHandle_, &handle, sizeof(SdmaQueueDeviceHandle), hipMemcpyHostToDevice));
  CHECK_HIP_ERROR(hipMemcpy(cachedWptr_, &cachedWptr, sizeof(uint64_t), hipMemcpyHostToDevice));
  CHECK_HIP_ERROR(
      hipMemcpy(committedWptr_, &committedWptr, sizeof(uint64_t), hipMemcpyHostToDevice));
}

SdmaQueue::~SdmaQueue() {
  CHECK_HSAKMT_SUCCESS(hsaKmtDestroyQueue(queue_.QueueId), "Failed to destroy queue.");
  CHECK_HIP_ERROR(hipFree(deviceHandle_));
  CHECK_HIP_ERROR(hipFree(cachedWptr_));
  CHECK_HIP_ERROR(hipFree(committedWptr_));
  CHECK_HSAKMT_SUCCESS(hsaKmtUnmapMemoryToGPU(queueBuffer_), "Failed");
  CHECK_HSAKMT_SUCCESS(hsaKmtFreeMemory(queueBuffer_, SDMA_QUEUE_SIZE), "Failed");
}

SdmaQueueDeviceHandle* SdmaQueue::deviceHandle() const { return deviceHandle_; }

AnvilLib::~AnvilLib() {
  for (auto& p : sdma_channels_) {
    p.second.clear();
  }
  queue_pools_.clear();
  CloseKFD();
  hsa_shut_down();
}

void AnvilLib::init() {
  std::call_once(init_flag, []() {
    //   std::atexit(CloseKFD); // Register cleanup

    // HSA
    hsa_status_t status{hsa_init()};
    if (status != HSA_STATUS_SUCCESS) {
      printf("Failure to open HSA connection: 0x%x", status);
      // return 1;
    }
    status = hsa_iterate_agents(&rocm_hsa_gpu_agent_callback, &gpuAgents_);
    if (status != HSA_STATUS_SUCCESS && status != HSA_STATUS_INFO_BREAK) {
      printf("Failure to iterate HSA agents: 0x%x", status);
      // return 1;
    }
    status = hsa_iterate_agents(&rocm_hsa_cpu_agent_callback, &cpuAgents_);
    if (status != HSA_STATUS_SUCCESS && status != HSA_STATUS_INFO_BREAK) {
      printf("Failure to iterate HSA agents: 0x%x", status);
      // return 1;
    }

    SetUpKFD();
  });
}

// Map a HIP device ordinal to its KFD node id, the id connect() takes.
/*static*/ uint32_t AnvilLib::nodeForHipDevice(int hipDev) {
  int node = kfdNodeIdForHipDevice(hipDev);
  if (node < 0)
    throw std::runtime_error("SDMA: no KFD node for HIP device " + std::to_string(hipDev));
  return static_cast<uint32_t>(node);
}

/*static*/ uint32_t AnvilLib::hsakmtNodeForHipDevice(int hipDev) {
  return hsakmtNodeForKfdNode(static_cast<int>(nodeForHipDevice(hipDev)));
}

// Resolve the KFD topology node id of the given HIP device WITHOUT initializing HSA.
/*static*/ int AnvilLib::kfdNodeIdForHipDevice(int hipDev) {
  uint32_t wantDomain = 0, wantLocId = getBusId(hipDev, &wantDomain);
  // N in /sys/class/kfd/kfd/topology/nodes/N is the counter the KFD driver
  // assigns while walking topology_device_list (kfd_build_sysfs_node_tree in
  // kfd_topology.c: kobject "%d", i++). It's the enumeration index, not a
  // sparse gpu_id/domain, so node ids are always contiguous 0..N-1 (CPU NUMA
  // nodes occupy the low indices). Stop at the first missing directory.
  for (int node = 0;; node++) {
    auto [locId, domain, valid] = locIdAndDomainForNode(node);
    if (!valid) break;
    if (locId == wantLocId && domain == wantDomain) {
      return node;
    }
  }
  return -1;
}

bool AnvilLib::connect(int srcNode, int dstNode, int numChannels) {
  std::lock_guard<std::mutex> lock(channels_mutex_);
  // Spread the channels across the engines recommended for this peer link. On
  // MI350 the mask typically reports 2 engines per peer; on platforms with a
  // single recommended engine all channels share it.
  std::vector<uint32_t> engines;
  engines.reserve(2);
  if (srcNode == dstNode) {
    // Loopback has no self io_link, so KFD recommends no engine. On gfx1250 each
    // engine holds only 6 queues and ROCr's blit queues already sit on the low
    // ones, so pinning every loopback channel to engine 0 hits NO_MEMORY at the
    // sixth channel; spread over the CPU-link engines (all 16 there) instead.
    // Other archs are not engine-0-bound for loopback (gfx950: 8 queues/engine,
    // only engines 0-1 general) and regress if a channel lands on a busy engine,
    // so keep them pinned to engine 0. Some gfx1250 GPUs report no CPU link at all
    // (two of four on HELIOS), so they take the engines of their peer links instead.
    if (isGfx1250(srcNode)) {
      uint32_t mask = getHostLinkEngineMask(srcNode);
      if (!mask) mask = getAnyLinkEngineMask(srcNode);
      for (uint32_t b = 0; b < 32; ++b) {
        if (mask & (1u << b)) engines.push_back(b);
      }
    }
    if (engines.empty()) engines.push_back(0);
  } else {
    uint32_t mask = getRecommendedEngineMask(srcNode, dstNode);
    for (uint32_t b = 0; b < 32; ++b) {
      if (mask & (1u << b)) engines.push_back(b);
    }
    // amdkfd recommends one engine per peer link only on a bare-metal, single-partition,
    // 8-GPU hive (kfd_set_recommended_sdma_engines). Otherwise (an SR-IOV VF under any
    // hypervisor, a hive of another size) it reports every xGMI engine: 14 on a GPU with 16
    // SDMA engines in SPX mode. Round-robin over that puts channel 1 on an odd engine, where
    // a copy started by a doorbell written from device code never runs. The static OAM table
    // is the kernel's per-peer table for an 8-GPU hive, so use it for a 14-engine mask and
    // only if the mask holds the engine it picks; otherwise (other parts, partition modes,
    // an unreadable or out-of-range xGMI id) keep the KFD mask.
    if (engines.size() == 14) {
      try {
        uint32_t e = static_cast<uint32_t>(getSdmaEngineId(srcNode, dstNode));
        if (mask & (1u << e)) {
          engines.assign(1, e);
          static bool logged = false;  // connect() runs under channels_mutex_
          if (!logged) {
            logged = true;
            MORI_APP_INFO(
                "SDMA: amdkfd reports 14 engines per xGMI link, using the static OAM table to "
                "pick one engine per peer");
          }
          MORI_APP_DEBUG("SDMA: node {} -> {} uses engine {}", srcNode, dstNode, e);
        }
      } catch (const std::exception& ex) {
        MORI_APP_WARN("SDMA: node {} -> {} keeps the KFD engine mask: {}", srcNode, dstNode,
                      ex.what());
      }
    }
    // Fall back to the static OAM table if KFD did not report a mask.
    if (engines.empty()) {
      int e = getSdmaEngineId(srcNode, dstNode);
      engines.push_back(e);
    }
  }

  // MI308X is a 4-XCD harvest of the 8-XCD MI300X: only 4 physical SDMA engines
  // exist, exposed at the even KFD logical engine ids (0,2,4,6); the odd ids
  // (1,3,5,7) name fused-off engines. IP-discovery firmware still advertises the
  // full MI300X layout (2 general + 6 xGMI = 8) and recommended_sdma_engine_id_mask
  // points at odd ids for many links (this box lacks the upstream amdkfd
  // "rec SDMA engines with limited XGMI" fix). Creating a queue on an odd id and
  // ringing its doorbell hangs, so fold every selected id down to its backing
  // even engine (id & ~1) and dedup, preserving order, so the per-engine queue
  // budget is not double-charged.
  const bool mi308x = isMi308x(srcNode);
  if (mi308x) {
    uint32_t seen = 0;
    std::vector<uint32_t> evenEngines;
    for (uint32_t e : engines) {
      uint32_t backing = e & ~1u;
      if (!(seen & (1u << backing))) {
        seen |= (1u << backing);
        evenEngines.push_back(backing);
      }
    }
    engines.swap(evenEngines);
  }

  // KFD recommends one engine per peer link, so every channel of a link shares it.
  // On gfx942/gfx950 the link's odd sibling can carry channels too wherever a kernel
  // can ring its queues: on a driver with ee1379e6d7da, or with
  // MORI_SDMA_ALIGN_DEVICE_DOORBELL=1 on one without. The channel loop falls back to
  // the even engine otherwise. Any engine reaches any peer.
  const bool blockRouted = hasShaderDoorbellBlockRouting(srcNode);
  if (blockRouted && !mi308x && srcNode != dstNode && engines.size() == 1) {
    engines.push_back(engines[0] ^ 1u);
  }

  const int numEngines = static_cast<int>(engines.size());

  // Queues live in this process-global singleton and are shared across every
  // Context/comm for this node pair (getSdmaQueue keys on KFD node ids, not on
  // the comm), and are only reclaimed when the process exits. So create just the
  // shortfall: appending on every connect() would pile up unused duplicate
  // hardware queues (getSdmaQueue only ever indexes the first numChannels) and
  // eventually exhaust the per-engine queue slots.
  auto& channels = sdma_channels_[std::make_pair(srcNode, dstNode)];
  if (static_cast<int>(channels.size()) < numChannels) {
    const uint32_t hsakmtNode = hsakmtNodeForKfdNode(srcNode);
    // The fold above puts several of a MI308X GPU's peer links on one engine
    // (masks 0x40 and 0x80 both land on 6), serialising its copies to those
    // peers, so its peer links are balanced over the xGMI engines instead.
    const bool balance = mi308x && srcNode != dstNode;
    if (balance) mi308xLinkEngine(srcNode, dstNode, engines);
    // Queues parked past the doorbells a kernel cannot ring. They are freed when the
    // link has all its channels; an already created queue keeps its doorbell.
    SdmaQueueVector parked;
    for (int c = static_cast<int>(channels.size()); c < numChannels; ++c) {
      const uint32_t engineId =
          balance ? mi308xQueueEngine(srcNode, dstNode) : engines[c % numEngines];
      std::unique_ptr<SdmaQueue> queue;
      if (blockRouted) {
        queue = createKernelRingableQueue(srcNode, hsakmtNode, engineId, parked);
        if (!queue) {
          // A kernel can ring every queue of an even engine on these GPUs.
          MORI_APP_DEBUG("SDMA: node {} -> {} channel {} moves from engine {} to engine {}",
                         srcNode, dstNode, c, engineId, engineId & ~1u);
          queue = std::make_unique<SdmaQueue>(hsakmtNode, engineId & ~1u);
        }
      } else {
        queue = std::make_unique<SdmaQueue>(hsakmtNode, engineId);
      }
      channels.emplace_back(std::move(queue));
    }
  }
  return true;
}

// The engine of a MI308X peer link: the xGMI engine carrying the fewest of this
// GPU's peer links, ties to a recommended engine, then the lowest id. Decided
// once per (src, dst) so every queue of a link shares one engine: AsyncLL uses
// one queue per peer per op, and a link whose queues were spread over engines
// measured 28-53% slower.
uint32_t AnvilLib::mi308xLinkEngine(int srcNode, int dstNode,
                                    const std::vector<uint32_t>& recommended) {
  const auto key = std::make_pair(srcNode, dstNode);
  auto it = mi308x_link_engine_.find(key);
  if (it != mi308x_link_engine_.end()) return it->second;
  auto& use = mi308x_engine_use_[srcNode];
  auto rank = [&](uint32_t e) {
    const bool notRecommended =
        std::find(recommended.begin(), recommended.end(), e) == recommended.end();
    return std::make_tuple(use.links[e], notRecommended, e);
  };
  uint32_t best = kMi308xXgmiEngines[0];
  for (uint32_t e : kMi308xXgmiEngines) {
    if (rank(e) < rank(best)) best = e;
  }
  use.links[best]++;
  mi308x_link_engine_[key] = best;
  return best;
}

// The engine of one more queue on a MI308X peer link: the link's engine, or the
// xGMI engine with the fewest queues once that one is full. KFD rejects the
// ninth queue on an engine, and SdmaQueue's constructor would then exit().
uint32_t AnvilLib::mi308xQueueEngine(int srcNode, int dstNode) {
  auto& use = mi308x_engine_use_[srcNode];
  uint32_t e = mi308x_link_engine_.at(std::make_pair(srcNode, dstNode));
  if (use.queues[e] >= kMi308xQueuesPerEngine) {
    e = *std::min_element(kMi308xXgmiEngines.begin(), kMi308xXgmiEngines.end(),
                          [&](uint32_t a, uint32_t b) { return use.queues[a] < use.queues[b]; });
    if (use.queues[e] >= kMi308xQueuesPerEngine) {
      throw std::runtime_error("SDMA: KFD node " + std::to_string(srcNode) + " has all " +
                               std::to_string(kMi308xQueuesPerEngine) +
                               " queue slots of every xGMI SDMA engine in use; request fewer "
                               "SDMA channels per peer (MORI_SDMA_NUM_CHANNELS)");
    }
  }
  use.queues[e]++;
  return e;
}

uint32_t AnvilLib::getRecommendedEngineMask(int srcNode, int dstNode) {
  for (const auto& link : kfdLinks(srcNode)) {
    if (link.nodeTo == dstNode) return link.recSdmaEngIdMask;
  }
  return 0;
}

// Engines KFD recommends for this GPU's link to a CPU node, i.e. the general
// (non-xGMI) ones. Zero if the node reports no such link.
uint32_t AnvilLib::getHostLinkEngineMask(int srcNode) {
  for (const auto& link : kfdLinks(srcNode)) {
    // A GPU, or a node KFD will not show us (only a GPU is ever hidden): not the host.
    auto to = readKfdProperties(kfdNodePath(link.nodeTo) + "/properties");
    if (to.empty() || to["simd_count"] != 0) continue;
    if (link.recSdmaEngIdMask) return link.recSdmaEngIdMask;
  }
  return 0;
}

uint32_t AnvilLib::getAnyLinkEngineMask(int srcNode) {
  uint32_t mask = 0;
  for (const auto& link : kfdLinks(srcNode)) mask |= link.recSdmaEngIdMask;
  return mask;
}

// gfx12.5+ (gfx1250): the only arch whose loopback channels are spread over
// engines. See connect() for why.
bool AnvilLib::isGfx1250(int node) {
  // libhsakmt's EngineId: major = v / 10000 % 100, minor = v / 100 % 100.
  const uint64_t v = kfdNodeProperty(node, "gfx_target_version");
  return v / 10000 % 100 == 12 && v / 100 % 100 == 5;
}

bool AnvilLib::hasShaderDoorbellBlockRouting(int node) {
  return HasShaderDoorbellBlockRouting(kfdNodeProperty(node, "gfx_target_version"));
}

std::unique_ptr<SdmaQueue> AnvilLib::createKernelRingableQueue(int srcNode, uint32_t hsakmtNode,
                                                               uint32_t engineId,
                                                               SdmaQueueVector& parked) {
  const size_t parkedBefore = parked.size();
  HSAKMT_STATUS status = HSAKMT_STATUS_SUCCESS;
  uintptr_t lastDoorbell = 0;
  TakeOutcome outcome;
  auto q = TakeKernelRingableQueue<SdmaQueue>(
      [&] {
        auto created = SdmaQueue::tryCreate(hsakmtNode, engineId, &status);
        if (created) lastDoorbell = created->doorbellAddress();
        return created;
      },
      engineId, alignDeviceDoorbell(), parked, &outcome);
  const size_t parkedNow = parked.size() - parkedBefore;
  switch (outcome) {
    case TakeOutcome::kTaken:
      if (parkedNow > 0) {
        MORI_APP_INFO(
            "SDMA: node {} engine {} parks {} queue(s) a kernel cannot ring until the "
            "link is up",
            srcNode, engineId, parkedNow);
      }
      break;
    case TakeOutcome::kNoSlot:
      if (parkedNow > 0) {
        MORI_APP_WARN(
            "SDMA: node {} engine {} has no queue slot left that a kernel can ring (status {})",
            srcNode, engineId, static_cast<int>(status));
      }
      break;
    case TakeOutcome::kUnknownLayout: {
      // Not the layout the rule knows: trust no queue of this engine, and park nothing.
      static bool warned = false;  // under channels_mutex_
      if (!warned) {
        warned = true;
        MORI_APP_WARN(
            "SDMA: node {} engine {} has doorbell page offset {:#x}, outside the expected "
            "layout; using even engines only",
            srcNode, engineId, lastDoorbell & 0xfff);
      }
      break;
    }
    case TakeOutcome::kRejected: {
      static bool logged = false;  // under channels_mutex_
      if (!logged) {
        logged = true;
        MORI_APP_INFO(
            "SDMA: this driver gives odd engines queues a kernel cannot ring (no ee1379e6d7da); "
            "using even engines. MORI_SDMA_ALIGN_DEVICE_DOORBELL=1 enables the odd ones.");
      }
      break;
    }
  }
  return q;
}

// MI308X (PCI device_id 0x74A2) is a 4-XCD harvest of the 8-XCD MI300X. Both are
// gfx942, so EngineId cannot tell them apart; match the PCI device id instead.
// See connect() for why its odd SDMA engine ids must be avoided.
bool AnvilLib::isMi308x(int node) { return kfdNodeProperty(node, "device_id") == 0x74A2; }

SdmaQueue* AnvilLib::getSdmaQueue(int srcNode, int dstNode, int idx) {
  std::lock_guard<std::mutex> lock(channels_mutex_);
  auto key = std::make_pair(srcNode, dstNode);
  auto it = sdma_channels_.find(key);
  if (it == sdma_channels_.end() || idx >= static_cast<int>(it->second.size())) {
    return nullptr;
  }
  return it->second[idx].get();
}

// One pool per GPU, shared by every peer and every comm in the process. Queues go round-robin
// from the highest engine down, and each engine keeps one queue slot free. An engine KFD refuses
// (its slots are taken) is skipped from then on.
int AnvilLib::ensureQueuePool(int srcNode, int count) {
  std::lock_guard<std::mutex> lock(channels_mutex_);
  auto& pool = queue_pools_[srcNode];
  const int before = static_cast<int>(pool.queues.size());
  if (before >= count) return before;
  const int numEngines =
      std::min(32, static_cast<int>(kfdNodeProperty(srcNode, "num_sdma_engines") +
                                    kfdNodeProperty(srcNode, "num_sdma_xgmi_engines")));
  const int slots = static_cast<int>(kfdNodeProperty(srcNode, "num_sdma_queues_per_engine"));
  const int perEngine = slots > 1 ? slots - 1 : 1;
  const uint32_t hsakmtNode = hsakmtNodeForKfdNode(srcNode);
  while (static_cast<int>(pool.queues.size()) < count) {
    int engine = -1;
    for (int i = 0; i < numEngines && engine < 0; ++i) {
      const int pos = (pool.cursor + i) % numEngines;
      const int e = numEngines - 1 - pos;
      if (!(pool.full & (1u << e)) && pool.onEngine[e] < perEngine) {
        engine = e;
        pool.cursor = (pos + 1) % numEngines;
      }
    }
    if (engine < 0) break;
    HSAKMT_STATUS status = HSAKMT_STATUS_SUCCESS;
    auto queue = SdmaQueue::tryCreate(hsakmtNode, engine, &status);
    if (!queue) {
      pool.full |= 1u << engine;
      MORI_APP_WARN("SDMA: node {} engine {} has no free queue slot (status {}); the pool skips it",
                    srcNode, engine, static_cast<int>(status));
      continue;
    }
    pool.onEngine[engine]++;
    pool.queues.push_back(std::move(queue));
  }
  const int size = static_cast<int>(pool.queues.size());
  if (size > before) {
    std::string use;
    for (int e = numEngines - 1; e >= 0; --e) {
      if (pool.onEngine[e])
        use += " e" + std::to_string(e) + "x" + std::to_string(pool.onEngine[e]);
    }
    MORI_APP_INFO("SDMA: node {} queue pool has {} queues:{}", srcNode, size, use);
  }
  if (size < count) {
    MORI_APP_WARN("SDMA: node {} queue pool holds {} of the {} queues asked for; peers share them",
                  srcNode, size, count);
  }
  return size;
}

SdmaQueue* AnvilLib::getPoolQueue(int srcNode, int idx) {
  std::lock_guard<std::mutex> lock(channels_mutex_);
  auto it = queue_pools_.find(srcNode);
  if (it == queue_pools_.end() || idx < 0 || idx >= static_cast<int>(it->second.queues.size())) {
    return nullptr;
  }
  return it->second.queues[idx].get();
}

AnvilLib& AnvilLib::getInstance() {
  // Keep pre-SDMA-collective behavior: do not run ~AnvilLib during process teardown.
  // Worker exits can otherwise stall in ROCm/HSA shutdown ordering.
  static AnvilLib* instance;
  if (instance == nullptr) {
    instance = new AnvilLib();
  }
  return *instance;
}

int AnvilLib::getOamId(int node) {
  auto [locId, domain, valid] = locIdAndDomainForNode(node);
  if (valid && locId == ~0u) {
    throw std::runtime_error("SDMA: cannot read KFD node " + std::to_string(node) +
                             " (a GPU this process cannot open) to find its xGMI id");
  }
  uint32_t bus = (locId >> 8) & 0xFF, dev = (locId >> 3) & 0x1F, func = locId & 0x7;

  char fpath[128];
  std::snprintf(fpath, sizeof(fpath), "/sys/bus/pci/devices/%04x:%02x:%02x.%01x/xgmi_physical_id",
                domain, bus, dev, func);
  std::ifstream file(fpath);
  if (!(valid && file.is_open())) {
    throw std::runtime_error("Unable to open xGMI physical id file: " + std::string(fpath));
  }
  int xgmi_physical_id;
  if (!(file >> xgmi_physical_id)) {
    throw std::runtime_error("Failed to read xGMI physical id from file: " + std::string(fpath));
  }
  return xgmi_physical_id;
}

int AnvilLib::getSdmaEngineId(int srcNode, int dstNode) {
  int srcOamId = getOamId(srcNode);
  int dstOamId = getOamId(dstNode);
  const int numOam = static_cast<int>(mi300xOamMap.size());
  if (srcOamId < 0 || srcOamId >= numOam || dstOamId < 0 || dstOamId >= numOam) {
    throw std::runtime_error("SDMA: xGMI physical id " + std::to_string(srcOamId) + " or " +
                             std::to_string(dstOamId) + " is outside the OAM table");
  }

  // Use even engines only
  return mi300xOamMap[srcOamId][dstOamId] * 2;
}

AnvilLib& anvil = anvil.getInstance();

}  // namespace anvil
