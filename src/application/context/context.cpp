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
#include "mori/application/context/context.hpp"

#include <arpa/inet.h>
#include <hip/hip_runtime_api.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "mori/application/transport/rdma/providers/ibverbs/ibverbs.hpp"
#include "mori/application/transport/sdma/anvil.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/metrics/metrics.hpp"
#include "mori/utils/env_utils.hpp"
#include "mori/utils/host_utils.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {
namespace application {

Context::Context(BootstrapNetwork& bootNet, bool deferRdma) : bootNet(bootNet) {
  // Snapshot env vars once at construction. Every subsequent decision (transport
  // selection, hipMalloc vs hipExtMallocWithFlags(uncached), etc.) must read
  // from this cached state, not getenv. Otherwise late env mutations -- e.g.
  // a test setting MORI_ENABLE_SDMA after worker init -- can produce a state
  // where the transport layer chose P2P but per-allocation paths flip to
  // uncached SDMA buffers, leading to cache/IPC inconsistency hangs.
  sdmaEnabled = env::IsEnvVarEnabled("MORI_ENABLE_SDMA");
  p2pDisabled = env::IsEnvVarEnabled("MORI_DISABLE_P2P");
  proxyEnabled = env::IsEnvVarEnabled("MORI_ENABLE_HOST_PROXY");
  CollectHostNames();
  if (env::IsEnvVarEnabled("MORI_ENABLE_RAIL_ONLY") || env::IsEnvVarEnabled("MORI_ENABLE_RAIL")) {
    railOnly = RailOnlyEligible();
    if (!railOnly)
      MORI_APP_ERROR("MORI_ENABLE_RAIL_ONLY requested but not eligible; using full mesh");
  }
  // Lightweight: peer capabilities, plus NIC selection unless deferRdma. No QP
  // creation, no AllToAll. Modules that need the initial RDMA endpoint set must
  // explicitly call BuildInitialEndpoints() afterwards.
  InitializeTopologyAndTransports(deferRdma);
  // Without deferRdma, EnsureRdmaTransport() already exchanged the identities, NIC included.
  if (deferRdma) CollectPeIdentities();
}

void Context::CollectPeIdentities() {
  // Unconditional: an allgather that only some ranks join would hang them all.
  struct Pack {
    char hostname[256];
    int32_t gpuIndex;
    char gpuPci[32];
    char ibdev[64];
    char netdev[64];
  } my = {};
  my.gpuIndex = -1;

  snprintf(my.hostname, sizeof(my.hostname), "%s", mori::metrics::HostId().c_str());

  int hipDev = -1;
  char bus[32] = {0};
  if (hipGetDevice(&hipDev) == hipSuccess && hipDev >= 0 &&
      hipDeviceGetPCIBusId(bus, sizeof(bus), hipDev) == hipSuccess) {
    snprintf(my.gpuPci, sizeof(my.gpuPci), "%s", mori::metrics::NormalizePciBdf(bus).c_str());
    my.gpuIndex = mori::metrics::PhysicalGpuIndexForPciCached(bus);
  }

  if (rdmaDeviceContext != nullptr) {
    const std::string ibdev = rdmaDeviceContext->GetRdmaDevice()->Name();
    snprintf(my.ibdev, sizeof(my.ibdev), "%s", ibdev.c_str());
    snprintf(my.netdev, sizeof(my.netdev), "%s", mori::metrics::NetdevForIbdev(ibdev).c_str());
  }

  std::vector<Pack> global(WorldSize());
  bootNet.Allgather(&my, global.data(), sizeof(Pack));

  peIdentities.resize(WorldSize());
  for (int i = 0; i < WorldSize(); i++) {
    auto str = [](const char* field, size_t size) {
      return std::string(field, strnlen(field, size));
    };
    PeIdentity& id = peIdentities[i];
    id.hostname = str(global[i].hostname, sizeof(global[i].hostname));
    id.gpuIndex = global[i].gpuIndex;
    id.gpuPci = str(global[i].gpuPci, sizeof(global[i].gpuPci));
    id.ibdev = str(global[i].ibdev, sizeof(global[i].ibdev));
    id.netdev = str(global[i].netdev, sizeof(global[i].netdev));
  }
  const PeIdentity& self = peIdentities[LocalRank()];
  MORI_APP_INFO("rank {} identity: host {} gpu {} ({}) nic {} ({})", LocalRank(), self.hostname,
                self.GpuLabel(), self.gpuPci, self.ibdev.empty() ? "none" : self.ibdev,
                self.netdev.empty() ? "-" : self.netdev);
}

void Context::BuildInitialEndpoints() {
  if (initialEndpointsBuilt) return;

  // (A) Apply default policy: cap + env vars → one TransportType per peer.
  transportTypes.clear();
  transportTypes.reserve(WorldSize());
  bool anyNeedsSdma = false;
  for (int i = 0; i < WorldSize(); i++) {
    TransportType t = DefaultPolicyResolve(peerCaps[i], /*isSelf=*/i == LocalRank());
    transportTypes.push_back(t);
    if (t == TransportType::SDMA) anyNeedsSdma = true;
  }

  // (B) Materialize SDMA queues if any peer resolved to SDMA.
  if (anyNeedsSdma) EnsureSdmaTransport();

  // (C) Build & connect the initial QP set (worldSize × numQpPerPe).
  //     Under MORI_ENABLE_RAIL_ONLY, cross-rail cross-node peers get stubs.
  int myRail = LocalRankInNode();
  auto shouldConnect = [&](int i) {
    if (transportTypes[i] != TransportType::RDMA) return false;
    if (railOnly && !peerInfos[i].sameHost && peerInfos[i].rankInNode != myRail) return false;
    return true;
  };

  int connected = 0;
  std::string peerList;
  rdmaEps.reserve(static_cast<size_t>(WorldSize()) * numQpPerPe);
  for (int i = 0; i < WorldSize(); i++) {
    if (shouldConnect(i)) {
      if (i != LocalRank()) {
        connected++;
        peerList += " " + std::to_string(i);
      }
      for (int qp = 0; qp < numQpPerPe; qp++) {
        if (proxyEnabled) {
          rdmaEps.push_back(GetRailContext(i)->CreateRdmaEndpoint(savedEpConfig));
        } else {
          rdmaEps.push_back(rdmaDeviceContext->CreateRdmaEndpoint(savedEpConfig));
        }
      }
    } else {
      for (int qp = 0; qp < numQpPerPe; qp++) rdmaEps.push_back({});
    }
  }
  MORI_APP_INFO("{}: rank {} rail {} connected {} RDMA peers ({} QPs):{}",
                railOnly ? "rail-only" : "full-mesh", LocalRank(), myRail, connected,
                connected * numQpPerPe, peerList);

  // Exchange endpoint handles via AllToAll then connect.
  int totalEps = WorldSize() * numQpPerPe;
  std::vector<RdmaEndpointHandle> localHandles(totalEps), peerHandles(totalEps);
  for (int i = 0; i < totalEps; i++) localHandles[i] = rdmaEps[i].handle;
  bootNet.AllToAll(localHandles.data(), peerHandles.data(),
                   sizeof(RdmaEndpointHandle) * numQpPerPe);

  for (int peer = 0; peer < WorldSize(); peer++) {
    if (!shouldConnect(peer)) continue;
    for (int qp = 0; qp < numQpPerPe; qp++) {
      int idx = peer * numQpPerPe + qp;
      if (proxyEnabled) {
        auto* ctx = static_cast<IBVerbsDeviceContext*>(GetRailContext(peer));
        ctx->ConnectEndpoint(localHandles[idx], peerHandles[idx], qp);
        auto ri = ctx->GetProxyRecvInfo(rdmaEps[idx].handle.qpn);
        rdmaEps[idx].ibvHandle.recvBuf = ri.buf;
        rdmaEps[idx].ibvHandle.recvLkey = ri.lkey;
        rdmaEps[idx].ibvHandle.recvCount = ri.count;
      } else {
        rdmaDeviceContext->ConnectEndpoint(localHandles[idx], peerHandles[idx], qp);
      }
    }
  }

  initialEndpointsBuilt = true;
}

Context::~Context() {}

namespace {

std::string GetLocalIP() {
  struct ifaddrs *ifaddr, *ifa;
  char host[NI_MAXHOST];
  std::string localIP = "127.0.0.1";

  if (getifaddrs(&ifaddr) == -1) {
    perror("getifaddrs");
    return localIP;
  }

  for (ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
    if (ifa->ifa_addr == NULL) continue;

    if (ifa->ifa_addr->sa_family == AF_INET) {
      int s = getnameinfo(ifa->ifa_addr, sizeof(struct sockaddr_in), host, NI_MAXHOST, NULL, 0,
                          NI_NUMERICHOST);
      if (s != 0) {
        continue;
      }

      if (strcmp(host, "127.0.0.1") == 0) {
        continue;
      }

      localIP = host;
      break;
    }
  }

  freeifaddrs(ifaddr);
  return localIP;
}

}  // namespace

bool Context::CanUseP2P(int destRank) const {
  if (destRank == LocalRank()) {
    return false;  // Cannot use P2P with self
  }
  return peerInfos[destRank].sameHost;
}

bool Context::SameProcessP2P(int destRank) const {
  if (destRank == LocalRank()) {
    return false;
  }
  return peerInfos[destRank].sameProcess;
}

void Context::CollectHostNames() {
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  myHostname = std::string(hostname);

  // Key co-location on node id, not hostname: identical hostnames would mark
  // cross-node ranks as co-located, over-counting rankInNode (trips assert below).
  std::string nodeId = ResolveNodeId(myHostname);
  // Allgather a fixed-layout {pid, kfdNodeId, railFlag, nodeId} record.
  struct Pack {
    int32_t pid;
    int32_t kfdNodeId;
    bool railFlag;
    char nodeId[256];
  } my = {};
  my.pid = static_cast<int32_t>(getpid());
  // Local GPU's KFD node id (host-global, HIP_VISIBLE_DEVICES-independent). Used
  // as the stable key for wiring SDMA queues to same-host peers.
  if (sdmaEnabled) {
    int hipDev = 0;
    HIP_RUNTIME_CHECK(hipGetDevice(&hipDev));
    my.kfdNodeId = anvil::anvil.kfdNodeIdForHipDevice(hipDev);
  } else {
    my.kfdNodeId = -1;
  }
  my.railFlag =
      env::IsEnvVarEnabled("MORI_ENABLE_RAIL_ONLY") || env::IsEnvVarEnabled("MORI_ENABLE_RAIL"),
  snprintf(my.nodeId, sizeof(my.nodeId), "%s", nodeId.c_str());

  std::vector<Pack> global(WorldSize());
  bootNet.Allgather(&my, global.data(), sizeof(Pack));

  peerInfos.resize(WorldSize());
  std::map<std::string, int> seenPerNode;
  bool anyRailMismatch = false;
  for (int i = 0; i < WorldSize(); i++) {
    const Pack& other = global[i];
    std::string peerNodeId(other.nodeId);
    peerInfos[i].sameHost = (peerNodeId == my.nodeId);
    peerInfos[i].sameProcess = peerInfos[i].sameHost && (other.pid == my.pid);
    peerInfos[i].rankInNode = seenPerNode[peerNodeId]++;
    peerInfos[i].kfdNodeId = other.kfdNodeId;
    if (other.railFlag != my.railFlag) {
      MORI_APP_ERROR("MORI_ENABLE_RAIL_ONLY mismatch: rank {} has {}={}, this rank ({}) has {}", i,
                     other.railFlag ? "on" : "off", other.railFlag, LocalRank(),
                     my.railFlag ? "on" : "off");
      anyRailMismatch = true;
    }
    if (LocalRank() == 0) {
      MORI_APP_TRACE("rank {} nodeId={} pid={} rankInNode={} kfdNode={} sameHost={} sameProcess={}",
                     i, peerNodeId, other.pid, peerInfos[i].rankInNode, other.kfdNodeId,
                     peerInfos[i].sameHost, peerInfos[i].sameProcess);
    }
  }
  if (anyRailMismatch) {
    MORI_APP_ERROR(
        "MORI_ENABLE_RAIL_ONLY must be set identically on all ranks; "
        "mismatched ranks will hang at ConnectEndpoint. Aborting.");
    abort();
  }
}

bool Context::RailOnlyEligible() const {
  const int world = WorldSize();
  int nodeSize = 0;
  for (int i = 0; i < world; i++) nodeSize = std::max(nodeSize, peerInfos[i].rankInNode + 1);
  if (nodeSize <= 0 || world % nodeSize != 0) {
    MORI_APP_ERROR("MORI_ENABLE_RAIL_ONLY: world size {} is not a multiple of node size {}", world,
                   nodeSize);
    return false;
  }
  for (int i = 0; i < world; i++) {
    if (peerInfos[i].rankInNode != i % nodeSize) {
      MORI_APP_ERROR(
          "MORI_ENABLE_RAIL_ONLY: ranks not node-major contiguous "
          "(rank {} rankInNode={} expected {})",
          i, peerInfos[i].rankInNode, i % nodeSize);
      return false;
    }
  }
  return true;
}

// MORI_ENABLE_SDMA / MORI_DISABLE_P2P are now read exactly once in the
// Context constructor and cached as members; consult Context::IsSdmaEnabled()
// / Context::IsP2PDisabled() instead of getenv anywhere outside the
// constructor.

void Context::InitializeTopologyAndTransports(bool deferRdma) {
  // GPU-free ops (MORI_EP_SIM_ENABLE): no device to probe, and one host holds the ranks of several
  // simulated nodes.
  const bool sim = env::IsEnvVarEnabled("MORI_EP_SIM_ENABLE");
  // rankInNode was derived in CollectHostNames from the exchanged nodeId ordering.
  assert(sim || peerInfos[LocalRank()].rankInNode < 8);
  if (sim) rdmaInitDone = true;

  int numQpPerPe = 4;
  const char* envNumQp = std::getenv("MORI_NUM_QP_PER_PE");
  if (envNumQp != nullptr) {
    numQpPerPe = std::max(1, std::atoi(envNumQp));  // ensure at least 1 QP
  }
  this->numQpPerPe = numQpPerPe;

  // ──────────────────────────────────────────────────────────────────────
  // Pure capability discovery. No policy (env vars), no side-effecting
  // setup (anvil.init / connect / EnablePeerAccess). All env-driven
  // decisions and the SDMA queue wiring happen later, when something
  // actually needs them: BuildInitialEndpoints() for SHMEM, or
  // EnsureSdmaTransport() on demand for CCO.
  //
  // Note on canSDMA: mori currently has no true hardware probe for SDMA
  // engine presence (anvil::GetSdmaNumChannels reads MORI_SDMA_NUM_CHANNELS
  // env or returns default 2, regardless of hardware). The honest
  // capability statement is therefore just "intra-node peer reachable —
  // SDMA *might* work". The actual hardware check happens implicitly in
  // EnsureSdmaTransport() when anvil.init() / anvil.connect() is invoked.
  // A future probe-based check would refine canSDMA without changing
  // the API surface.
  // ──────────────────────────────────────────────────────────────────────
  peerCaps.resize(WorldSize());
  for (int i = 0; i < WorldSize(); i++) {
    PeerCapabilities& cap = peerCaps[i];
    cap.sameHost = peerInfos[i].sameHost;
    cap.sameProcess = peerInfos[i].sameProcess;

    // Hardware capabilities (objective, env-var-free):
    //  - canP2P : sameHost (we assume HIP peer-access is enabled; TODO:
    //             cross-check with TopoSystemGpu BDF info)
    //  - canSDMA: sameHost (anvil hardware probe is TODO; see comment above)
    //  - canRDMA: set by EnsureRdmaTransport()
    cap.canP2P = cap.sameHost;
    cap.canSDMA = cap.sameHost;
  }

  if (!deferRdma) EnsureRdmaTransport();
}

void Context::EnsureRdmaTransport() {
  if (rdmaInitDone) return;
  int rankInNode = peerInfos[LocalRank()].rankInNode;
  // A retry after a throw: free the contexts built on the old devices before the devices.
  allRdmaDeviceContexts.clear();
  rdmaDeviceContext.reset();

  // Init rdma context — proxy uses vendor-agnostic IBVerbs, IBGDA uses DirectVerbs
  rdmaContext.reset(
      new RdmaContext(proxyEnabled ? RdmaBackendType::IBVerbs : RdmaBackendType::DirectVerbs));
  const RdmaDeviceList& devices = rdmaContext->GetRdmaDeviceList();
  ActiveDevicePortList activeDevicePortList = GetActiveDevicePortList(devices);

  if (rankInNode == 0) {
    std::string rdma_devices;
    if (activeDevicePortList.empty()) {
      rdma_devices = "None";
    } else {
      for (size_t i = 0; i < activeDevicePortList.size(); ++i) {
        if (i > 0) rdma_devices += ", ";
        rdma_devices += activeDevicePortList[i].first->Name();
      }
    }
    MORI_APP_INFO("rank {} RDMA devices: {}", LocalRank(), rdma_devices);
  }

  // Match gpu and nic
  bool disableTopo = env::IsEnvVarEnabled("MORI_DISABLE_TOPO");
  int portId = -1;
  int devicePortId = -1;
  RdmaDevice* device = nullptr;

  if (disableTopo) {
    std::cout << "MORI Topology detection is disabled, use static matching" << std::endl;
    if (!activeDevicePortList.empty()) {
      devicePortId = (rankInNode % activeDevicePortList.size());
      std::tie(device, portId) = activeDevicePortList[devicePortId];
      rdmaDeviceContext.reset(device->CreateRdmaDeviceContext());
    }
  } else {
    int deviceId = -1;
    HIP_RUNTIME_CHECK(hipGetDevice(&deviceId));
    topo.reset(new TopoSystem());
    std::string nicName = topo->MatchGpuAndNic(deviceId);
    MORI_APP_TRACE("rank {} rankInNode {} matched nic {} for gpu {}", LocalRank(), rankInNode,
                   nicName, deviceId);
    for (int i = 0; i < activeDevicePortList.size(); i++) {
      auto& dp = activeDevicePortList[i];
      if (dp.first->Name() != nicName) continue;
      device = dp.first;
      portId = activeDevicePortList[i].second;
      rdmaDeviceContext.reset(device->CreateRdmaDeviceContext());
      devicePortId = i;
      break;
    }
  }

  if (device == nullptr) {
    MORI_APP_INFO("rank {} rankInNode {} select no device", LocalRank(), rankInNode);
  } else {
    MORI_APP_INFO("rank {} rankInNode {} select device [{}] {}", LocalRank(), rankInNode,
                  devicePortId, device->Name());
  }

  if (proxyEnabled) {
    allRdmaDeviceContexts.clear();
    for (const auto& dp : activeDevicePortList) {
      RdmaDeviceContext* ctx = dp.first->CreateRdmaDeviceContext();
      if (ctx != nullptr) {
        allRdmaDeviceContexts.emplace_back(ctx);
      }
    }
    if (allRdmaDeviceContexts.empty() && rdmaDeviceContext) {
      allRdmaDeviceContexts.emplace_back(
          rdmaDeviceContext->GetRdmaDevice()->CreateRdmaDeviceContext());
    }
    MORI_APP_INFO("rank {} allRdmaDeviceContexts size: {}", LocalRank(),
                  allRdmaDeviceContexts.size());
  }

  // canRDMA: a NIC was selected. It covers same-host loopback as well as cross-node,
  // so FULL-style policies can give intra-node peers NIC QPs too.
  const bool canRdma = rdmaDeviceContext != nullptr;
  for (PeerCapabilities& cap : peerCaps) cap.canRDMA = canRdma;
  rdmaInitDone = true;
  // The NIC is open now: exchange the identities again so they carry it. All ranks get here
  // together, as they open their NICs at the same points (constructor, ccoCommCreate, FULL
  // DevComm).
  CollectPeIdentities();
  if (!canRdma) return;

  // Endpoint config snapshot; no QP is created here.
  savedPortId = portId;
  savedEpConfig.portId = portId;
  savedEpConfig.gidIdx = -1;
  const char* envGidIdx = std::getenv("MORI_IB_GID_INDEX");
  if (envGidIdx != nullptr) savedEpConfig.gidIdx = std::atoi(envGidIdx);
  savedEpConfig.maxMsgsNum = 4096;
  uint32_t vid = rdmaDeviceContext->GetRdmaDevice()->GetDeviceAttr()->orig_attr.vendor_id;
  savedEpConfig.maxCqeNum = (vid == static_cast<uint32_t>(RdmaDeviceVendorId::Broadcom)) ? 1 : 4096;
  savedEpConfig.alignment = 4096;
  savedEpConfig.onGpu = true;
}

/* ------------------------------------------------------------------------ */
/*                          Default policy resolver                         */
/*                                                                          */
/*  Combines objective capability with the env-var-driven user intent       */
/*  cached on Context (sdmaEnabled, p2pDisabled) to pick one TransportType  */
/*  per peer. This is the legacy "Context decided for you" behavior         */
/*  consumed by SHMEM's DISPATCH_TRANSPORT_TYPE macro.                      */
/* ------------------------------------------------------------------------ */

TransportType Context::DefaultPolicyResolve(const PeerCapabilities& cap, bool isSelf) const {
  // Same-host preference order (matching legacy behavior):
  //   1. SDMA if enabled by env AND hardware supports it
  //   2. P2P if not disabled by env AND hardware supports it
  //   3. fall through to RDMA (NIC loopback) — needed when both intra-node
  //      transports are forbidden by env
  if (isSelf || cap.sameHost) {
    if (IsSdmaEnabled() && cap.canSDMA) return TransportType::SDMA;
    if (!IsP2PDisabled() && cap.canP2P) return TransportType::P2P;
  }
  // Cross-node, or same-host with both intra-node transports forbidden:
  if (cap.canRDMA) return TransportType::RDMA;
  // No transport available — historical behavior was to assert here. Keep it
  // so SHMEM's init still fails fast on misconfigured deployments.
  assert(false && "no transport available for peer");
  return TransportType::RDMA;  // unreachable
}

/* ------------------------------------------------------------------------ */
/*                  Lazy SDMA queue setup (anvil)                           */
/*                                                                          */
/*  Walks peerCaps[] and wires up anvil queues + peer-access for every      */
/*  peer with canSDMA. Idempotent; safe to call from any module that wants  */
/*  SDMA queues materialized but did not go through BuildInitialEndpoints.  */
/* ------------------------------------------------------------------------ */

void Context::EnsureSdmaTransport(int requestedChannels) {
  if (sdmaSetupDone) return;

  // anvil global init: do it lazily here rather than at Context construction
  // so processes that never touch SDMA don't pay for it. This is also where
  // a true hardware probe will fail loudly if the GPU doesn't actually have
  // SDMA engines — see PeerCapabilities doc for context.
  anvil::anvil.init();

  // Explicit request (CCO's reqs.sdmaQueueCount) wins; else env default.
  int sdmaNumChannels = requestedChannels > 0 ? requestedChannels : anvil::GetSdmaNumChannels();
  if (sdmaNumChannels > anvil::kMaxSdmaChannelsPerPair) {
    MORI_APP_WARN("SDMA channels {} exceeds hardware max, clamping to {}", sdmaNumChannels,
                  anvil::kMaxSdmaChannelsPerPair);
    sdmaNumChannels = anvil::kMaxSdmaChannelsPerPair;
  }
  MORI_APP_INFO("SDMA num channels per GPU pair: {}", sdmaNumChannels);

  // Key SDMA queues on the KFD topology node id (host-global, exchanged in
  // CollectHostNames), NOT a HIP device ordinal. This is correct even under
  // sliced HIP_VISIBLE_DEVICES, where a peer GPU is not in this process's HIP
  // device list.
  int localNode = LocalKfdNode();
  for (int i = 0; i < WorldSize(); i++) {
    // KFD node ids are only host-unique; never key an anvil queue on a
    // cross-host peer (defensive same-host guard)
    if (!(peerCaps[i].canSDMA && peerCaps[i].sameHost)) continue;
    int peerNode = KfdNodeId(i);
    if (peerNode < 0 || localNode < 0) {
      MORI_APP_WARN("Local or peer {} KFD node id unresolved for rank {}", i, LocalRank());
      peerCaps[i].canSDMA = false;
      // Empty unless BuildInitialEndpoints ran (shmem); cco's Context never fills it.
      if (i < static_cast<int>(transportTypes.size()))
        transportTypes[i] =
            (!IsP2PDisabled() && peerCaps[i].canP2P) ? TransportType::P2P : TransportType::RDMA;
      continue;
    }
    anvil::anvil.connect(localNode, peerNode, sdmaNumChannels);
  }
  sdmaChannels_ = sdmaNumChannels;
  sdmaSetupDone = true;
}

/* ------------------------------------------------------------------------ */
/*               Create / Connect additional endpoint sets                  */
/* ------------------------------------------------------------------------ */

static bool ShouldCreateQpForPeer(int i, int selfRank,
                                  const std::vector<PeerCapabilities>& peerCaps,
                                  const std::vector<bool>& peerMask) {
  if (i == selfRank) return false;
  if (i >= static_cast<int>(peerMask.size())) return false;
  if (!peerMask[i]) return false;
  return peerCaps[i].canRDMA;
}

std::vector<RdmaEndpoint> Context::CreateAdditionalEndpoints(int qpPerPe,
                                                             const std::vector<bool>& peerMask) {
  std::vector<RdmaEndpoint> eps;
  eps.reserve(WorldSize() * qpPerPe);

  for (int i = 0; i < WorldSize(); i++) {
    const bool need =
        rdmaDeviceContext != nullptr && ShouldCreateQpForPeer(i, LocalRank(), peerCaps, peerMask);
    if (!need) {
      for (int qp = 0; qp < qpPerPe; qp++) eps.push_back({});
      continue;
    }
    for (int qp = 0; qp < qpPerPe; qp++) {
      RdmaDeviceContext* ctx = EndpointContext(i);
      RdmaEndpoint ep = ctx->CreateRdmaEndpoint(savedEpConfig);
      eps.push_back(ep);
    }
  }
  return eps;
}

void Context::ConnectAdditionalEndpoints(std::vector<RdmaEndpoint>& endpoints, int qpPerPe,
                                         const std::vector<bool>& peerMask) {
  int totalEps = WorldSize() * qpPerPe;
  std::vector<RdmaEndpointHandle> localHandles(totalEps);
  std::vector<RdmaEndpointHandle> peerHandles(totalEps);

  for (int i = 0; i < totalEps; i++) {
    localHandles[i] = endpoints[i].handle;
  }

  bootNet.AllToAll(localHandles.data(), peerHandles.data(), sizeof(RdmaEndpointHandle) * qpPerPe);

  for (int peer = 0; peer < WorldSize(); peer++) {
    if (!ShouldCreateQpForPeer(peer, LocalRank(), peerCaps, peerMask)) continue;
    for (int qp = 0; qp < qpPerPe; qp++) {
      int idx = peer * qpPerPe + qp;
      RdmaDeviceContext* ctx = EndpointContext(peer);
      ctx->ConnectEndpoint(localHandles[idx], peerHandles[idx], qp);
    }
  }
}

void Context::DestroyAdditionalEndpoints(const std::vector<RdmaEndpoint>& endpoints,
                                         int numQpPerPe) {
  for (size_t idx = 0; idx < endpoints.size(); idx++) {
    const RdmaEndpoint& ep = endpoints[idx];
    if (ep.handle.qpn == 0) continue;
    const int peer = static_cast<int>(idx / numQpPerPe);
    RdmaDeviceContext* ctx = EndpointContext(peer);
    if (ctx == nullptr || !ctx->SupportsEndpointDestroy()) continue;
    if (!ctx->DestroyRdmaEndpointNoThrow(ep)) {
      MORI_APP_WARN("DestroyAdditionalEndpoints: qpn {} for peer {} was not released",
                    ep.handle.qpn, peer);
    }
  }
}

}  // namespace application
}  // namespace mori
