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
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hip/hip_runtime_api.h"
#include "mori/application/application.hpp"  // Context, BootstrapNetwork
#include "mori/application/bootstrap/local_bootstrap.hpp"
#include "mori/application/bootstrap/socket_bootstrap.hpp"
#include "mori/application/memory/l2_flush.hpp"
#include "mori/application/memory/va_manager.hpp"  // HeapVAManager
#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/application/utils/cpu_affinity.hpp"
#include "mori/cco/cco.hpp"  // public, self-contained (opaque ccoComm fwd-decl); defines BUILD_CCO_SDMA
#if BUILD_CCO_SDMA
// The anvil (copy-engine) dependency is confined to this TU — pulled in only when
// SDMA is compiled, so cco.hpp stays self-contained and anvil-free.
#include "mori/application/transport/sdma/anvil.hpp"
#endif
#include "mori/utils/env_utils.hpp"
#include "mori/utils/hip_compat.hpp"
#include "mori/utils/mori_log.hpp"
// ccoProxy host engine, or its stub in builds without it.
#include "cco_lsa_grouping.hpp"
#include "cco_proxy_engine.hpp"

// In this file a failed HIP call throws, where the shared macro calls exit(): a process whose group
// lost a member goes on, and Python sees a RuntimeError.
#undef HIP_RUNTIME_CHECK
#define HIP_RUNTIME_CHECK(stmt)                                                                 \
  do {                                                                                          \
    const hipError_t hipResult = (stmt);                                                        \
    if (hipResult != hipSuccess) {                                                              \
      (void)hipGetLastError();                                                                  \
      throw std::runtime_error(std::string("cco: " #stmt ": ") + hipGetErrorString(hipResult)); \
    }                                                                                           \
  } while (0)

namespace mori {
namespace cco {

namespace {
// Serialize HIP VMM calls across threads in one process. ROCm ROCR can race on
// concurrent hsa_amd_vmem_map / hipMemSetAccess from SPMT callers.
std::recursive_mutex& vmmProcessMutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

struct vmmProcessLock {
  std::lock_guard<std::recursive_mutex> guard{vmmProcessMutex()};
};

// Why a comm ended up with no SDMA queues. Outside the BUILD_CCO_SDMA guard on
// purpose: the compiled-out build is the one that fails silently, so it is the
// one that most needs to say so. ERROR, not WARN -- the default global level is
// ERROR. Not fatal: a comm without SDMA is legal and every other path works.
//
// `asked` is an explicit sdmaQueueCount > 0. A count of 0 does not want SDMA,
// which is not an error, so that case stays silent.
void ccoSdmaReportNoQueues(bool asked, int requestedChannels, const char* why) {
  if (!asked) return;
  MORI_SHMEM_ERROR(
      "no SDMA queues will be added ({}; sdmaQueueCount={}): a ccoSdma put on a "
      "queue this comm does not have moves no bytes",
      why, requestedChannels);
}

#if BUILD_CCO_SDMA
// Whether each LSA peer's queues q and q ^ 1 (q even) sit on different engines; the self slot
// (loopback) is not checked. `engines` is lsaSize x n, like the slots.
bool ccoSdmaPairsSplit(const ccoComm* comm, int n, const std::vector<uint32_t>& engines) {
  if (n < 2 || n % 2 != 0) return false;
  for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
    if (lsa == comm->lsaRank) continue;
    for (int q = 0; q < n; q += 2)
      if (engines[lsa * n + q] == engines[lsa * n + q + 1]) return false;
  }
  return true;
}

// This rank's queue slots [lsaSize * n], indexed by lsaRank; returns n, or 0 and sets `why`.
//
// SDMA reaches the LSA team: a copy engine addresses the same flat VA as the CUs. Queues are keyed
// on host-global KFD node ids, so sliced HIP_VISIBLE_DEVICES is fine.
// - gfx1250: every slot comes from this GPU's queue pool, for a peer on this host or across the
//   fabric alike. Slot (lsa, q) takes pool queue (lsa * n + q) mod the pool size, so each slot has
//   a queue of its own until the pool is full.
// - Other GPUs: a peer on this host takes the queues of this GPU's KFD link to it. A peer on
//   another host has no KFD node here and takes this GPU's own (loopback) queues.
// `paired` is ccoSdmaPairsSplit of the slots.
int ccoSdmaCollectSlots(ccoComm* comm, int requestedChannels,
                        std::vector<ccoSdmaQueueDeviceHandle*>& slots, bool& paired,
                        std::string& why) {
  if (!comm->ctx->IsSdmaEnabled()) {
    why = "MORI_ENABLE_SDMA is not enabled";
    return 0;
  }
  const int srcNode = comm->ctx->LocalKfdNode();
  anvil::anvil.init();
  if (srcNode >= 0 && anvil::anvil.usesQueuePool(srcNode)) {
    int n = requestedChannels;
    if (n > anvil::kMaxSdmaChannelsPerPair) {
      MORI_SHMEM_WARN("sdmaQueueCount {} exceeds the maximum, clamping to {}", n,
                      anvil::kMaxSdmaChannelsPerPair);
      n = anvil::kMaxSdmaChannelsPerPair;
    }
    const int want = comm->lsaSize * n;
    const int pool = std::min(anvil::anvil.ensureQueuePool(srcNode, want), want);
    if (pool == 0) {
      why = "no SDMA engine of this GPU has a free queue slot";
      return 0;
    }
    std::vector<uint32_t> engines;
    for (int i = 0; i < want; i++) {
      auto* queue = anvil::anvil.getPoolQueue(srcNode, i % pool);
      slots.push_back(reinterpret_cast<ccoSdmaQueueDeviceHandle*>(queue->deviceHandle()));
      engines.push_back(queue->engineId());
    }
    paired = ccoSdmaPairsSplit(comm, n, engines);
    return n;
  }
  comm->ctx->EnsureSdmaTransport(requestedChannels);
  const int numQueue = comm->ctx->SdmaChannels();
  std::vector<uint32_t> engines;
  for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
    const int pe = comm->myNodeStart + lsa;
    const int dstNode =
        comm->ctx->GetPeerCapabilities(pe).sameHost ? comm->ctx->KfdNodeId(pe) : srcNode;
    for (int q = 0; q < numQueue; q++) {
      // Null for a pair anvil never connected (an unresolved KFD node id).
      auto* queue = anvil::anvil.getSdmaQueue(srcNode, dstNode, q);
      if (queue == nullptr) {
        why = "no SDMA queue for LSA peer " + std::to_string(lsa) + " channel " + std::to_string(q);
        slots.clear();
        return 0;
      }
      // anvil's SdmaQueueDeviceHandle is layout-compatible with ccoSdmaQueueDeviceHandle.
      slots.push_back(reinterpret_cast<ccoSdmaQueueDeviceHandle*>(queue->deviceHandle()));
      engines.push_back(queue->engineId());
    }
  }
  paired = ccoSdmaPairsSplit(comm, numQueue, engines);
  return numQueue;
}
#endif  // BUILD_CCO_SDMA

// Gives comm at least requestedChannels SDMA queues per peer; it already has them if an earlier
// DevComm asked for as many. Collective. On any failure the comm keeps the queues it had.
void ccoSdmaSetupCommQueues(ccoComm* comm, int requestedChannels) {
  // Only an explicit count creates queues; MORI_ENABLE_SDMA just permits them.
  // Idle queues still cost: each KFD sdma_<gpu_id> read scans their registers.
#if BUILD_CCO_SDMA
  const int asked = std::clamp(requestedChannels, 0, anvil::kMaxSdmaChannelsPerPair);
#else
  const int asked = std::max(requestedChannels, 0);
#endif
  const int have = comm->sdmaNumQueue;
  std::vector<ccoSdmaQueueDeviceHandle*> slots;
  std::string why;
  int built = 0;
  bool paired = false;
  if (asked > have) {
#if BUILD_CCO_SDMA
    built = ccoSdmaCollectSlots(comm, requestedChannels, slots, paired, why);
#else
    why = "this mori was built BUILD_CCO_SDMA=OFF";
#endif
  }

  // Gathered before any rank acts on its request, so all ranks run this one collective. They must
  // end with the same count: the signal pool sizes the symmetric resource window, and a missing
  // slot faults the first put to its peer. Any disagreement leaves every rank with what it had.
  struct Count {
    int asked, built, paired;
  } mine{asked, built, paired ? 1 : 0};
  std::vector<Count> all(comm->worldSize);
  comm->bootNet->Allgather(&mine, all.data(), sizeof(Count));
  for (int r = 0; r < comm->worldSize && why.empty(); r++) {
    if (all[r].asked != asked) {
      why = "ranks disagree on sdmaQueueCount: rank " + std::to_string(r) + " asks " +
            std::to_string(all[r].asked) + ", this rank " + std::to_string(asked);
    } else if (all[r].built != built) {
      why = "rank " + std::to_string(r) + " has " + std::to_string(all[r].built) +
            " queues per peer, this rank " + std::to_string(built);
    }
  }
  if (!why.empty()) {
    ccoSdmaReportNoQueues(true, requestedChannels, why.c_str());
    return;
  }
  if (built == 0) return;  // no rank asked for more

  ccoSdmaQueueDeviceHandle** table = nullptr;
  const size_t bytes = slots.size() * sizeof(slots[0]);
  HIP_RUNTIME_CHECK(hipMalloc(&table, bytes));
  HIP_RUNTIME_CHECK(hipMemcpy(table, slots.data(), bytes, hipMemcpyHostToDevice));
  if (comm->sdmaDevHandles) comm->sdmaOldHandles.push_back(comm->sdmaDevHandles);
  comm->sdmaDevHandles = table;
  comm->sdmaNumQueue = built;
  // Kernels pick a peer's queue by it on both ends, so it holds only if every rank is paired.
  comm->sdmaPairedEngines = true;
  for (const Count& c : all) comm->sdmaPairedEngines = comm->sdmaPairedEngines && c.paired;
  MORI_SHMEM_INFO("SDMA queues per peer: {}; q and q ^ 1 on different engines: {} (this rank {})",
                  built, comm->sdmaPairedEngines ? "every rank" : "not on every rank", paired);
}
}  // namespace

// ccoProviderType is cco's self-contained copy of core::ProviderType; the cast
// below relies on a 1:1 mapping, so guard it (this TU sees both enums).
static_assert(static_cast<int>(CCO_PROVIDER_UNKNOWN) ==
                  static_cast<int>(core::ProviderType::Unknown),
              "ccoProviderType drifted from core::ProviderType");
static_assert(static_cast<int>(CCO_PROVIDER_MLX5) == static_cast<int>(core::ProviderType::MLX5),
              "ccoProviderType drifted from core::ProviderType");
static_assert(static_cast<int>(CCO_PROVIDER_BNXT) == static_cast<int>(core::ProviderType::BNXT),
              "ccoProviderType drifted from core::ProviderType");
static_assert(static_cast<int>(CCO_PROVIDER_PSD) == static_cast<int>(core::ProviderType::PSD),
              "ccoProviderType drifted from core::ProviderType");
static_assert(static_cast<int>(CCO_PROVIDER_IBVERBS) ==
                  static_cast<int>(core::ProviderType::IBVERBS),
              "ccoProviderType drifted from core::ProviderType");

// ccoFabricHandle_t (cco.hpp, self-contained) and hipMemFabricHandle_compat_t
// (hip_compat.hpp) are both 64-byte PODs; guard layout compatibility.
static_assert(sizeof(ccoFabricHandle_t) == sizeof(hipMemFabricHandle_compat_t),
              "ccoFabricHandle_t / hipMemFabricHandle_compat_t size mismatch");

#if BUILD_CCO_SDMA
// cco's device code wraps its ring indices on the ring anvil allocates.
static_assert(CCO_SDMA_QUEUE_SIZE == anvil::SDMA_QUEUE_SIZE,
              "CCO_SDMA_QUEUE_SIZE drifted from anvil::SDMA_QUEUE_SIZE");
#endif

// Out-of-line dtor for the unique_ptr<HeapVAManager> member: ccoComm is defined
// in cco.hpp with HeapVAManager only forward-declared, so its destruction must
// be emitted here where HeapVAManager (va_manager.hpp) is complete.
ccoComm::~ccoComm() = default;

static size_t AlignUp(size_t x, size_t align) { return (x + align - 1) & ~(align - 1); }

// Host endpoints of each DevComm's QPs, keyed by its ibgda.endpoints, for ccoDevCommDestroy.
static std::mutex gDevCommEpsMutex;
static std::unordered_map<const void*, std::vector<application::RdmaEndpoint>> gDevCommEps;

static constexpr size_t kMrPadThreshold = 2ULL << 30;
static constexpr size_t kMrPadAlign = 2ULL << 20;

static hipMemAllocationType CcoUncachedWindowAllocType() {
  // hipMemAllocationTypeUncached was added on 2025-09-11 (HIP_VERSION > 70051831).
  // Guard the symbol so CCO still builds on older ROCm (e.g. 7.0.0); mirror the
  // shmem path in symmetric_memory.cpp: use the raw value 0x40000000 on the
  // 70051831 build where the symbol may be missing (excluding the buggy
  // 7c9236b16 build), and fall back to Pinned on anything older.
  static const auto type = [] {
#if HIP_VERSION > 70051831
    return hipMemAllocationTypeUncached;
#elif HIP_VERSION == 70051831
    if (strcmp(HIP_VERSION_GITHASH, "7c9236b16") != 0) {
      return static_cast<hipMemAllocationType>(0x40000000);  // hipMemAllocationTypeUncached
    }
    MORI_SHMEM_WARN(
        "CCO uncached window requested but ROCm build {} has a known "
        "hipMemAllocationTypeUncached issue; falling back to Pinned memory",
        HIP_VERSION_GITHASH);
    return hipMemAllocationTypePinned;
#else
    MORI_SHMEM_WARN(
        "CCO uncached window requested but ROCm version does not support "
        "hipMemAllocationTypeUncached; falling back to Pinned memory");
    return hipMemAllocationTypePinned;
#endif
  }();
  return type;
}

// Symmetric-window VMM defaults to uncached (fine-grained) so remote P2P
// accesses stay coherent. CCO_UNCACHED_WINDOW=0 selects coarse-grained pinned memory.
static hipMemAllocationType CcoWindowAllocType() {
  static const auto type = [] {
    const char* e = getenv("CCO_UNCACHED_WINDOW");
    return e && atoi(e) == 0 ? hipMemAllocationTypePinned : CcoUncachedWindowAllocType();
  }();
  return type;
}

// Local slot base = the VA where this rank's slice of the flat VA starts.
// Used as HeapVAManager's baseAddr so Allocate() returns dereferenceable
// localVa directly. Guaranteed non-zero because flatBase comes from
// hipMemAddressReserve.
static uintptr_t LocalSlotBase(const ccoComm* comm) {
  return reinterpret_cast<uintptr_t>(comm->flatBase) +
         static_cast<uintptr_t>(comm->lsaRank) * comm->perRankSize;
}

/* ========================================================================== */
/*                              ccoCommCreate                              */
/* ========================================================================== */

int ccoGetUniqueId(ccoUniqueId* uniqueId) {
  if (!uniqueId) return -1;
  static_assert(sizeof(application::UniqueId) <= sizeof(ccoUniqueId),
                "ccoUniqueId must be large enough to hold application::UniqueId");
  // Encode rank 0's socket rendezvous endpoint into the id; non-root ranks
  // connect here during ccoCommCreate, so the address+port must be concrete.
  // Pick a free port by random probe-bind (zero-config, no fixed port to
  // collide) — same scheme as shmem's ShmemGetUniqueId. Interface from
  // MORI_SOCKET_IFNAME, else the first non-loopback NIC. Caller broadcasts the
  // POD id to every rank out-of-band.
  const char* ifname = std::getenv("MORI_SOCKET_IFNAME");
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> portDis(10000, 60000);
  constexpr int kMaxPortRetries = 20;

  try {
    for (int attempt = 0; attempt < kMaxPortRetries; attempt++) {
      int port = portDis(gen);
      int probeFd = socket(AF_INET, SOCK_STREAM, 0);
      if (probeFd < 0) continue;
      int opt = 1;
      setsockopt(probeFd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
      struct sockaddr_in probeAddr{};
      probeAddr.sin_family = AF_INET;
      probeAddr.sin_port = htons(static_cast<uint16_t>(port));
      probeAddr.sin_addr.s_addr = htonl(INADDR_ANY);
      if (bind(probeFd, reinterpret_cast<struct sockaddr*>(&probeAddr), sizeof(probeAddr)) == 0) {
        close(probeFd);
        application::UniqueId appUid =
            ifname
                ? application::SocketBootstrapNetwork::GenerateUniqueIdWithInterface(ifname, port)
                : application::SocketBootstrapNetwork::GenerateUniqueIdWithLocalAddr(port);
        std::memset(uniqueId, 0, sizeof(*uniqueId));
        std::memcpy(uniqueId, &appUid, sizeof(appUid));
        return 0;
      }
      close(probeFd);
    }
  } catch (const std::exception& e) {
    MORI_SHMEM_ERROR("ccoGetUniqueId failed: {} (set MORI_SOCKET_IFNAME=<iface>)", e.what());
    return -1;
  }
  MORI_SHMEM_ERROR("ccoGetUniqueId: no free port after {} attempts", kMaxPortRetries);
  return -1;
}

// Internal bootstrap helper: caller-provided transport (ownership transferred to
// the comm; Finalize()d + deleted in ccoCommDestroy). Not part of the public API
// — the ccoUniqueId overload below builds the built-in socket bootstrap and
// delegates here.
static int ccoCommCreateImpl(application::BootstrapNetwork* bootNet, size_t perRankVmmSize,
                             ccoComm** outComm);

// Self-contained overload: build cco's built-in socket bootstrap from the id and
// delegate to the internal helper, which takes ownership (the socket bootstrap is
// Finalize()d + deleted in ccoCommDestroy).
int ccoCommCreate(const ccoUniqueId& uniqueId, int nRanks, int rank, size_t perRankVmmSize,
                  ccoComm** outComm) {
  if (!outComm || nRanks <= 0 || rank < 0 || rank >= nRanks) return -1;
  application::UniqueId appUid;
  std::memcpy(&appUid, &uniqueId, sizeof(appUid));
  auto* boot = new application::SocketBootstrapNetwork(appUid, rank, nRanks);
  *outComm = nullptr;
  try {
    return ccoCommCreateImpl(boot, perRankVmmSize, outComm);
  } catch (...) {  // a bootstrap step failed: close the sockets, so no peer waits on them
    ccoComm* comm = *outComm;
    *outComm = nullptr;
    if (comm) delete comm->ctx;
    boot->Finalize();
    delete boot;
    delete comm;
    throw;
  }
}

// The LSA team is always the contiguous rank range [myNodeStart, myNodeStart+
// lsaSize) — its width is set by the topology step (same host by default, same
// vPOD when grouping is enabled). Membership + flat-VA index derive purely from
// that range, so the same formula covers intra-node, cross-node-vPOD, and
// whole-world layouts.
static bool CcoCanLsaMapPeer(const ccoComm* comm, int pe) {
  if (pe == comm->rank) return false;
  return pe >= comm->myNodeStart && pe < comm->myNodeStart + comm->lsaSize;
}

static int CcoPeToLsaRank(const ccoComm* comm, int pe) { return pe - comm->myNodeStart; }

static bool CcoReadSysfsLine(const std::string& path, std::string& out) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) return false;
  char buf[128] = {0};
  bool ok = fgets(buf, sizeof(buf), f) != nullptr;
  fclose(f);
  if (!ok) return false;
  out = buf;
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
    out.pop_back();
  return true;
}

// Parse "9217fed9-c6cf-4c9e-9d9c-7110b90917cc" into 16 bytes; false (zeros) if
// it isn't a well-formed, non-zero UUID.
static bool CcoParseUuid(const std::string& s, unsigned char out[16]) {
  memset(out, 0, 16);
  int b = 0;
  unsigned hi = 0;
  bool haveHi = false, any = false;
  for (char c : s) {
    if (c == '-') continue;
    int v;
    if (c >= '0' && c <= '9')
      v = c - '0';
    else if (c >= 'a' && c <= 'f')
      v = c - 'a' + 10;
    else if (c >= 'A' && c <= 'F')
      v = c - 'A' + 10;
    else
      return false;
    if (!haveHi) {
      hi = v;
      haveHi = true;
    } else {
      if (b >= 16) return false;
      out[b] = static_cast<unsigned char>((hi << 4) | v);
      if (out[b]) any = true;
      b++;
      haveHi = false;
    }
  }
  return b == 16 && !haveHi && any;
}

// Read the local GPU's UALink fabric identity from sysfs, mirroring RCCL's
// alt_rsmi ARSMI_get_fabric_info. True only if the fabric is present and the
// accelerator is ACTIVE/READY (i.e. usable for cross-node LSA).
static bool CcoReadFabricKey(CcoLsaKey* key) {
  auto notReady = [key](const std::string& why) {
    snprintf(key->ualink, sizeof(key->ualink), "%s", why.c_str());
    return false;
  };
  if (!key->bdf[0]) return notReady("no PCI address");
  std::string dir = std::string("/sys/bus/pci/devices/") + key->bdf + "/ualink";

  std::string link, state, ppod;
  if (!CcoReadSysfsLine(dir + "/link_type", link)) return notReady("none");  // not a UALink GPU
  if (link != "UALoE" && link != "UALLink") return notReady(link);
  if (!CcoReadSysfsLine(dir + "/accel_state", state)) return notReady(link + "/no accel_state");
  if (state != "active" && state != "ready") return notReady(link + "/" + state);  // not usable yet
  if (!CcoReadSysfsLine(dir + "/ppod_id", ppod) || !CcoParseUuid(ppod, key->ppodId))
    return notReady(link + "/bad ppod_id");  // zero/garbage UUID

  std::string v;
  key->vpodId = CcoReadSysfsLine(dir + "/vpod_id", v) ? atoi(v.c_str()) : 0;
  key->vpodSize = CcoReadSysfsLine(dir + "/vpod_size", v) ? atoi(v.c_str()) : 0;
  snprintf(key->ualink, sizeof(key->ualink), "%s/%s", link.c_str(), state.c_str());
  key->mode = CCO_LSA_FABRIC;
  return true;
}

// Compute this rank's LSA-team key by the precedence above.
static void CcoComputeLsaKey(int hipDev, CcoLsaKey* key) {
  memset(key, 0, sizeof(*key));
  key->mode = CCO_LSA_HOST;
  gethostname(key->host, sizeof(key->host) - 1);
  char bdf[32] = {0};
  if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), hipDev) == hipSuccess) {
    for (char* p = bdf; *p; ++p) *p = static_cast<char>(tolower(*p));
    snprintf(key->bdf, sizeof(key->bdf), "%s", bdf);
  }
  const char* dis = getenv("MORI_CCO_FABRIC_DISABLE");
  if (dis && atoi(dis) != 0) {  // forced host-only
    key->fabricDisabled = 1;
    return;
  }
  const char* mv = getenv("MORI_VPOD_ID");
  if (mv && *mv) {
    key->mode = CCO_LSA_MANUAL;
    key->vpodId = atoi(mv);
    return;
  }
  const char* w = getenv("MORI_CCO_FABRIC_CROSSNODE_LSA");
  if (w && atoi(w) != 0) {  // whole world = one team
    key->mode = CCO_LSA_MANUAL;
    key->vpodId = 0;
    return;
  }
  CcoReadFabricKey(key);  // sets FABRIC on success, leaves HOST otherwise
}

// By default a cross-node hipMemSetAccess failure is fatal at register time
// (fail loudly instead of leaving a silently-unusable peer mapping that faults
// mid-kernel). MORI_CCO_FABRIC_LENIENT=1 restores continue-on-failure, for
// fabrics where the import itself already grants access.
static bool CcoFabricLenient() {
  const char* e = getenv("MORI_CCO_FABRIC_LENIENT");
  return e && atoi(e) != 0;
}

// Zero a symmetric-window buffer WITHOUT hipMemset. On UALink fabric-exportable
// pools hipMemset returns hipErrorOutOfMemory (observed on ROCm 7.15), so we
// initialize via chunked host->device copies from a small zeroed staging buffer
// (host-only HIP runtime API — mori_cco links hip::host, not device code).
static hipError_t CcoZeroWindowMem(void* ptr, size_t bytes) {
  if (bytes == 0) return hipSuccess;
  const size_t chunk = std::min<size_t>(bytes, 4u << 20);  // 4 MB staging
  std::vector<char> zeros(chunk, 0);
  char* dst = static_cast<char*>(ptr);
  for (size_t off = 0; off < bytes; off += chunk) {
    size_t n = std::min(chunk, bytes - off);
    hipError_t e = hipMemcpy(dst + off, zeros.data(), n, hipMemcpyHostToDevice);
    if (e != hipSuccess) return e;
  }
  return hipSuccess;
}

// Warn when the kernel lacks CONFIG_PCI_P2PDMA: a peer window import is then pinned in
// system memory instead of mapped peer-to-peer, and KFD may keep every rank's queues
// evicted. p2pdma.c is built only with that option, so its symbol in
// /proc/kallsyms ("<addr> <type> <name> [module]") tells, with or without a readable
// kernel config. dma_buf_attach is always built: seeing it shows the names are listed.
static void CcoWarnIfNoDmabufP2P() {
  std::ifstream ksyms("/proc/kallsyms");
  std::string addr, type, name;
  bool listed = false, p2p = false;
  while (!p2p && ksyms >> addr >> type >> name) {
    ksyms.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    listed |= name == "dma_buf_attach";
    p2p = name == "pci_p2pdma_distance_many";
  }
  if (listed && !p2p) {
    MORI_SHMEM_WARN(
        "ccoCommCreate: kernel lacks CONFIG_PCI_P2PDMA — peer window imports may be pinned in "
        "system memory and leave KFD queues evicted");
  }
}

static int ccoCommCreateImpl(application::BootstrapNetwork* bootNet, size_t perRankVmmSize,
                             ccoComm** outComm) {
  // Pin this thread to its GPU's NUMA-local CPUs before the bootstrap, the
  // Context and any worker thread below (new threads inherit the affinity).
  // This is the bind site for the CCO path; src/shmem/init.cpp binds the shmem
  // path, so without this call a CCO-only job runs unbound. Unbound, two
  // per-node ranks can land on the two SMT siblings of one core and both run at
  // half speed. Requires the caller to have
  // hipSetDevice()'d, the same contract step 2 below relies on when it caches
  // comm->hipDev. MORI_IGNORE_CPU_AFFINITY=1 disables.
  application::BindCallingThreadToGpuNumaOnce();

  auto* comm = new ccoComm();
  *outComm = comm;

  // Step 1: bootstrap
  comm->bootNet = bootNet;
  comm->bootNet->Initialize();
  comm->rank = comm->bootNet->GetLocalRank();
  comm->worldSize = comm->bootNet->GetWorldSize();

  // Derive a shared group ID (rank 0's pid) for unique LocalBootstrap socket paths
  int64_t myPid = static_cast<int64_t>(getpid());
  std::vector<int64_t> allPids(comm->worldSize);
  comm->bootNet->Allgather(&myPid, allPids.data(), sizeof(int64_t));
  comm->groupId = allPids[0];

  MORI_SHMEM_TRACE("ccoCommCreate: rank={} worldSize={} groupId={}", comm->rank, comm->worldSize,
                   comm->groupId);

  // Step 2: context (peer capabilities). NICs stay closed until a peer needs RDMA (below).
  comm->ctx = new application::Context(*comm->bootNet, /*deferRdma=*/true);
  comm->defaultNumQpPerPe = comm->ctx->GetNumQpPerPe();

  // Cache the bound device once (used by topology detection below and later by
  // ccoMemAlloc / ccoWindowRegister). Callers MUST keep the calling thread bound
  // to this device for any later CCO API on this comm.
  HIP_RUNTIME_CHECK(hipGetDevice(&comm->hipDev));
  comm->peerHipDevs.assign(comm->worldSize, comm->hipDev);
  comm->bootNet->Allgather(&comm->hipDev, comm->peerHipDevs.data(), sizeof(int));

  // Step 2.5: detect LSA (Local Symmetric Access) team topology.
  // Membership is a HARDWARE fact — peers whose memory this rank can load/store
  // through a flat VA — captured before transport policy: same host by default,
  // or the same vPOD (a scale-up UALink fabric domain that may span hosts) when
  // fabric/manual grouping applies (see CcoComputeLsaKey).
  //
  // HARD CONTRACT — violations are fatal:
  //   (a) LSA-major contiguous ranks (team peers form a single block)
  //   (b) every rank observes the same lsaSize
  // Both are required by the flat-VA formula `lsaFlatBase + lsaRank * stride`.

  // Each rank computes its LSA-team key (host / manual vPOD / UALink fabric),
  // then we allgather + decide the job-wide grouping (CcoDecideLsaGrouping).
  CcoLsaKey myKey;
  CcoComputeLsaKey(comm->hipDev, &myKey);
  myKey.hostLead = comm->rank;
  for (int pe = 0; pe < comm->rank; pe++) {
    if (comm->ctx->GetPeerCapabilities(pe).sameHost) {
      myKey.hostLead = pe;
      break;
    }
  }
  std::vector<CcoLsaKey> allKeys(comm->worldSize);
  comm->bootNet->Allgather(&myKey, allKeys.data(), sizeof(CcoLsaKey));

  const CcoLsaDecision lsa = CcoDecideLsaGrouping(allKeys);
  const bool vpodMode = lsa.grouping == CcoLsaGrouping::kVpod;
  if (lsa.grouping == CcoLsaGrouping::kManualPartial) {
    MORI_SHMEM_ERROR(
        "ccoCommCreate: MORI_VPOD_ID set on {}/{} ranks — manual vPOD grouping must "
        "be all-or-none across the job.",
        lsa.manualCnt, comm->worldSize);
  } else if (lsa.grouping == CcoLsaGrouping::kBrokenVpod) {
    if (comm->rank == 0) {
      MORI_SHMEM_ERROR(
          "ccoCommCreate: UALink vPOD ({}) spans hosts, but these ranks on its hosts are not on "
          "a ready fabric: {}. Fix it, or set MORI_CCO_FABRIC_DISABLE=1 on every rank.",
          CcoLsaKeyName(allKeys[lsa.vpodRank]), CcoLsaRankList(allKeys, lsa.notReady));
    } else {
      MORI_SHMEM_ERROR(
          "ccoCommCreate: a UALink vPOD that spans hosts is missing ranks; see rank 0");
    }
  } else if (lsa.grouping == CcoLsaGrouping::kHost && comm->rank == 0) {
    if (!lsa.notReady.empty() && lsa.spansHosts && lsa.disabledCnt == 0) {
      MORI_SHMEM_WARN(
          "ccoCommCreate: the UALink fabric is ready on only {}/{} ranks; using host LSA, so "
          "the hosts reach each other over RDMA only. Not ready: {}",
          lsa.fabricCnt, comm->worldSize, CcoLsaRankList(allKeys, lsa.notReady));
    } else if (!lsa.notReady.empty()) {
      MORI_SHMEM_INFO("ccoCommCreate: UALink fabric ready on only {}/{} ranks — using host LSA{}",
                      lsa.fabricCnt, comm->worldSize,
                      lsa.disabledCnt ? " (MORI_CCO_FABRIC_DISABLE)" : "");
    }
  }
  if (lsa.grouping == CcoLsaGrouping::kManualPartial ||
      lsa.grouping == CcoLsaGrouping::kBrokenVpod) {
    delete comm->ctx;
    comm->bootNet->Finalize();
    delete comm->bootNet;
    delete comm;
    *outComm = nullptr;
    return -1;
  }
  bool lsaSpansHosts = false;
  {
    int lsaCount = 0;
    int firstInTeam = comm->rank;
    int lastInTeam = comm->rank;
    for (int pe = 0; pe < comm->worldSize; pe++) {
      const auto& cap = comm->ctx->GetPeerCapabilities(pe);
      const bool sameHost = (pe == comm->rank) || cap.sameHost;
      const bool inTeam = vpodMode ? CcoLsaKeySame(allKeys[pe], myKey) : sameHost;
      if (inTeam) {
        if (pe < firstInTeam) firstInTeam = pe;
        if (pe > lastInTeam) lastInTeam = pe;
        lsaCount++;
        if (!sameHost) lsaSpansHosts = true;  // team member on another host
      }
    }

    if (lastInTeam - firstInTeam + 1 != lsaCount) {
      MORI_SHMEM_ERROR(
          "ccoCommCreate: non-contiguous lsa membership "
          "(rank {}: first={} last={} count={}). CCO requires "
          "LSA-major contiguous rank layout. Reorder ranks in your "
          "launch (mpirun -host A:N,B:N or equivalent), or align MORI_VPOD_ID "
          "with contiguous rank blocks.",
          comm->rank, firstInTeam, lastInTeam, lsaCount);
      delete comm->ctx;
      comm->bootNet->Finalize();
      delete comm->bootNet;
      delete comm;
      *outComm = nullptr;
      return -1;
    }

    std::vector<int> allLsaSizes(comm->worldSize);
    comm->bootNet->Allgather(&lsaCount, allLsaSizes.data(), sizeof(int));
    for (int r = 0; r < comm->worldSize; r++) {
      if (allLsaSizes[r] != lsaCount) {
        MORI_SHMEM_ERROR(
            "ccoCommCreate: heterogeneous lsa sizes detected "
            "(my rank {} sees lsaSize={}, rank {} sees lsaSize={}). "
            "CCO requires uniform LSA-team size across all ranks.",
            comm->rank, lsaCount, r, allLsaSizes[r]);
        delete comm->ctx;
        comm->bootNet->Finalize();
        delete comm->bootNet;
        delete comm;
        *outComm = nullptr;
        return -1;
      }
    }

    comm->lsaSize = lsaCount;
    comm->myNodeStart = firstInTeam;
    comm->lsaRank = comm->rank - firstInTeam;

    // Sanity: on a UALink fabric the team should match the reported vpod_size
    // (a mismatch just means a subset of the vPOD was launched — informational).
    if (vpodMode && myKey.mode == CCO_LSA_FABRIC && myKey.vpodSize > 0 &&
        lsaCount != myKey.vpodSize) {
      MORI_SHMEM_INFO(
          "ccoCommCreate: LSA team size {} != UALink vpod_size {} (subset of the vPOD "
          "launched?)",
          lsaCount, myKey.vpodSize);
    }

    MORI_SHMEM_INFO(
        "ccoCommCreate: lsa topology rank={} lsaSize={} lsaRank={} lsaStart={} "
        "mode={} spansHosts={}",
        comm->rank, comm->lsaSize, comm->lsaRank, comm->myNodeStart,
        (vpodMode ? (myKey.mode == CCO_LSA_FABRIC ? "fabric" : "manual") : "host"), lsaSpansHosts);
  }

  // Step 3: reserve flat VA. Always 4GB-aligned so stride4G = perRankSize >> 32
  // is lossless. perRankVmmSize == 0 defaults to GPU total memory.
  if (perRankVmmSize == 0) {
    size_t freeMem = 0, totalMem = 0;
    HIP_RUNTIME_CHECK(hipMemGetInfo(&freeMem, &totalMem));
    perRankVmmSize = totalMem;
  }
  perRankVmmSize = AlignUp(perRankVmmSize, 1ULL << 32);
  comm->perRankSize = perRankVmmSize;

  // Probe fabric handle support: try to allocate + export with the fabric
  // handle type. If it works, all subsequent allocations use fabric handles
  // (64-byte tokens exchangeable via Allgather) instead of dma-buf FDs
  // (which require Unix socket + SCM_RIGHTS).
  {
    hipMemAllocationProp probeProp = {};
    probeProp.type = hipMemAllocationTypePinned;
    probeProp.requestedHandleType = hipMemHandleTypeFabricCompat;
    probeProp.location.type = hipMemLocationTypeDevice;
    probeProp.location.id = comm->hipDev;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    probeProp.allocFlags.gpuDirectRDMACapable = 1;
#endif

    size_t probeGranularity = 0;
    hipError_t probeErr = hipMemGetAllocationGranularity(&probeGranularity, &probeProp,
                                                         hipMemAllocationGranularityRecommended);
    if (probeErr == hipSuccess && probeGranularity > 0) {
      hipMemGenericAllocationHandle_t probeHandle = 0;
      probeErr = hipMemCreate(&probeHandle, probeGranularity, &probeProp, 0);
      if (probeErr == hipSuccess) {
        hipMemFabricHandle_compat_t probeFabric;
        probeErr = hipMemExportToShareableHandle(&probeFabric, probeHandle,
                                                 hipMemHandleTypeFabricCompat, 0);
        (void)hipMemRelease(probeHandle);
        if (probeErr == hipSuccess) {
          comm->handleType = static_cast<int>(hipMemHandleTypeFabricCompat);
          MORI_SHMEM_INFO("ccoCommCreate: fabric handle probe succeeded");
        }
      }
    }
    if (comm->handleType != static_cast<int>(hipMemHandleTypeFabricCompat)) {
      // A failed probe is an expected fallback, but it leaves the runtime's sticky
      // last-error set; the next framework call that checks hipGetLastError()
      // (e.g. a torch kernel launch) would report it as its own error.
      (void)hipGetLastError();
      MORI_SHMEM_INFO("ccoCommCreate: fabric handle probe failed, using FD path");
      // Peers import windows as dma-bufs on this path. One report per host.
      if (comm->lsaSize > 1 && comm->lsaRank == 0) CcoWarnIfNoDmabufP2P();
    }
  }

  // Cross-node LSA: when the LSA team (vPOD) spans hosts, its peers are only
  // reachable through fabric handles mapped into the flat VA. lsaSize/myNodeStart
  // already describe the (contiguous) team; here we just require fabric and flag
  // that peer mapping must go cross-node (fabric import, no hipDeviceEnablePeer-
  // Access). A scale-up fabric is mandatory — fail loudly if it's missing.
  if (lsaSpansHosts) {
    if (comm->handleType != static_cast<int>(hipMemHandleTypeFabricCompat)) {
      MORI_SHMEM_ERROR(
          "ccoCommCreate: LSA team spans hosts (cross-node vPOD, lsaSize={}) but fabric "
          "handle support is unavailable — cannot map peer VAs across nodes. Fix the "
          "fabric/driver, or scope MORI_VPOD_ID to a single host.",
          comm->lsaSize);
      delete comm->ctx;
      comm->bootNet->Finalize();
      delete comm->bootNet;
      delete comm;
      *outComm = nullptr;
      return -1;
    }
    comm->fabricCrossNodeLsa = true;
    MORI_SHMEM_INFO("ccoCommCreate: cross-node vPOD LSA enabled (lsaSize={} spans hosts)",
                    comm->lsaSize);
  }

  // Query granularity with the SAME allocProp MemAlloc will use — granularity
  // can shift when requestedHandleType (FD export vs fabric) is enabled.
  hipMemAllocationProp allocProp = {};
  allocProp.type = CcoWindowAllocType();
  allocProp.requestedHandleType = static_cast<hipMemAllocationHandleType>(comm->handleType);
  allocProp.location.type = hipMemLocationTypeDevice;
  allocProp.location.id = comm->hipDev;

  size_t granularity = 0;
  // Flat VA covers the LSA team (world-wide when fabricCrossNodeLsa).
  size_t totalVaSize = static_cast<size_t>(comm->lsaSize) * perRankVmmSize;
  {
    vmmProcessLock vmmLock;
    HIP_RUNTIME_CHECK(hipMemGetAllocationGranularity(&granularity, &allocProp,
                                                     hipMemAllocationGranularityRecommended));
    comm->vmmGranularity = granularity;
    HIP_RUNTIME_CHECK(hipMemAddressReserve(&comm->flatBase, totalVaSize, granularity, nullptr, 0));
  }
  MORI_SHMEM_TRACE(
      "ccoCommCreate: flatBase={} totalVA={} (lsaSize={} x perRankSize={}) granularity={}",
      comm->flatBase, totalVaSize, comm->lsaSize, perRankVmmSize, granularity);

  // Per-rank slot allocator. baseAddr is THIS rank's slot in the flat VA,
  // so vaManager->Allocate() returns a dereferenceable localVa directly.
  // flatBase + lsaRank*perRankSize is granularity-aligned (perRankSize is
  // 4 GiB-aligned) and non-zero (kernel-allocated VA), satisfying
  // HeapVAManager's invariants.
  comm->vaManager.reset(new application::HeapVAManager(LocalSlotBase(comm), perRankVmmSize, 0));

  HIP_RUNTIME_CHECK(hipHostMalloc(&comm->fault, sizeof(*comm->fault), hipHostMallocCoherent));
  std::memset(comm->fault, 0, sizeof(*comm->fault));
  ccoCommCtl ctl = {};
  ctl.host = comm->fault;
  HIP_RUNTIME_CHECK(hipMalloc(&comm->ctl, sizeof(ctl)));
  HIP_RUNTIME_CHECK(hipMemcpy(comm->ctl, &ctl, sizeof(ctl), hipMemcpyHostToDevice));

  // SDMA queues are set up in ccoDevCommCreate, where reqs.sdmaQueueCount is
  // known; sdmaNumQueue stays 0 until then.

  // RDMA QP endpoints are NOT pre-allocated here. ccoDevCommCreate builds
  // a fresh QP set per DevComm via ctx->CreateAdditionalEndpoints, sized by
  // reqs.gdaContextCount, so multiple DevComms can coexist with independent
  // QP state.

  // Every peer is LSA-mapped on a single node, so windows need no MR until a FULL DevComm.
  comm->windowMrsEnabled = comm->lsaSize < comm->worldSize;
  // Peers outside the LSA team are reached over RDMA; otherwise only a FULL DevComm opens the NIC.
  if (comm->lsaSize < comm->worldSize) comm->ctx->EnsureRdmaTransport();

  MORI_SHMEM_INFO(
      "ccoCommCreate: rank={}/{} groupId={} flatBase={} perRankSize={} "
      "granularity={} defaultNumQpPerPe={} rdma={} fabric={}",
      comm->rank, comm->worldSize, comm->groupId, comm->flatBase, comm->perRankSize,
      comm->vmmGranularity, comm->defaultNumQpPerPe, comm->ctx->RdmaTransportEnabled(),
      comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat));
  return 0;
}

int ccoCommLsaSize(const ccoComm* comm) { return comm ? comm->lsaSize : -1; }

/* ========================================================================== */
/*                              Bounded waits                                 */
/* ========================================================================== */

int ccoCommSetWaitTimeout(ccoComm* comm, double seconds) {
  constexpr double kMaxSeconds = 1e9;
  if (!comm || !(seconds >= 0) || seconds > kMaxSeconds) return -1;
  uint64_t ticks = static_cast<uint64_t>(seconds * CCO_STEADY_HZ);
  if (seconds > 0 && ticks == 0) ticks = 1;
  const uint32_t handled = 1;
  hipError_t err = hipMemcpy(&comm->ctl->handled, &handled, sizeof(handled), hipMemcpyHostToDevice);
  if (err == hipSuccess) {
    err = hipMemcpy(&comm->ctl->timeoutTicks, &ticks, sizeof(ticks), hipMemcpyHostToDevice);
  }
  if (err != hipSuccess) MORI_SHMEM_ERROR("ccoCommSetWaitTimeout: {}", hipGetErrorString(err));
  return err == hipSuccess ? 0 : -1;
}

int ccoCommAbort(ccoComm* comm) {
  if (!comm) return -1;
  __atomic_store_n(&comm->fault->abort, 1u, __ATOMIC_RELEASE);
  return 0;
}

int ccoCommGetFault(ccoComm* comm, ccoCommFault* fault) {
  if (!comm || !fault) return -1;
  *fault = ccoCommFault{};
  const uint32_t code = __atomic_load_n(&comm->fault->code, __ATOMIC_ACQUIRE);
  if (code == CCO_COMM_OK) return 0;
  fault->code = static_cast<int>(code);
  fault->peer = comm->fault->peer;
  for (int i = 0; i < 8; ++i) {
    fault->where[i] = static_cast<char>(comm->fault->where >> (8 * i));
  }
  return 1;
}

int ccoCommSkipRanks(ccoComm* comm, const uint64_t ranks[2]) {
  if (!comm || !ranks || comm->rank >= 128 || (ranks[comm->rank / 64] >> (comm->rank % 64)) & 1) {
    return -1;
  }
  const hipError_t err =
      hipMemcpy(comm->ctl->skipped, ranks, sizeof(comm->ctl->skipped), hipMemcpyHostToDevice);
  if (err != hipSuccess) MORI_SHMEM_ERROR("ccoCommSkipRanks: {}", hipGetErrorString(err));
  return err == hipSuccess ? 0 : -1;
}

int ccoCommClearFault(ccoComm* comm) {
  if (!comm) return -1;
  const uint32_t zero = 0;
  const hipError_t err = hipMemcpy(&comm->ctl->tripped, &zero, sizeof(zero), hipMemcpyHostToDevice);
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoCommClearFault: {}", hipGetErrorString(err));
    return -1;
  }
  __atomic_store_n(&comm->fault->abort, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&comm->fault->code, 0u, __ATOMIC_RELEASE);
  return 0;
}

/* ========================================================================== */
/*                             ccoCommDestroy                              */
/* ========================================================================== */

int ccoCommDestroy(ccoComm* comm) {
  if (!comm) return 0;

  MORI_SHMEM_TRACE("ccoCommDestroy: rank={}", comm->rank);

  // Stop engines of DevComms never destroyed: their threads post against the
  // window MRs and the PD (comm->ctx) freed below. ccoDevCommDestroy(nullptr, &dc)
  // frees the rest.
  std::vector<std::pair<uint64_t, ccoProxyEngine*>> proxyEngines;
  {
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    proxyEngines.swap(comm->proxyEngines);
  }
  for (const auto& entry : proxyEngines) {
    MORI_SHMEM_WARN(
        "ccoCommDestroy: a DevComm with ccoProxy queues was not destroyed; "
        "stopping its proxy engine");
    ccoProxyEngineDestroy(entry.second);
  }

  // Safety net for callers that didn't pair every WindowRegister with a
  // matching Deregister: walk and properly deregister each straggler so
  // peer-imported handles, peer VA mappings, RDMA MRs, and GPU shadow
  // structs all get released. Each Deregister removes from comm->windows,
  // so iterate via .back() until empty.
  while (!comm->windows.empty()) {
    ccoWindowHost* wh = comm->windows.back();
    if (!wh || !wh->devPtr) {
      delete wh;
      comm->windows.pop_back();
      continue;
    }
    MORI_SHMEM_WARN(
        "ccoCommDestroy: window {} not deregistered by caller; "
        "auto-deregistering",
        wh->localPtr);
    (void)ccoWindowDeregister(comm, wh->devPtr);
  }

  // Safety net for callers that allocated symmetric memory but never freed it:
  // unmap + release each straggler (same as ccoMemFree) so no mappings remain
  // in the flat VA. hipMemAddressFree fails if any sub-range is still mapped.
  {
    vmmProcessLock vmmLock;
    std::vector<hipMemGenericAllocationHandle_t> handles;
    for (auto& [ptr, meta] : comm->allocTable) {
      (void)hipMemUnmap(static_cast<char*>(ptr) - meta.dataOffset, meta.size);
      handles.push_back(meta.physHandle);
    }
    // The unmaps waited for every device with access; write back the L2 while the pages are ours.
    mori::application::FlushL2BeforeRelease(handles);
    for (auto& [ptr, meta] : comm->allocTable) {
      (void)hipMemRelease(meta.physHandle);
      if (!meta.isFabric && meta.shareFd >= 0) close(meta.shareFd);
    }
  }
  comm->allocTable.clear();

  if (comm->sdmaDevHandles) HIP_RUNTIME_CHECK(hipFree(comm->sdmaDevHandles));
  for (auto** table : comm->sdmaOldHandles) HIP_RUNTIME_CHECK(hipFree(table));
  if (comm->ctl) HIP_RUNTIME_CHECK(hipFree(comm->ctl));
  if (comm->fault) HIP_RUNTIME_CHECK(hipHostFree(comm->fault));

  // Release flat VA — sized to match the reservation in ccoCommCreate.
  if (comm->flatBase) {
    size_t totalVaSize = static_cast<size_t>(comm->lsaSize) * comm->perRankSize;
    vmmProcessLock vmmLock;
    // Not fatal: after a creation that failed half way a mapping may be left, which costs only
    // address space, and a process that outlives its communicator must not exit over it.
    const hipError_t err = hipMemAddressFree(comm->flatBase, totalVaSize);
    if (err != hipSuccess) {
      MORI_SHMEM_ERROR("ccoCommDestroy: hipMemAddressFree: {}", hipGetErrorString(err));
      (void)hipGetLastError();
    }
  }

  // The context frees the GPU-side RDMA rings, which are uncached memory too.
  mori::application::FlushL2BeforeFree(comm->hipDev);
  delete comm->ctx;
  comm->bootNet->Finalize();
  delete comm->bootNet;

  delete comm;
  return 0;
}

/* ========================================================================== */
/*                              ccoMemAlloc                                */
/* ========================================================================== */

// ROCm before 7.14 accepts hipMemAllocationTypeUncached for a VMM allocation but still places it in
// the coarse-grained (cached) pool, so the request alone does not make the window uncached.
static bool CcoRuntimeHonoursUncachedVmm() {
  int version = 0;
  return hipRuntimeGetVersion(&version) == hipSuccess && version >= 71400000;
}

int ccoWindowUncached() {
  return CcoWindowAllocType() != hipMemAllocationTypePinned && CcoRuntimeHonoursUncachedVmm() ? 1
                                                                                              : 0;
}

static bool CcoIsUnsupportedAllocType(hipError_t err) {
  return err == hipErrorInvalidValue || err == hipErrorNotSupported;
}

static void CcoWarnUncachedFallback(hipError_t err) {
  static const bool warned = [&] {
    MORI_SHMEM_WARN("CCO_MEM_UNCACHED rejected by HIP runtime ({}); falling back to Pinned memory",
                    hipGetErrorString(err));
    return true;
  }();
  (void)warned;
}

static int ccoMemAllocWithType(ccoComm* comm, size_t size, void** outPtr,
                               hipMemAllocationType allocType, bool* outUnsupported = nullptr) {
  if (comm == nullptr || outPtr == nullptr) {
    MORI_SHMEM_ERROR("ccoMemAlloc: comm or outPtr is NULL");
    return -1;
  }
  if (size == 0) {
    *outPtr = nullptr;
    return 0;
  }
  application::ResetHipErrorOnExit hipErrorReset;

  hipMemAllocationProp allocProp = {};
  allocProp.type = allocType;
  allocProp.requestedHandleType = static_cast<hipMemAllocationHandleType>(comm->handleType);
  allocProp.location.type = hipMemLocationTypeDevice;
  allocProp.location.id = comm->hipDev;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // gpuDirectRDMACapable VMM can fail hipMemSetAccess under concurrent multi-process
  // allocation on some archs/drivers (observed: gfx942 multi-rank -> invalid argument).
  // Allow disabling via CCO_GDR_CAPABLE=0 to fall back to a plain device allocation.
  {
    const char* _gdr = getenv("CCO_GDR_CAPABLE");
    allocProp.allocFlags.gpuDirectRDMACapable = (_gdr && atoi(_gdr) == 0) ? 0 : 1;
  }
#endif

  // Reuse CommCreate's query for the default type; check overrides with their own properties.
  size_t granularity = comm->vmmGranularity;
  if (allocType != CcoWindowAllocType()) {
    vmmProcessLock vmmLock;
    hipError_t err = hipMemGetAllocationGranularity(&granularity, &allocProp,
                                                    hipMemAllocationGranularityRecommended);
    if (err != hipSuccess || granularity == 0) {
      if (outUnsupported && CcoIsUnsupportedAllocType(err)) {
        CcoWarnUncachedFallback(err);
        *outUnsupported = true;
        return -1;
      }
      MORI_SHMEM_ERROR("ccoMemAlloc: could not query allocation granularity: {}",
                       hipGetErrorString(err));
      return -1;
    }
    // The flat VA is only guaranteed aligned to vmmGranularity. Do not align
    // the slot to a larger boundary: the offset could then differ across ranks.
    if (granularity > comm->vmmGranularity) {
      size_t minimum = 0;
      err =
          hipMemGetAllocationGranularity(&minimum, &allocProp, hipMemAllocationGranularityMinimum);
      if (err != hipSuccess || minimum == 0) {
        MORI_SHMEM_ERROR("ccoMemAlloc: could not query minimum granularity: {}",
                         hipGetErrorString(err));
        return -1;
      }
      if (comm->vmmGranularity % minimum != 0) {
        MORI_SHMEM_ERROR(
            "ccoMemAlloc: minimum granularity {} incompatible with flat VA alignment {}", minimum,
            comm->vmmGranularity);
        return -1;
      }
    }
  }

  // ionic MRs over a >2 GiB VMM allocation that is not a 2 MiB multiple fail with ENOMEM.
  // Only the physical size is padded; the slot keeps vmmGranularity alignment.
  size_t alignedSize = AlignUp(size, std::max(granularity, comm->vmmGranularity));
  if (size > kMrPadThreshold) alignedSize = AlignUp(alignedSize, kMrPadAlign);

  // Reserve a slot via first-fit in the per-rank HeapVAManager. The returned
  // address IS the local VA for this rank's slot — directly dereferenceable.
  // 0 is the failure sentinel; baseAddr was set to flatBase + lsaRank*perRankSize
  // which is non-zero, so 0 unambiguously means failure.
  uintptr_t slotAddr = comm->vaManager->Allocate(alignedSize, comm->vmmGranularity);
  if (slotAddr == 0) {
    MORI_SHMEM_ERROR(
        "ccoMemAlloc: slot exhausted (no contiguous {} bytes free in perRankSize={}). "
        "Increase perRankVmmSize at ccoCommCreate or free unused allocations.",
        alignedSize, comm->perRankSize);
    return -1;
  }
  // slotOffset is the offset within the rank's perRankSize slot; needed for
  // peer-VA computation (peer's localVa = flatBase + peerLsaRank*stride + slotOffset).
  size_t slotOffset = static_cast<size_t>(slotAddr - LocalSlotBase(comm));

  MORI_SHMEM_TRACE("ccoMemAlloc: rank={} size={} alignedSize={} slotOffset={}", comm->rank, size,
                   alignedSize, slotOffset);

  // Return the reserved slot to the vaManager on any failure after this point.
  auto rollbackSlot = [&]() { (void)comm->vaManager->Free(slotAddr); };

  const bool useFabric = (comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat));

  hipMemGenericAllocationHandle_t physHandle = 0;
  hipError_t err = hipSuccess;
  void* localVa = reinterpret_cast<void*>(slotAddr);
  {
    vmmProcessLock vmmLock;
    err = hipMemCreate(&physHandle, alignedSize, &allocProp, 0);
    if (err != hipSuccess) {
      if (outUnsupported && CcoIsUnsupportedAllocType(err)) {
        CcoWarnUncachedFallback(err);
        *outUnsupported = true;
      } else {
        MORI_SHMEM_ERROR("ccoMemAlloc: hipMemCreate failed: {} ({})", static_cast<int>(err),
                         hipGetErrorString(err));
      }
      rollbackSlot();
      return -1;
    }

    err = hipMemMap(localVa, alignedSize, 0, physHandle, 0);
    if (err != hipSuccess) {
      MORI_SHMEM_ERROR("ccoMemAlloc: hipMemMap failed: {} ({})", static_cast<int>(err),
                       hipGetErrorString(err));
      (void)hipMemRelease(physHandle);
      rollbackSlot();
      return -1;
    }
  }

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = comm->hipDev;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  for (int retry = 0; retry < 5; retry++) {
    {
      vmmProcessLock vmmLock;
      err = hipMemSetAccess(localVa, alignedSize, &accessDesc, 1);
    }
    if (err == hipSuccess) break;
    usleep(1000 * (1 << retry));
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoMemAlloc: hipMemSetAccess failed after retries: {} ({})",
                     static_cast<int>(err), hipGetErrorString(err));
    {
      vmmProcessLock vmmLock;
      (void)hipMemUnmap(localVa, alignedSize);
      (void)hipMemRelease(physHandle);
    }
    rollbackSlot();
    return -1;
  }

  // Export a shareable handle for WindowRegister (P2P mapping + RDMA MR).
  // Fabric path: 64-byte token (exchangeable via Allgather — no Unix sockets).
  // FD path: dma-buf FD (exchanged via LocalBootstrapNetwork + SCM_RIGHTS).
  ccoComm::AllocMeta meta;
  meta.physHandle = physHandle;
  meta.isFabric = useFabric;
  meta.slotOffset = slotOffset;
  meta.size = alignedSize;
  meta.uncached =
      ((allocType != hipMemAllocationTypePinned) && CcoRuntimeHonoursUncachedVmm()) ? 1 : 0;

  if (useFabric) {
    err = hipMemExportToShareableHandle(&meta.fabricHandle, physHandle,
                                        hipMemHandleTypeFabricCompat, 0);
  } else {
    meta.shareFd = -1;
    err = hipMemExportToShareableHandle(reinterpret_cast<void*>(&meta.shareFd), physHandle,
                                        hipMemHandleTypePosixFileDescriptor, 0);
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoMemAlloc: hipMemExportToShareableHandle failed: {} ({})",
                     static_cast<int>(err), hipGetErrorString(err));
    {
      vmmProcessLock vmmLock;
      (void)hipMemUnmap(localVa, alignedSize);
      (void)hipMemRelease(physHandle);
    }
    rollbackSlot();
    return -1;
  }
  {
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    comm->allocTable[localVa] = meta;
  }

  *outPtr = localVa;
  MORI_SHMEM_TRACE("ccoMemAlloc: done, localPtr={}", localVa);
  return 0;
}

int ccoMemAllocEx(ccoComm* comm, size_t size, ccoMemType type, void** outPtr) {
  hipMemAllocationType allocType;
  switch (type) {
    case CCO_MEM_DEFAULT:
      allocType = CcoWindowAllocType();
      break;
    case CCO_MEM_CACHED:
      allocType = hipMemAllocationTypePinned;
      break;
    case CCO_MEM_UNCACHED:
      allocType = CcoUncachedWindowAllocType();
      break;
    default:
      MORI_SHMEM_ERROR("ccoMemAllocEx: invalid ccoMemType {}", static_cast<int>(type));
      return -1;
  }
  bool unsupported = false;
  bool* fallbackFlag = (type == CCO_MEM_UNCACHED && allocType != hipMemAllocationTypePinned)
                           ? &unsupported
                           : nullptr;
  int rc = ccoMemAllocWithType(comm, size, outPtr, allocType, fallbackFlag);
  if (rc != 0 && unsupported) {
    rc = ccoMemAllocWithType(comm, size, outPtr, hipMemAllocationTypePinned);
  }
  return rc;
}

int ccoMemAlloc(ccoComm* comm, size_t size, void** outPtr) {
  return ccoMemAllocEx(comm, size, CCO_MEM_DEFAULT, outPtr);
}

int ccoMemIsUncached(ccoComm* comm, const void* ptr, bool* uncached) {
  if (comm == nullptr || ptr == nullptr || uncached == nullptr) return -1;
  std::lock_guard<std::mutex> lock(comm->allocMutex);
  auto it = comm->allocTable.find(const_cast<void*>(ptr));
  if (it == comm->allocTable.end() || it->second.uncached < 0) return -1;
  *uncached = (it->second.uncached != 0);
  return 0;
}

/* ========================================================================== */
/*                              ccoMemImport                               */
/* ========================================================================== */

// Map an EXTERNAL HIP VMM allocation into this rank's flat-VA slot without
// allocating new physical memory. Mirrors ccoMemAlloc, except the physical
// handle comes from hipMemRetainAllocationHandle(externalPtr) instead of
// hipMemCreate. The retained handle is refcounted: ccoMemFree's hipMemRelease
// balances this retain; the external owner (e.g. torch.symm_mem) keeps its own
// mapping and refcount alive independently.
int ccoMemImport(ccoComm* comm, void* externalPtr, size_t size, void** outPtr) {
  if (outPtr == nullptr) {
    MORI_SHMEM_ERROR("ccoMemImport: outPtr is NULL");
    return -1;
  }
  if (externalPtr == nullptr || size == 0) {
    MORI_SHMEM_ERROR("ccoMemImport: externalPtr is NULL or size is 0");
    return -1;
  }

  // Recover the physical handle from the external mapping. Fails (e.g. for a
  // plain hipMalloc pointer, which is not VMM-backed).
  hipMemGenericAllocationHandle_t physHandle = 0;
  hipError_t err = hipSuccess;
  {
    vmmProcessLock vmmLock;
    err = hipMemRetainAllocationHandle(&physHandle, externalPtr);
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR(
        "ccoMemImport: hipMemRetainAllocationHandle failed: {} ({}) — externalPtr "
        "must point into a HIP VMM allocation",
        static_cast<int>(err), hipGetErrorString(err));
    return -1;
  }

  // externalPtr may sit inside the allocation (torch >= 2.14 puts its signal pad first): map the
  // whole handle and hand back slot + dataOffset.
  void* rangeBase = nullptr;
  size_t rangeSize = 0;
  err = hipMemGetAddressRange(&rangeBase, &rangeSize, externalPtr);
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoMemImport: hipMemGetAddressRange failed: {} ({})", static_cast<int>(err),
                     hipGetErrorString(err));
    (void)hipMemRelease(physHandle);
    return -1;
  }
  const size_t dataOffset =
      static_cast<size_t>(static_cast<char*>(externalPtr) - static_cast<char*>(rangeBase));
  if (dataOffset > UINT32_MAX) {  // ccoIbgdaWin::iovaBias is 32-bit
    MORI_SHMEM_ERROR("ccoMemImport: externalPtr {} is {} bytes into its allocation (max 4 GiB)",
                     externalPtr, dataOffset);
    (void)hipMemRelease(physHandle);
    return -1;
  }

  size_t alignedSize = AlignUp(dataOffset + size, comm->vmmGranularity);
  if (alignedSize > rangeSize) {
    MORI_SHMEM_ERROR(
        "ccoMemImport: offset {} + size {} (aligned {}) exceeds external allocation {} at {}",
        dataOffset, size, alignedSize, rangeSize, rangeBase);
    (void)hipMemRelease(physHandle);
    return -1;
  }

  uintptr_t slotAddr = comm->vaManager->Allocate(alignedSize, comm->vmmGranularity);
  if (slotAddr == 0) {
    MORI_SHMEM_ERROR("ccoMemImport: slot exhausted (need {} bytes, perRankSize={})", alignedSize,
                     comm->perRankSize);
    (void)hipMemRelease(physHandle);
    return -1;
  }
  size_t slotOffset = static_cast<size_t>(slotAddr - LocalSlotBase(comm));
  void* localVa = reinterpret_cast<void*>(slotAddr);
  auto rollbackSlot = [&]() { (void)comm->vaManager->Free(slotAddr); };

  const bool useFabric = (comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat));

  {
    vmmProcessLock vmmLock;
    err = hipMemMap(localVa, alignedSize, 0, physHandle, 0);
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoMemImport: hipMemMap failed: {} ({})", static_cast<int>(err),
                     hipGetErrorString(err));
    (void)hipMemRelease(physHandle);
    rollbackSlot();
    return -1;
  }

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = comm->hipDev;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  for (int retry = 0; retry < 5; retry++) {
    {
      vmmProcessLock vmmLock;
      err = hipMemSetAccess(localVa, alignedSize, &accessDesc, 1);
    }
    if (err == hipSuccess) break;
    usleep(1000 * (1 << retry));
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR("ccoMemImport: hipMemSetAccess failed after retries: {} ({})",
                     static_cast<int>(err), hipGetErrorString(err));
    {
      vmmProcessLock vmmLock;
      (void)hipMemUnmap(localVa, alignedSize);
      (void)hipMemRelease(physHandle);
    }
    rollbackSlot();
    return -1;
  }

  // Export a shareable handle for WindowRegister (P2P mapping + RDMA MR), same as
  // ccoMemAlloc. The retained handle is exportable iff the external allocation was
  // created with a compatible requestedHandleType (torch.symm_mem uses POSIX FD).
  ccoComm::AllocMeta meta;
  meta.physHandle = physHandle;
  meta.isFabric = useFabric;
  meta.slotOffset = slotOffset;
  meta.size = alignedSize;
  meta.dataOffset = dataOffset;
  hipMemAllocationProp importProp = {};
  if (hipMemGetAllocationPropertiesFromHandle(&importProp, physHandle) == hipSuccess) {
    constexpr int kUncachedType = 0x40000000;
    meta.uncached =
        (static_cast<int>(importProp.type) == kUncachedType && CcoRuntimeHonoursUncachedVmm()) ? 1
                                                                                               : 0;
  } else {
    (void)hipGetLastError();
  }
  if (useFabric) {
    err = hipMemExportToShareableHandle(&meta.fabricHandle, physHandle,
                                        hipMemHandleTypeFabricCompat, 0);
  } else {
    meta.shareFd = -1;
    err = hipMemExportToShareableHandle(reinterpret_cast<void*>(&meta.shareFd), physHandle,
                                        hipMemHandleTypePosixFileDescriptor, 0);
  }
  if (err != hipSuccess) {
    MORI_SHMEM_ERROR(
        "ccoMemImport: hipMemExportToShareableHandle failed: {} ({}) — external "
        "allocation may not support the comm's handle type",
        static_cast<int>(err), hipGetErrorString(err));
    {
      vmmProcessLock vmmLock;
      (void)hipMemUnmap(localVa, alignedSize);
      (void)hipMemRelease(physHandle);
    }
    rollbackSlot();
    return -1;
  }
  void* dataVa = static_cast<char*>(localVa) + dataOffset;
  {
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    comm->allocTable[dataVa] = meta;
  }

  *outPtr = dataVa;
  MORI_SHMEM_TRACE("ccoMemImport: done, externalPtr={} localPtr={} dataOffset={} size={}",
                   externalPtr, dataVa, dataOffset, alignedSize);
  return 0;
}

/* ========================================================================== */
/*                              ccoMemFree                                 */
/* ========================================================================== */

int ccoMemFree(ccoComm* comm, void* ptr) {
  if (ptr == nullptr) return 0;

  // Snapshot meta + return the slot to vaManager, then drop the cco mutex
  // before the (potentially slow) hipMem* calls so concurrent MemAlloc
  // isn't blocked. vaManager->Free takes its own mutex internally.
  ccoComm::AllocMeta meta;
  {
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    auto it = comm->allocTable.find(ptr);
    if (it == comm->allocTable.end()) {
      MORI_SHMEM_WARN("ccoMemFree: ptr {} not found", ptr);
      return -1;
    }
    meta = it->second;
    comm->allocTable.erase(it);
  }
  // mapBase == LocalSlotBase(comm) + meta.slotOffset == the address vaManager handed out.
  void* mapBase = static_cast<char*>(ptr) - meta.dataOffset;
  (void)comm->vaManager->Free(reinterpret_cast<uintptr_t>(mapBase));

  size_t alignedSize = meta.size;

  MORI_SHMEM_TRACE("ccoMemFree: rank={} ptr={} size={}", comm->rank, ptr, alignedSize);

  {
    vmmProcessLock vmmLock;
    hipError_t err = hipMemUnmap(mapBase, alignedSize);
    if (err != hipSuccess) {
      MORI_SHMEM_WARN("ccoMemFree: local hipMemUnmap failed: {} ({})", static_cast<int>(err),
                      hipGetErrorString(err));
    }
    // The unmap waited for every device with access; write back the L2 while the pages are ours.
    mori::application::FlushL2BeforeRelease(meta.physHandle);
    err = hipMemRelease(meta.physHandle);
    if (err != hipSuccess) {
      MORI_SHMEM_WARN("ccoMemFree: hipMemRelease failed: {} ({})", static_cast<int>(err),
                      hipGetErrorString(err));
    }
  }

  if (!meta.isFabric && meta.shareFd >= 0) close(meta.shareFd);

  return 0;
}

/* ========================================================================== */
/*                         ccoWindowRegister (ptr)                         */
/* ========================================================================== */

// Collective: register wh's RDMA MR, Allgather rkeys, publish lkey/rkeys into its device struct.
static void CcoWindowRegisterMr(ccoComm* comm, ccoWindowHost* wh, bool isFabric, int shareFd,
                                size_t dataOffset) {
  uint32_t lkey = 0;
  uint32_t localRkey = 0;
  uint32_t iovaBias = 0;

  application::RdmaDeviceContext* rdmaDevCtx = comm->ctx->GetRdmaDeviceContext();
  if (rdmaDevCtx) {
    application::RdmaMemoryRegion mr;
    if (isFabric && comm->iovaZeroMode) {
      // A fabric window has no shareFd, so export one. Device addressing is window-relative
      // (offset + iovaBias) as on the FD path, but RegisterRdmaMemoryRegionAuto registers iova=VA.
      uint64_t dmabufOffset = 0;
      int fabricFd = application::TryExportDmabufFd(wh->localPtr, wh->size, &dmabufOffset);
      if (fabricFd < 0) {
        MORI_SHMEM_ERROR(
            "CcoWindowRegisterMr: dma-buf export failed for fabric window (ptr={} size={}); GDA "
            "addresses windows by offset and needs an iova=0 MR",
            wh->localPtr, wh->size);
        throw std::runtime_error("cco: dma-buf export of a fabric window failed");
      }
      mr = rdmaDevCtx->RegisterRdmaMemoryRegionDmabufIova0(wh->localPtr, wh->size, fabricFd,
                                                           dmabufOffset);
      iovaBias = static_cast<uint32_t>(dmabufOffset);
      close(fabricFd);
    } else if (isFabric) {
      mr = rdmaDevCtx->RegisterRdmaMemoryRegionAuto(wh->localPtr, wh->size);
    } else if (comm->iovaZeroMode) {
      mr = rdmaDevCtx->RegisterRdmaMemoryRegionDmabufIova0(wh->localPtr, wh->size, shareFd,
                                                           dataOffset);
      iovaBias = static_cast<uint32_t>(dataOffset);
    } else {
      mr = rdmaDevCtx->RegisterRdmaMemoryRegionDmabuf(wh->localPtr, wh->size, shareFd,
                                                      MR_DEFAULT_ACCESS_FLAG, dataOffset);
    }
    lkey = mr.lkey;
    localRkey = mr.rkey;
  }

  std::vector<uint32_t> peerRkeys(comm->worldSize, 0);
  peerRkeys[comm->rank] = localRkey;
  comm->bootNet->Allgather(&localRkey, peerRkeys.data(), sizeof(uint32_t));

  HIP_RUNTIME_CHECK(hipMemcpy(wh->peerRkeys_gpu, peerRkeys.data(),
                              sizeof(uint32_t) * comm->worldSize, hipMemcpyHostToDevice));
  HIP_RUNTIME_CHECK(
      hipMemcpy(&wh->devPtr->ibgdaWin.lkey, &lkey, sizeof(lkey), hipMemcpyHostToDevice));
  HIP_RUNTIME_CHECK(hipMemcpy(&wh->devPtr->ibgdaWin.iovaBias, &iovaBias, sizeof(iovaBias),
                              hipMemcpyHostToDevice));

  MORI_SHMEM_INFO("ccoWindowRegister: rank={} win={} lkey={}", comm->rank, (void*)wh->devPtr, lkey);
  for (int pe = 0; pe < comm->worldSize; pe++) {
    MORI_SHMEM_INFO("  PE {}: rkey={}", pe, peerRkeys[pe]);
  }
}

int ccoWindowRegister(ccoComm* comm, void* ptr, size_t size, ccoWindow_t* outWin) {
  auto it = comm->allocTable.find(ptr);
  if (it == comm->allocTable.end()) {
    MORI_SHMEM_ERROR("ccoWindowRegister: ptr {} not in allocTable", ptr);
    return -1;
  }

  auto& meta = it->second;
  size_t slotOffset = meta.slotOffset;
  void* localPtr = ptr;
  int worldSize = comm->worldSize;
  int rank = comm->rank;
  const bool useFabric = meta.isFabric;

  size_t alignedSize = meta.size;

  MORI_SHMEM_TRACE("ccoWindowRegister: rank={} ptr={} size={} slotOffset={} fabric={}", rank, ptr,
                   size, slotOffset, useFabric);

  size_t dataOffset = meta.dataOffset;
  struct WindowMetaCheck {
    uint64_t dataOffset;
    uint64_t slotOffset;
    uint64_t alignedSize;
    uint64_t size;
    int32_t uncached;
    int32_t isFabric;
  };
  static_assert(sizeof(WindowMetaCheck) == 40, "WindowMetaCheck layout");
  WindowMetaCheck mine{dataOffset,
                       slotOffset,
                       alignedSize,
                       size,
                       static_cast<int32_t>(meta.uncached),
                       static_cast<int32_t>(useFabric ? 1 : 0)};
  std::vector<WindowMetaCheck> allMeta(worldSize);
  comm->bootNet->Allgather(&mine, allMeta.data(), sizeof(WindowMetaCheck));

  std::vector<int> p2pPeers;
  for (int pe = 0; pe < worldSize; pe++) {
    if (CcoCanLsaMapPeer(comm, pe)) {
      p2pPeers.push_back(pe);
    }
  }

  // Compare against rank 0 so every rank rejects the same mismatch before mapping peers.
  // CommCreate enforces uniform LSA team sizes, so the fabric check is also symmetric.
  const auto& expected = allMeta[0];
  for (int pe = 1; pe < worldSize; pe++) {
    const auto& peer = allMeta[pe];
    if (peer.dataOffset != expected.dataOffset) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} dataOffset {} differs from rank 0 ({})", pe,
                       peer.dataOffset, expected.dataOffset);
      return -1;
    }
    if (peer.slotOffset != expected.slotOffset) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} slotOffset {} differs from rank 0 ({})", pe,
                       peer.slotOffset, expected.slotOffset);
      return -1;
    }
    if (peer.alignedSize != expected.alignedSize) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} alignedSize {} differs from rank 0 ({})", pe,
                       peer.alignedSize, expected.alignedSize);
      return -1;
    }
    if (peer.size != expected.size) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} size {} differs from rank 0 ({})", pe, peer.size,
                       expected.size);
      return -1;
    }
    if (peer.uncached != expected.uncached) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} uncached {} differs from rank 0 ({})", pe,
                       peer.uncached, expected.uncached);
      return -1;
    }
    if (!p2pPeers.empty() && peer.isFabric != expected.isFabric) {
      MORI_SHMEM_ERROR("ccoWindowRegister: rank {} isFabric {} differs from rank 0 ({})", pe,
                       peer.isFabric, expected.isFabric);
      return -1;
    }
  }

  // P2P: exchange handles with LSA peers and map their slots into the flat VA.
  // Ownership of the imported handles is later transferred to ccoWindowHost.
  std::vector<hipMemGenericAllocationHandle_t> p2pImportedHandles;
  if (!p2pPeers.empty()) {
    // Common peer-mapping helpers shared by both fabric and FD paths.
    hipMemAccessDesc accessDesc = {};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = comm->hipDev;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;

    struct MappedPeer {
      hipMemGenericAllocationHandle_t handle;
      void* peerVa;
    };
    std::vector<MappedPeer> mappedPeers;
    mappedPeers.reserve(p2pPeers.size());

    auto rollbackMappedPeers = [&]() {
      vmmProcessLock vmmLock;
      for (auto& mp : mappedPeers) {
        (void)hipMemUnmap(mp.peerVa, alignedSize);
        (void)hipMemRelease(mp.handle);
      }
      mappedPeers.clear();
    };

    // Import + map a single peer's handle into our flat VA. Returns 0 on
    // success, -1 on failure (rolls back all prior mappings).
    auto mapPeer = [&](int pe, hipMemGenericAllocationHandle_t importedHandle) -> int {
      int peerLsaRank = CcoPeToLsaRank(comm, pe);
      void* peerVa = static_cast<char*>(comm->flatBase) +
                     static_cast<size_t>(peerLsaRank) * comm->perRankSize + slotOffset;
      const bool crossNodePeer =
          comm->fabricCrossNodeLsa && !comm->ctx->GetPeerCapabilities(pe).sameHost;
      // hipDeviceEnablePeerAccess is intra-node only; cross-node fabric P2P
      // does not use this API (peerDev indices are local and collide across nodes).
      if (!crossNodePeer && pe < static_cast<int>(comm->peerHipDevs.size())) {
        int peerDev = comm->peerHipDevs[pe];
        if (peerDev != comm->hipDev) {
          hipError_t peerErr = hipDeviceEnablePeerAccess(peerDev, 0);
          // Consume the sticky last-error: hipDeviceEnablePeerAccess leaves the
          // runtime's last-error set (e.g. AlreadyEnabled / NotSupported), which
          // a later torch op would pick up via hipGetLastError() and raise as
          // "operation not supported" (observed on gfx950). Mirrors the sibling
          // ccoDevCommCreate call site.
          (void)hipGetLastError();
          if (peerErr != hipSuccess && peerErr != hipErrorPeerAccessAlreadyEnabled) {
            MORI_SHMEM_WARN("ccoWindowRegister: hipDeviceEnablePeerAccess PE {} dev {} failed: {}",
                            pe, peerDev, static_cast<int>(peerErr));
          }
        }
      }
      {
        vmmProcessLock vmmLock;
        hipError_t mapErr = hipMemMap(peerVa, alignedSize, 0, importedHandle, 0);
        if (mapErr != hipSuccess) {
          MORI_SHMEM_ERROR("ccoWindowRegister: hipMemMap PE {} failed: {}", pe,
                           static_cast<int>(mapErr));
          (void)hipMemRelease(importedHandle);
          rollbackMappedPeers();
          return -1;
        }
      }
      hipError_t setErr = hipSuccess;
      for (int retry = 0; retry < 5; retry++) {
        {
          vmmProcessLock vmmLock;
          setErr = hipMemSetAccess(peerVa, alignedSize, &accessDesc, 1);
        }
        if (setErr == hipSuccess) break;
        usleep(1000 * (1 << retry));
      }
      if (setErr != hipSuccess) {
        if (crossNodePeer && CcoFabricLenient()) {
          // Opt-in leniency: some fabrics grant load/store access at import time
          // and return non-success from hipMemSetAccess. Trust the mapping.
          MORI_SHMEM_WARN(
              "ccoWindowRegister: hipMemSetAccess PE {} cross-node failed: {} "
              "(MORI_CCO_FABRIC_LENIENT=1 — continuing, import may already grant access)",
              pe, static_cast<int>(setErr));
        } else {
          // Fail loudly at register time rather than leaving a peer VA that
          // faults on first device access. For cross-node this most likely means
          // the fabric is not a scale-up (load/store) domain.
          MORI_SHMEM_ERROR("ccoWindowRegister: hipMemSetAccess PE {} failed after retries: {}{}",
                           pe, static_cast<int>(setErr),
                           crossNodePeer ? " (the fabric between the hosts is down; "
                                           "MORI_CCO_FABRIC_DISABLE=1 runs without it)"
                                         : "");
          {
            vmmProcessLock vmmLock;
            (void)hipMemUnmap(peerVa, alignedSize);
            (void)hipMemRelease(importedHandle);
          }
          rollbackMappedPeers();
          return -1;
        }
      }
      mappedPeers.push_back({importedHandle, peerVa});
      return 0;
    };

    if (useFabric) {
      // Fabric path: Allgather 64-byte fabric handles via the bootstrap
      // network — no Unix sockets, no SCM_RIGHTS.
      std::vector<hipMemFabricHandle_compat_t> allFabricHandles(worldSize);
      comm->bootNet->Allgather(&meta.fabricHandle, allFabricHandles.data(),
                               sizeof(hipMemFabricHandle_compat_t));

      for (int pe : p2pPeers) {
        hipMemGenericAllocationHandle_t importedHandle;
        hipError_t err;
        {
          // Import must share the VMM serialization: ROCr races on concurrent
          // import vs map/setaccess across SPMT threads -> hipMemSetAccess
          // InvalidValue. #455 serialized map/setaccess but not import.
          vmmProcessLock vmmLock;
          err = hipMemImportFromShareableHandle(&importedHandle, &allFabricHandles[pe],
                                                hipMemHandleTypeFabricCompat);
        }
        if (err != hipSuccess) {
          MORI_SHMEM_ERROR("ccoWindowRegister: fabric import from PE {} failed: {}", pe,
                           static_cast<int>(err));
          rollbackMappedPeers();
          return -1;
        }
        if (mapPeer(pe, importedHandle) != 0) return -1;
      }
    } else {
      // FD path (fallback): exchange dma-buf FDs via LocalBootstrapNetwork +
      // SCM_RIGHTS (one Unix socket pair per peer).
      int shareFd = meta.shareFd;

      std::vector<int> sortedGroup = p2pPeers;
      sortedGroup.push_back(rank);
      std::sort(sortedGroup.begin(), sortedGroup.end());

      int myPeerRank = 0;
      for (int i = 0; i < static_cast<int>(sortedGroup.size()); i++) {
        if (sortedGroup[i] == rank) {
          myPeerRank = i;
          break;
        }
      }
      int p2pWorldSize = static_cast<int>(sortedGroup.size());

      std::string socketPath = "/tmp/mori_cco_" + std::to_string(comm->groupId) + "_" +
                               std::to_string(slotOffset) + "_g" + std::to_string(sortedGroup[0]) +
                               "_";

      application::LocalBootstrapNetwork localBoot(myPeerRank, p2pWorldSize, socketPath);
      localBoot.Initialize();

      std::vector<int> myFds = {shareFd};
      std::vector<std::vector<int>> allFds;
      if (!localBoot.ExchangeFileDescriptors(myFds, allFds)) {
        MORI_SHMEM_ERROR("ccoWindowRegister: P2P FD exchange failed");
        localBoot.Finalize();
        return -1;
      }

      auto closePeerFds = [&]() {
        for (int i = 0; i < static_cast<int>(allFds.size()); i++) {
          if (i == myPeerRank) continue;
          for (int fd : allFds[i]) {
            if (fd >= 0) close(fd);
          }
        }
        allFds.clear();
      };

      std::vector<int> globalToPeer(worldSize, -1);
      for (int i = 0; i < p2pWorldSize; i++) {
        globalToPeer[sortedGroup[i]] = i;
      }

      auto bailFd = [&]() {
        rollbackMappedPeers();
        closePeerFds();
        localBoot.Finalize();
      };

      for (int pe : p2pPeers) {
        int pr = globalToPeer[pe];
        if (pr < 0 || pr >= static_cast<int>(allFds.size())) {
          MORI_SHMEM_ERROR("ccoWindowRegister: PE {} missing in FD exchange result", pe);
          bailFd();
          return -1;
        }
        int peerFd = allFds[pr][0];
        if (peerFd < 0) {
          MORI_SHMEM_ERROR("ccoWindowRegister: PE {} delivered invalid FD ({})", pe, peerFd);
          bailFd();
          return -1;
        }

        hipMemGenericAllocationHandle_t importedHandle;
        hipError_t err;
        {
          vmmProcessLock vmmLock;  // serialize import w/ map/setaccess (SPMT race)
          err = hipMemImportFromShareableHandleCompat(&importedHandle, peerFd,
                                                      hipMemHandleTypePosixFileDescriptor);
        }
        if (err != hipSuccess) {
          MORI_SHMEM_ERROR("ccoWindowRegister: import from PE {} failed: {}", pe,
                           static_cast<int>(err));
          bailFd();
          return -1;
        }
        if (mapPeer(pe, importedHandle) != 0) {
          closePeerFds();
          localBoot.Finalize();
          return -1;
        }
      }

      closePeerFds();
      localBoot.Finalize();
    }

    p2pImportedHandles.reserve(mappedPeers.size());
    for (auto& mp : mappedPeers) p2pImportedHandles.push_back(mp.handle);
  }

  // SDMA signal pool is per-DevComm (materialized by ccoDevCommCreate); kernels
  // look up signals via devComm->sdma.

  // lkey/rkeys stay 0 until CcoWindowRegisterMr fills them in.
  uint32_t* peerRkeys_gpu = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&peerRkeys_gpu, sizeof(uint32_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemset(peerRkeys_gpu, 0, sizeof(uint32_t) * worldSize));

  ccoWindowDevice hostShadow = {};
  hostShadow.winBase = static_cast<char*>(comm->flatBase) + slotOffset + dataOffset;
  hostShadow.stride4G = static_cast<uint32_t>(comm->perRankSize >> 32);
  hostShadow.lsaRank = comm->lsaRank;
  hostShadow.ibgdaWin.peerRkeys = peerRkeys_gpu;
  hostShadow.ctl = comm->ctl;

  ccoWindowDevice* devPtr = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&devPtr, sizeof(ccoWindowDevice)));
  HIP_RUNTIME_CHECK(hipMemcpy(devPtr, &hostShadow, sizeof(ccoWindowDevice), hipMemcpyHostToDevice));

  auto* wh = new ccoWindowHost();
  wh->localPtr = localPtr;
  wh->size = size;
  wh->devPtr = devPtr;
  wh->peerRkeys_gpu = peerRkeys_gpu;
  wh->peerImportedHandles = std::move(p2pImportedHandles);

  // Publish into the per-comm window table (drives findWindow lookups).
  ccoComm::WindowTableEntry tableEntry;
  tableEntry.base = reinterpret_cast<uintptr_t>(localPtr);
  tableEntry.size = static_cast<uintptr_t>(size);
  tableEntry.devPtr = devPtr;
  comm->windowTableEntries.push_back(tableEntry);
  comm->windows.push_back(wh);

  if (comm->windowMrsEnabled) {
    try {
      CcoWindowRegisterMr(comm, wh, useFabric, meta.shareFd, dataOffset);
    } catch (...) {  // its collective failed: a peer is lost
      (void)ccoWindowDeregister(comm, devPtr);
      throw;
    }
  }

  *outWin = devPtr;

  char* winBase = static_cast<char*>(comm->flatBase) + slotOffset + dataOffset;
  MORI_SHMEM_INFO("ccoWindowRegister: rank={} win={} winBase={} size={} slotOffset={} fabric={}",
                  rank, (void*)devPtr, (void*)winBase, size, slotOffset, useFabric);
  for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
    int pe = comm->myNodeStart + lsa;
    void* peerVa = winBase + static_cast<size_t>(lsa) * comm->perRankSize;
    MORI_SHMEM_INFO("  LSA[{}] (PE {}): flatVA={}", lsa, pe, peerVa);
  }
  return 0;
}

/* ========================================================================== */
/*                      ccoWindowRegister (convenience)                    */
/* ========================================================================== */

int ccoWindowRegister(ccoComm* comm, size_t size, ccoWindow_t* outWin, void** localPtr) {
  void* ptr = nullptr;
  int ret = ccoMemAlloc(comm, size, &ptr);
  if (ret != 0) return ret;

  ret = ccoWindowRegister(comm, ptr, size, outWin);
  if (ret != 0) {
    ccoMemFree(comm, ptr);
    return ret;
  }

  *localPtr = ptr;
  return 0;
}

// Overload C: import an external HIP VMM allocation + register it as a window in
// one call. Mirror of Overload A, but the physical memory is imported (aliased)
// from externalPtr via ccoMemImport rather than freshly allocated. Teardown is
// the same as Overload A: WindowDeregister → MemFree(localPtr).
int ccoWindowRegister(ccoComm* comm, void* externalPtr, size_t size, ccoWindow_t* outWin,
                      void** localPtr) {
  void* ptr = nullptr;
  int ret = ccoMemImport(comm, externalPtr, size, &ptr);
  if (ret != 0) return ret;

  ret = ccoWindowRegister(comm, ptr, size, outWin);
  if (ret != 0) {
    ccoMemFree(comm, ptr);
    return ret;
  }

  *localPtr = ptr;
  return 0;
}

/* ========================================================================== */
/*                          ccoGetPeerPtr (host)                           */
/* ========================================================================== */

// Host mirror of the device ccoGetLsaPeerPtr. A symmetric slot lives at the same
// slotOffset within every LSA rank's perRankSize slice of the flat VA, so:
//   localPtr = flatBase + lsaRank      * perRankSize + slotOffset
//   peerVa   = flatBase + peerLsaRank  * perRankSize + slotOffset
//            = localPtr + (peerLsaRank - lsaRank) * perRankSize
// No allocTable lookup or slotOffset needed. Returns nullptr if pe is outside
// this rank's LSA (intra-node) team.
void* ccoGetPeerPtr(ccoComm* comm, void* localPtr, int pe) {
  if (comm == nullptr || localPtr == nullptr) return nullptr;
  int peerLsaRank = CcoPeToLsaRank(comm, pe);
  if (peerLsaRank < 0 || peerLsaRank >= comm->lsaSize) return nullptr;
  ptrdiff_t slices = static_cast<ptrdiff_t>(peerLsaRank) - static_cast<ptrdiff_t>(comm->lsaRank);
  return static_cast<char*>(localPtr) + slices * static_cast<ptrdiff_t>(comm->perRankSize);
}

/* ========================================================================== */
/*                          ccoWindowDeregister                            */
/* ========================================================================== */

int ccoWindowDeregister(ccoComm* comm, ccoWindow_t win) {
  ccoWindowHost* wh = nullptr;
  size_t idx = 0;
  for (size_t i = 0; i < comm->windows.size(); i++) {
    if (comm->windows[i]->devPtr == win) {
      wh = comm->windows[i];
      idx = i;
      break;
    }
  }
  if (!wh) {
    MORI_SHMEM_WARN("ccoWindowDeregister: win {} not found", (void*)win);
    return -1;
  }

  MORI_SHMEM_TRACE("ccoWindowDeregister: rank={} ptr={}", comm->rank, wh->localPtr);

  // Unmap the P2P peer slots that WindowRegister mapped (ENOMAP is fine).
  auto allocIt = comm->allocTable.find(wh->localPtr);
  if (allocIt != comm->allocTable.end()) {
    size_t slotOff = allocIt->second.slotOffset;
    size_t allocSize = allocIt->second.size;
    vmmProcessLock vmmLock;
    for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
      if (lsa == comm->lsaRank) continue;
      int pe = comm->myNodeStart + lsa;  // global pe (matches register's p2pPeers)
      if (!CcoCanLsaMapPeer(comm, pe)) continue;
      void* peerVa = static_cast<char*>(comm->flatBase) +
                     static_cast<size_t>(lsa) * comm->perRankSize + slotOff;
      (void)hipMemUnmap(peerVa, allocSize);
    }
  }

  // Drop refcount on each peer's imported handle. hipMemUnmap above
  // detaches VA mappings but doesn't release the handle itself.
  {
    vmmProcessLock vmmLock;
    for (auto handle : wh->peerImportedHandles) {
      (void)hipMemRelease(handle);
    }
  }
  wh->peerImportedHandles.clear();

  auto& entries = comm->windowTableEntries;
  entries.erase(
      std::remove_if(entries.begin(), entries.end(),
                     [win](const ccoComm::WindowTableEntry& e) { return e.devPtr == win; }),
      entries.end());

  application::RdmaDeviceContext* rdmaDevCtx = comm->ctx->GetRdmaDeviceContext();
  if (rdmaDevCtx) rdmaDevCtx->DeregisterRdmaMemoryRegion(wh->localPtr);

  if (wh->peerRkeys_gpu) HIP_RUNTIME_CHECK(hipFree(wh->peerRkeys_gpu));
  if (wh->devPtr) HIP_RUNTIME_CHECK(hipFree(wh->devPtr));

  comm->windows.erase(comm->windows.begin() + idx);
  delete wh;
  return 0;
}

/* ========================================================================== */
/*                            ccoDevCommCreate                             */
/* ========================================================================== */

// Resolves a GDA / proxy connection type to the type it gives and its peer mask
// (empty for NONE). No RDMA, CROSSNODE on a single node, an unknown type or no
// matching peer resolve to NONE.
//
// Layout assumption (HARD CONTRACT enforced at CommCreate): ranks are node-major
// contiguous and lsaSize is uniform across nodes, so each peer's lsaRank is
// `peer % comm->lsaSize`.
static ccoGdaConnectionType CcoResolveConnection(ccoComm* comm, int type,
                                                 std::vector<bool>* peerMask) {
  peerMask->clear();
  if (type == CCO_GDA_CONNECTION_NONE || !comm->ctx->RdmaTransportEnabled()) {
    return CCO_GDA_CONNECTION_NONE;
  }
  if (type == CCO_GDA_CONNECTION_CROSSNODE && comm->lsaSize == comm->worldSize) {
    MORI_SHMEM_TRACE("ccoDevCommCreate: single-node, CROSSNODE -> NONE");
    return CCO_GDA_CONNECTION_NONE;
  }
  std::vector<bool> mask(comm->worldSize, false);
  for (int peer = 0; peer < comm->worldSize; peer++) {
    if (peer == comm->rank) continue;
    const auto& cap = comm->ctx->GetPeerCapabilities(peer);
    switch (type) {
      case CCO_GDA_CONNECTION_FULL:
        mask[peer] = cap.canRDMA;
        break;
      case CCO_GDA_CONNECTION_CROSSNODE:
        mask[peer] = cap.canRDMA && !cap.sameHost;
        break;
      case CCO_GDA_CONNECTION_RAIL:
        mask[peer] = cap.canRDMA && !cap.sameHost && (peer % comm->lsaSize == comm->lsaRank);
        break;
      default:
        break;
    }
  }
  if (std::none_of(mask.begin(), mask.end(), [](bool b) { return b; })) {
    MORI_SHMEM_TRACE("ccoDevCommCreate: empty peer mask, connType {} -> NONE", type);
    return CCO_GDA_CONNECTION_NONE;
  }
  *peerMask = std::move(mask);
  return static_cast<ccoGdaConnectionType>(type);
}

static const char* CcoConnectionName(int type) {
  switch (type) {
    case CCO_GDA_CONNECTION_NONE:
      return "NONE";
    case CCO_GDA_CONNECTION_FULL:
      return "FULL";
    case CCO_GDA_CONNECTION_CROSSNODE:
      return "CROSSNODE";
    case CCO_GDA_CONNECTION_RAIL:
      return "RAIL";
    default:
      return "?";
  }
}

// ccoProxy defaults for the 0 fields of ccoDevCommRequirements.
constexpr int kDefaultProxyThreads = 4;
constexpr int kDefaultProxyQpsPerPeer = 4;
constexpr int kDefaultProxyQueueCapacity = 4096;  // lines (256 KiB ring per queue)

// The ccoProxy fields of ccoDevCommRequirements, defaults and caps applied.
struct CcoProxyRequest {
  bool negative = false;  // a negative count or capacity, or proxyConnectionType < -1
  int spsc = 0;
  int mpsc = 0;
  int64_t queues = 0;  // spsc + mpsc; above INT_MAX fails the agreement
  int threads = 0;     // 1 .. queues
  int qpsPerPeer = 0;  // at most the largest queue count of one thread
  int queueCapacity = 0;
  int connType = CCO_GDA_CONNECTION_NONE;  // requested; FOLLOW_GDA gives gdaConnectionType
};

static CcoProxyRequest CcoParseProxyRequest(const ccoDevCommRequirements* reqs) {
  CcoProxyRequest req;
  if (reqs->size < sizeof(ccoDevCommRequirements)) return req;  // older callers: no proxy fields
  req.negative = reqs->proxySpscQueueCount < 0 || reqs->proxyMpscQueueCount < 0 ||
                 reqs->proxyThreadCount < 0 || reqs->proxyQpsPerPeer < 0 ||
                 reqs->proxyQueueCapacity < 0 ||
                 reqs->proxyConnectionType < CCO_PROXY_CONNECTION_FOLLOW_GDA;
  if (req.negative) return req;
  req.spsc = reqs->proxySpscQueueCount;
  req.mpsc = reqs->proxyMpscQueueCount;
  req.queues = int64_t{req.spsc} + req.mpsc;
  if (req.queues == 0) return req;
  // A thread without a queue would only spin, a QP without one would idle.
  const int64_t threads =
      reqs->proxyThreadCount > 0 ? reqs->proxyThreadCount : kDefaultProxyThreads;
  req.threads = static_cast<int>(std::min(threads, req.queues));
  const int64_t maxQueuesPerThread = (req.queues + req.threads - 1) / req.threads;
  const int64_t qps = reqs->proxyQpsPerPeer > 0 ? reqs->proxyQpsPerPeer : kDefaultProxyQpsPerPeer;
  req.qpsPerPeer = static_cast<int>(std::min(qps, maxQueuesPerThread));
  req.queueCapacity =
      reqs->proxyQueueCapacity > 0 ? reqs->proxyQueueCapacity : kDefaultProxyQueueCapacity;
  req.connType = reqs->proxyConnectionType == CCO_PROXY_CONNECTION_FOLLOW_GDA
                     ? static_cast<int>(reqs->gdaConnectionType)
                     : reqs->proxyConnectionType;
  return req;
}

// Agrees on the ccoProxy request; returns the error every rank reports, or "" to
// go on. Collective whatever this rank requested, and ahead of the other
// collectives in ccoDevCommCreate, so ranks that disagree all fail here instead
// of some waiting in the MR back-fill or the engine's QP exchange.
// resolvedConn: the resolved proxy connection type, -1 for an invalid request.
static std::string CcoProxyAgree(ccoComm* comm, const CcoProxyRequest& req, int resolvedConn,
                                 int signalCount) {
  struct ProxyReq {
    int32_t negative, spsc, mpsc, threads, qpsPerPeer, connType, signalCount, builtIn, targetOk,
        disabled;
  };
  // Pushes only run on wave64 gfx942/gfx950; a multi-arch build reaches here on others too.
  bool targetOk = true;
  if (req.queues > 0) {
    hipDeviceProp_t prop;
    const hipError_t err = hipGetDeviceProperties(&prop, comm->hipDev);
    if (err != hipSuccess) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: hipGetDeviceProperties failed: {}",
                       hipGetErrorString(err));
      targetOk = false;
    } else {
      const std::string arch(prop.gcnArchName, std::strcspn(prop.gcnArchName, ":"));
      targetOk = arch == "gfx942" || arch == "gfx950";
      if (!targetOk) MORI_SHMEM_ERROR("ccoDevCommCreate: ccoProxy does not support {}", arch);
    }
  }
  ProxyReq mine{};
  mine.negative = req.negative;
  mine.spsc = req.spsc;
  mine.mpsc = req.mpsc;
  mine.threads = req.threads;
  mine.qpsPerPeer = req.qpsPerPeer;
  mine.connType = resolvedConn;
  mine.signalCount = signalCount;
  mine.builtIn = ccoProxyEngineBuiltIn();
  mine.targetOk = targetOk;
  mine.disabled = env::IsEnvVarEnabled("MORI_CCO_DISABLE_PROXY");
  std::vector<ProxyReq> all(comm->worldSize);
  comm->bootNet->Allgather(&mine, all.data(), sizeof(ProxyReq));

  const ProxyReq& r0 = all[0];
  for (int r = 0; r < comm->worldSize; r++) {
    if (all[r].negative) {
      return "negative ccoProxy count or capacity, or proxyConnectionType < -1, on rank " +
             std::to_string(r);
    }
  }
  auto describe = [](const ProxyReq& q) {
    return std::to_string(q.spsc) + " SPSC + " + std::to_string(q.mpsc) + " MPSC queues, " +
           std::to_string(q.threads) + " threads and " + std::to_string(q.qpsPerPeer) +
           " QPs per peer";
  };
  for (int r = 1; r < comm->worldSize; r++) {
    const ProxyReq& q = all[r];
    if (q.spsc != r0.spsc || q.mpsc != r0.mpsc || q.threads != r0.threads ||
        q.qpsPerPeer != r0.qpsPerPeer) {
      return "ranks disagree on the ccoProxy requirements (defaults and caps applied): rank 0 "
             "asks for " +
             describe(r0) + ", rank " + std::to_string(r) + " for " + describe(q);
    }
  }
  const int64_t queues = int64_t{r0.spsc} + r0.mpsc;
  if (queues == 0) return "";
  if (queues > std::numeric_limits<int>::max()) {
    return "proxySpscQueueCount + proxyMpscQueueCount exceeds INT_MAX";
  }
  for (int r = 0; r < comm->worldSize; r++) {
    const ProxyReq& q = all[r];
    const std::string rank = std::to_string(r);
    if (!q.builtIn) {
      return "ccoProxy queues requested but mori on rank " + rank +
             " was built without the ccoProxy host engine (BUILD_CCO_PROXY=OFF, or no "
             "gfx942/gfx950 in GPU_TARGETS)";
    }
    if (q.signalCount < 0) {
      return "gdaSignalCount " + std::to_string(q.signalCount) +
             " is negative with ccoProxy queues (rank " + rank + ")";
    }
    if (q.signalCount != r0.signalCount) {
      return "ranks disagree on gdaSignalCount with ccoProxy queues: rank 0 has " +
             std::to_string(r0.signalCount) + ", rank " + rank + " " +
             std::to_string(q.signalCount);
    }
    if (q.connType < 0) {
      return "invalid proxyConnectionType on rank " + rank + " (-1 or a ccoGdaConnectionType)";
    }
    if (q.connType != r0.connType) {
      return "ranks disagree on the ccoProxy connection type: rank 0 resolves it to " +
             std::string(CcoConnectionName(r0.connType)) + ", rank " + rank + " to " +
             CcoConnectionName(q.connType);
    }
    if (!q.targetOk) {
      return "ccoProxy queues need a gfx942/gfx950 GPU on every rank; rank " + rank +
             " has another (or its device query failed)";
    }
    if (q.disabled) {
      return "ccoProxy queues requested but MORI_CCO_DISABLE_PROXY is set on rank " + rank;
    }
    if (q.connType == CCO_GDA_CONNECTION_NONE) {
      return "ccoProxy queues need RDMA and a proxyConnectionType (or, at -1, gdaConnectionType) "
             "that resolves to non-NONE on every rank; rank " +
             rank + " resolves it to NONE";
    }
  }
  return "";
}

int ccoDevCommCreate(ccoComm* comm, const ccoDevCommRequirements* reqs, ccoDevComm* outDevComm) {
  MORI_SHMEM_TRACE("ccoDevCommCreate: rank={}", comm->rank);

  // Forward-compat: validate {magic, version}.
  if (reqs == nullptr) {
    MORI_SHMEM_ERROR(
        "ccoDevCommCreate: reqs is NULL — must initialize via "
        "CCO_DEV_COMM_REQUIREMENTS_INITIALIZER");
    return -1;
  }
  if (reqs->magic != CCO_API_MAGIC) {
    MORI_SHMEM_ERROR(
        "ccoDevCommCreate: reqs->magic mismatch (got {:#x}, expect {:#x}) — "
        "must initialize via CCO_DEV_COMM_REQUIREMENTS_INITIALIZER",
        reqs->magic, CCO_API_MAGIC);
    return -1;
  }
  if (reqs->version > CCO_API_VERSION) {
    MORI_SHMEM_WARN("ccoDevCommCreate: reqs->version={} > runtime CCO_API_VERSION={}",
                    reqs->version, CCO_API_VERSION);
  }
  application::ResetHipErrorOnExit hipErrorReset;

  // Comm SDMA queues first: the resource window below holds their signal pool.
  ccoSdmaSetupCommQueues(comm, reqs->sdmaQueueCount);

  // FULL reaches LSA peers by NIC loopback; keyed on the requested type so all ranks open theirs.
  if (reqs->gdaConnectionType == CCO_GDA_CONNECTION_FULL) comm->ctx->EnsureRdmaTransport();
  // GDA QPs go to gdaPeerMask, proxy QPs to proxyPeerMask (ccoProxy queues only).
  std::vector<bool> gdaPeerMask;
  ccoGdaConnectionType connType = CcoResolveConnection(comm, reqs->gdaConnectionType, &gdaPeerMask);

  ccoDevComm hostShadow = {};
  hostShadow.rank = comm->rank;
  hostShadow.worldSize = comm->worldSize;
  hostShadow.lsaSize = comm->lsaSize;
  hostShadow.lsaRank = comm->lsaRank;
  hostShadow.myNodeStart = comm->myNodeStart;
  hostShadow.gdaConnType = connType;
  hostShadow.flatBase = comm->flatBase;
  hostShadow.perRankSize = comm->perRankSize;

  // Fresh QP set per DevComm.
  ccoIbgdaContext& ibgda = hostShadow.ibgda;
  int numQpPerPe = reqs->gdaContextCount > 0 ? reqs->gdaContextCount : comm->defaultNumQpPerPe;
  ibgda.numQpPerPe = numQpPerPe;

  size_t numEps = static_cast<size_t>(comm->worldSize) * numQpPerPe;
  core::RdmaEndpointDevice* epsGpu = nullptr;

  // ccoProxy: resolve its connection like GDA's, then agree across ranks.
  const CcoProxyRequest proxyReq = CcoParseProxyRequest(reqs);
  const bool proxyConnValid =
      proxyReq.connType >= CCO_GDA_CONNECTION_NONE && proxyReq.connType <= CCO_GDA_CONNECTION_RAIL;
  // As for GDA: a FULL proxy connection reaches LSA peers by NIC loopback.
  if (proxyReq.connType == CCO_GDA_CONNECTION_FULL) comm->ctx->EnsureRdmaTransport();
  std::vector<bool> proxyPeerMask;
  const ccoGdaConnectionType proxyConnType = CcoResolveConnection(
      comm, proxyConnValid ? proxyReq.connType : CCO_GDA_CONNECTION_NONE, &proxyPeerMask);
  {
    // The engine checks slot signals against the sender's gdaSignalCount.
    const std::string error =
        CcoProxyAgree(comm, proxyReq, proxyConnValid ? static_cast<int>(proxyConnType) : -1,
                      proxyReq.queues > 0 ? reqs->gdaSignalCount : 0);
    if (!error.empty()) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: {}", error);
      return -1;
    }
  }

  // First FULL DevComm on a single-node comm: back-fill MRs for windows registered without one.
  // Keyed on the requested GDA type, not the per-rank resolved one, so every rank runs the same
  // collectives (only FULL can resolve to non-NONE when lsaSize == worldSize); the proxy type
  // is already agreed on above.
  if ((reqs->gdaConnectionType == CCO_GDA_CONNECTION_FULL ||
       proxyConnType == CCO_GDA_CONNECTION_FULL) &&
      !comm->windowMrsEnabled) {
    comm->windowMrsEnabled = true;
    for (ccoWindowHost* wh : comm->windows) {
      bool isFabric = false;
      int shareFd = -1;
      size_t dataOffset = 0;
      {
        std::lock_guard<std::mutex> lock(comm->allocMutex);
        const auto& meta = comm->allocTable.at(wh->localPtr);
        isFabric = meta.isFabric;
        shareFd = meta.shareFd;
        dataOffset = meta.dataOffset;
      }
      CcoWindowRegisterMr(comm, wh, isFabric, shareFd, dataOffset);
    }
  }

  std::vector<application::RdmaEndpoint> newEps;
  if (connType != CCO_GDA_CONNECTION_NONE && comm->ctx->RdmaTransportEnabled()) {
    // Collective: every rank must call CreateAdditionalEndpoints together.
    newEps = comm->ctx->CreateAdditionalEndpoints(numQpPerPe, gdaPeerMask);
    comm->ctx->ConnectAdditionalEndpoints(newEps, numQpPerPe, gdaPeerMask);

    // Note: post-Connect RTS verification via ibv_query_qp doesn't work for
    // direct-verbs providers (bnxt, mlx5), which keep QPs in their own
    // containers and leave ibvHandle.qp null. Provider-side QueryQpState is
    // a TODO; for now, rely on modify_qp's internal check + the transport
    // map dump (MORI_CCO_LOG_TRANSPORT) for visibility.

    std::vector<core::RdmaEndpointDevice> epsHost(numEps);
    for (size_t i = 0; i < numEps; i++) {
      epsHost[i].vendorId = newEps[i].vendorId;
      epsHost[i].qpn = newEps[i].handle.qpn;
      epsHost[i].wqHandle = newEps[i].wqHandle;
      epsHost[i].cqHandle = newEps[i].cqHandle;
      epsHost[i].atomicIbuf = newEps[i].atomicIbuf;
      epsHost[i].waitCtl = comm->ctl;
      epsHost[i].peer = static_cast<int32_t>(i / numQpPerPe);
      // Cache the GDA provider from the first connected endpoint (empty peer
      // slots keep vendorId==Unknown) as an informational parameter on the comm.
      if (comm->providerType == CCO_PROVIDER_UNKNOWN) {
        core::ProviderType p = epsHost[i].GetProviderType();
        if (p != core::ProviderType::Unknown) comm->providerType = static_cast<ccoProviderType>(p);
      }
    }

    // Each SQ's ready marks (doorbell coalescing, cco_scale_out.hpp) live in the
    // same allocation, after the endpoints, so freeing ibgda.endpoints frees them.
    const size_t epsBytes = numEps * sizeof(core::RdmaEndpointDevice);
    size_t numMarks = 0;
    for (const auto& ep : epsHost) {
      const uint32_t n = ep.wqHandle.sqWqeNum;
      if (n & (n - 1)) MORI_SHMEM_ERROR("GDA SQ depth {} is not a power of two", n);
      numMarks += n;
    }
    char* block = nullptr;
    HIP_RUNTIME_CHECK(hipMalloc(&block, epsBytes + numMarks * sizeof(core::WqeReadyMark)));
    auto* marks = reinterpret_cast<core::WqeReadyMark*>(block + epsBytes);
    HIP_RUNTIME_CHECK(hipMemset(marks, 0, numMarks * sizeof(core::WqeReadyMark)));
    for (auto& ep : epsHost) {
      ep.wqHandle.readyMarks = ep.wqHandle.sqWqeNum ? marks : nullptr;
      marks += ep.wqHandle.sqWqeNum;
    }
    epsGpu = reinterpret_cast<core::RdmaEndpointDevice*>(block);
    HIP_RUNTIME_CHECK(hipMemcpy(epsGpu, epsHost.data(), epsBytes, hipMemcpyHostToDevice));
  }
  ibgda.endpoints = epsGpu;
  // Undoes the endpoints above when a later step fails.
  auto releaseEndpoints = [&] {
    comm->ctx->DestroyAdditionalEndpoints(newEps, numQpPerPe);
    if (epsGpu) HIP_RUNTIME_CHECK(hipFree(epsGpu));
  };

  // Resource window backing this DevComm's session state (IBGDA
  // signal/shadows/counter pool, LSA barrier inbox+state). signalBufOffset is
  // pinned to 0 so a peer's RDMA atomic-add uses raddr = signal_slot_id * 8.
  // Allocated before the windowTable build below so findWindow() sees it.
  // GDA-Rail barriers are only usable with cross-node peers AND RDMA QPs.
  int nNodes = comm->worldSize / comm->lsaSize;
  bool gdaRailUsable = (connType != CCO_GDA_CONNECTION_NONE) && (nNodes > 1);

  // User signal slots exist when GDA or ccoProxy connects (ccoProxy signals use
  // them); GDA counter slots only when GDA connects.
  const bool anyRdma =
      connType != CCO_GDA_CONNECTION_NONE || proxyConnType != CCO_GDA_CONNECTION_NONE;
  int signalCountUser = anyRdma ? reqs->gdaSignalCount : 0;
  int counterCount = (connType != CCO_GDA_CONNECTION_NONE) ? reqs->gdaCounterCount : 0;
  int lsaBarrierCount = reqs->lsaBarrierCount;
  int railGdaBarrierCount = gdaRailUsable ? reqs->railGdaBarrierCount : 0;
  int hybridBarrierCount = reqs->barrierCount;
  // hybrid Rail half is only active when we have cross-rail peers + RDMA.
  int hybridRailBarrierCount = gdaRailUsable ? hybridBarrierCount : 0;

  // Signal slot assignment:
  //   [0 .. signalCountUser)                 — user-visible signal slots
  //   [signalCountUser .. +A)                — railGdaBarrier (A = N*nNodes)
  //   [.. +B)                                — hybridRailGdaBarrier (B = N*nNodes)
  uint32_t railGdaBarrierSignal0 = static_cast<uint32_t>(signalCountUser);
  int railGdaBarrierSignals = railGdaBarrierCount * nNodes;
  uint32_t hybridRailBarrierSignal0 =
      railGdaBarrierSignal0 + static_cast<uint32_t>(railGdaBarrierSignals);
  int hybridRailBarrierSignals = hybridRailBarrierCount * nNodes;
  int signalCount = signalCountUser + railGdaBarrierSignals + hybridRailBarrierSignals;
  ibgda.signalCount = signalCount;
  ibgda.counterCount = counterCount;

  auto alignTo = [](size_t v, size_t a) { return (v + a - 1) & ~(a - 1); };
  auto lsaBarBytes = [&](int n) -> size_t {
    // Multimem epoch/inbox omitted; add when hardware support lands.
    return static_cast<size_t>(n + n * comm->lsaSize) * sizeof(uint32_t);
  };

  struct ResourceWindowLayout {
    size_t signalBufOffset = 0;
    size_t signalShadowsOffset = 0;
    size_t counterBufOffset = 0;
    size_t lsaBarrierOffset = 0;
    size_t lsaBarrierBytes = 0;
    size_t hybridLsaBarrierOffset = 0;
    size_t hybridLsaBarrierBytes = 0;
    size_t sdmaSignalOffset = 0;
    size_t totalSize = 0;
  } layout;
  if (lsaBarrierCount > 0) layout.lsaBarrierBytes = lsaBarBytes(lsaBarrierCount);
  if (hybridBarrierCount > 0) layout.hybridLsaBarrierBytes = lsaBarBytes(hybridBarrierCount);

  bool needWindow = signalCount > 0 || counterCount > 0 || lsaBarrierCount > 0 ||
                    hybridBarrierCount > 0 || comm->sdmaNumQueue > 0;
  if (needWindow) {
    size_t off = 0;
    layout.signalBufOffset = off;  // pinned at 0
    off += static_cast<size_t>(signalCount) * sizeof(uint64_t);
    off = alignTo(off, 8);
    layout.signalShadowsOffset = off;
    off += static_cast<size_t>(signalCount) * sizeof(uint64_t);
    off = alignTo(off, 8);
    layout.counterBufOffset = off;
    off += static_cast<size_t>(counterCount) * sizeof(uint64_t);
    // LSA barrier slabs: 128B align so peers' P2P stores hit a cache-line-
    // isolated region.
    if (lsaBarrierCount > 0) {
      off = alignTo(off, 128);
      layout.lsaBarrierOffset = off;
      off += layout.lsaBarrierBytes;
    }
    if (hybridBarrierCount > 0) {
      off = alignTo(off, 128);
      layout.hybridLsaBarrierOffset = off;
      off += layout.hybridLsaBarrierBytes;
    }
    // SDMA signal pool, written by peers' SDMA atomics. Last, so no other offset moves.
    if (comm->sdmaNumQueue > 0) {
      off = alignTo(off, 128);
      layout.sdmaSignalOffset = off;
      off += static_cast<size_t>(comm->lsaSize) * comm->sdmaNumQueue * sizeof(uint64_t);
    }
    layout.totalSize = off;
  }

  void* resourceWindowPtr = nullptr;
  ccoWindow_t resourceWindow = nullptr;
  if (layout.totalSize > 0) {
    if (ccoMemAlloc(comm, layout.totalSize, &resourceWindowPtr) != 0) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: resource window MemAlloc failed");
      releaseEndpoints();
      return -1;
    }
    // resourceWindowPtr is fabric-exportable (ccoMemAlloc) — avoid hipMemset,
    // which returns OOM on UALink fabric pools (ROCm 7.15).
    HIP_RUNTIME_CHECK(CcoZeroWindowMem(resourceWindowPtr, layout.totalSize));
    if (ccoWindowRegister(comm, resourceWindowPtr, layout.totalSize, &resourceWindow) != 0) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: resource window Register failed");
      (void)ccoMemFree(comm, resourceWindowPtr);
      releaseEndpoints();
      return -1;
    }
    auto* base = static_cast<uint8_t*>(resourceWindowPtr);
    if (signalCount > 0) {
      ibgda.signalBuf = reinterpret_cast<uint64_t*>(base + layout.signalBufOffset);
      ibgda.signalShadows = reinterpret_cast<uint64_t*>(base + layout.signalShadowsOffset);
    }
    if (counterCount > 0) {
      ibgda.counterBuf = reinterpret_cast<uint64_t*>(base + layout.counterBufOffset);
    }
    if (lsaBarrierCount > 0) {
      hostShadow.lsaBarrier.bufOffset = static_cast<uint32_t>(layout.lsaBarrierOffset);
      hostShadow.lsaBarrier.nBarriers = lsaBarrierCount;
    }
    if (hybridBarrierCount > 0) {
      hostShadow.hybridLsaBarrier.bufOffset = static_cast<uint32_t>(layout.hybridLsaBarrierOffset);
      hostShadow.hybridLsaBarrier.nBarriers = hybridBarrierCount;
    }

    // Snapshot the GPU resource-window struct into the DevComm so kernels
    // can read winBase/stride4G/ibgdaWin.{lkey,peerRkeys} straight out of
    // kernel cmem (no extra GPU memory load through the pointer).
    HIP_RUNTIME_CHECK(hipMemcpy(&hostShadow.resourceWindow_inlined, resourceWindow,
                                sizeof(ccoWindowDevice), hipMemcpyDeviceToHost));
  }
  hostShadow.resourceWindow_inlined.ctl = comm->ctl;

  // ccoProxy engine: agreed on above, so every rank with queues gets here.
  if (proxyReq.queues > 0) {
    ccoProxyEngineConfig proxyConfig;
    proxyConfig.numSpscQueues = proxyReq.spsc;
    proxyConfig.numMpscQueues = proxyReq.mpsc;
    proxyConfig.numThreads = proxyReq.threads;
    proxyConfig.qpsPerPeer = proxyReq.qpsPerPeer;
    proxyConfig.queueCapacity = static_cast<size_t>(proxyReq.queueCapacity);
    proxyConfig.signalCount = signalCountUser;
    proxyConfig.peerMask = proxyPeerMask;
    ccoProxyEngine* engine =
        ccoProxyEngineCreate(comm->ctx, comm->bootNet, proxyConfig, &hostShadow.proxy);
    if (engine == nullptr) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: ccoProxy engine creation failed");
      if (resourceWindow) {
        (void)ccoWindowDeregister(comm, resourceWindow);
        (void)ccoMemFree(comm, resourceWindowPtr);
      }
      releaseEndpoints();
      return -1;
    }
    hostShadow.proxy.connType = proxyConnType;
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    hostShadow.proxy.engineId = comm->nextProxyEngineId++;
    comm->proxyEngines.emplace_back(hostShadow.proxy.engineId, engine);
  }
  if (epsGpu) {
    std::lock_guard<std::mutex> lock(gDevCommEpsMutex);
    gDevCommEps[epsGpu] = std::move(newEps);
  }

  // GDA barrier handles point into ibgda.signalBuf; no resource-window bytes
  // consumed. Disabled handles stay {0,0}.
  if (railGdaBarrierCount > 0) {
    hostShadow.railGdaBarrier.signal0 = railGdaBarrierSignal0;
    hostShadow.railGdaBarrier.nBarriers = railGdaBarrierCount;
  }
  if (hybridRailBarrierCount > 0) {
    hostShadow.hybridRailGdaBarrier.signal0 = hybridRailBarrierSignal0;
    hostShadow.hybridRailGdaBarrier.nBarriers = hybridRailBarrierCount;
  }

  MORI_SHMEM_TRACE(
      "ccoDevCommCreate: resourceWindow={} ptr={} totalSize={} signals={} "
      "counters={} lsaBar={} lsaBarOff={:#x} hybLsaBar={} hybLsaBarOff={:#x} "
      "railGdaBar={} railGdaSig0={} hybRailGdaBar={} hybRailGdaSig0={}",
      (void*)resourceWindow, resourceWindowPtr, layout.totalSize, signalCount, counterCount,
      lsaBarrierCount, layout.lsaBarrierOffset, hybridBarrierCount, layout.hybridLsaBarrierOffset,
      railGdaBarrierCount, railGdaBarrierSignal0, hybridRailBarrierCount, hybridRailBarrierSignal0);

  // Build window-table linked list on GPU.
  const auto& tableEntries = comm->windowTableEntries;
  size_t numWindows = tableEntries.size();
  size_t numNodes = (numWindows + CCO_WINDOW_TABLE_SIZE - 1) / CCO_WINDOW_TABLE_SIZE;
  if (numNodes == 0) numNodes = 1;

  std::vector<ccoWindowTableNode*> gpuNodes(numNodes, nullptr);
  for (size_t n = 0; n < numNodes; n++) {
    HIP_RUNTIME_CHECK(hipMalloc(&gpuNodes[n], sizeof(ccoWindowTableNode)));
    HIP_RUNTIME_CHECK(hipMemset(gpuNodes[n], 0, sizeof(ccoWindowTableNode)));
  }

  for (size_t n = 0; n < numNodes; n++) {
    ccoWindowTableNode nodeHost = {};
    size_t base = n * CCO_WINDOW_TABLE_SIZE;
    for (int i = 0; i < CCO_WINDOW_TABLE_SIZE; i++) {
      size_t idx = base + i;
      if (idx < numWindows) {
        nodeHost.entries[i].base = tableEntries[idx].base;
        nodeHost.entries[i].size = tableEntries[idx].size;
        nodeHost.entries[i].window = tableEntries[idx].devPtr;
      }
    }
    nodeHost.next = (n + 1 < numNodes) ? gpuNodes[n + 1] : nullptr;
    HIP_RUNTIME_CHECK(
        hipMemcpy(gpuNodes[n], &nodeHost, sizeof(ccoWindowTableNode), hipMemcpyHostToDevice));
  }
  hostShadow.windowTable = gpuNodes[0];

  MORI_SHMEM_TRACE("ccoDevCommCreate: windowTable with {} windows in {} nodes", numWindows,
                   numNodes);

  // SDMA signal pool [lsaSize * sdmaNumQueue] u64, indexed by sender: signalBuf[srcLsa * n + q].
  // It sits in the resource window like every word a peer writes, so each LSA peer, on this host
  // or across the fabric, reaches it at the symmetric flat-VA address.
  ccoSdmaContext& sdma = hostShadow.sdma;
  sdma.sdmaNumQueue = static_cast<uint32_t>(comm->sdmaNumQueue);
  if (comm->sdmaNumQueue > 0) {
    sdma.signalBuf = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(resourceWindowPtr) +
                                                 layout.sdmaSignalOffset);
    std::vector<uint64_t*> peerPtrs(comm->lsaSize);
    for (int lsa = 0; lsa < comm->lsaSize; lsa++)
      peerPtrs[lsa] =
          static_cast<uint64_t*>(ccoGetPeerPtr(comm, sdma.signalBuf, comm->myNodeStart + lsa));
    HIP_RUNTIME_CHECK(hipMalloc(&sdma.peerSignalPtrs, sizeof(uint64_t*) * comm->lsaSize));
    HIP_RUNTIME_CHECK(hipMemcpy(sdma.peerSignalPtrs, peerPtrs.data(),
                                sizeof(uint64_t*) * comm->lsaSize, hipMemcpyHostToDevice));

    sdma.deviceHandles = comm->sdmaDevHandles;
    sdma.sdmaPairedEngines = comm->sdmaPairedEngines ? 1 : 0;
    MORI_SHMEM_TRACE("ccoDevCommCreate: SDMA pool signalBuf={} peerSignalPtrs={} numQueue={}",
                     (void*)sdma.signalBuf, (void*)sdma.peerSignalPtrs, sdma.sdmaNumQueue);
  }

  // Fill the caller-provided host struct in place — no device allocation. It
  // holds device pointers (windowTable, endpoints, resource pools) but lives on
  // the host; kernels take it by value.
  *outDevComm = hostShadow;
  MORI_SHMEM_INFO("ccoDevCommCreate: rank={} windows={} signals={} counters={} resourceWindow={}",
                  comm->rank, numWindows, signalCount, counterCount, (void*)resourceWindow);

  // Optional transport map dump, gated on MORI_CCO_LOG_TRANSPORT. Shows each
  // peer's capability (canP2P/canSDMA/canRDMA; RDMA only once this comm has
  // opened its NIC) alongside whether this DevComm has materialized resources
  // for that transport — useful for verifying gdaConnectionType behavior end-to-end.
  if (const char* env = std::getenv("MORI_CCO_LOG_TRANSPORT")) {
    if (env[0] != '0') {
      const bool sdmaPoolActive =
          (hostShadow.sdma.sdmaNumQueue > 0 && hostShadow.sdma.signalBuf != nullptr);

      // Build the entire table into one string and emit atomically — avoids
      // interleaving when ranks fork-write to the same stderr concurrently.
      std::string buf;
      buf.reserve(256 + 64 * comm->worldSize);
      char line[192];
      snprintf(line, sizeof(line),
               "[cco] DevComm rank=%d/%d connType=%s proxyConnType=%s — transport map "
               "(CAP=capability, ACT=materialized by this DevComm%s):\n",
               comm->rank, comm->worldSize, CcoConnectionName(connType),
               CcoConnectionName(proxyConnType),
               comm->ctx->GetRdmaContext() ? "" : "; NIC not opened, no peer needs RDMA");
      buf += line;
      buf += "  peer  | cap                | active\n";
      buf += "  ------+--------------------+--------------------\n";
      const bool rdmaEnabled = comm->ctx->RdmaTransportEnabled();
      for (int peer = 0; peer < comm->worldSize; peer++) {
        if (peer == comm->rank) {
          snprintf(line, sizeof(line), "  %4d* | SELF               | SELF\n", peer);
          buf += line;
          continue;
        }
        const auto& cap = comm->ctx->GetPeerCapabilities(peer);

        // Active = "has resources / connectivity right now":
        //   P2P  — LSA peer: the flat VA maps it (same host, or across the fabric).
        //   SDMA — LSA peer, and this DevComm has an SDMA signal pool.
        //   RDMA — this DevComm allocated a GDA or proxy QP for peer.
        const bool lsaPeer = CcoCanLsaMapPeer(comm, peer);
        const bool actP2P = lsaPeer;
        const bool actSDMA = sdmaPoolActive && lsaPeer;
        bool actRDMA = false;
        if (rdmaEnabled) {
          actRDMA = (peer < static_cast<int>(gdaPeerMask.size()) && gdaPeerMask[peer]) ||
                    (peer < static_cast<int>(proxyPeerMask.size()) && proxyPeerMask[peer]);
        }

        auto fmt = [](bool p2p, bool sdma, bool rdma, char* out, size_t n) {
          out[0] = '\0';
          if (p2p) snprintf(out + strlen(out), n - strlen(out), "P2P ");
          if (sdma) snprintf(out + strlen(out), n - strlen(out), "SDMA ");
          if (rdma) snprintf(out + strlen(out), n - strlen(out), "RDMA ");
          if (out[0] == '\0') snprintf(out, n, "(none)");
        };
        char capStr[32], actStr[32];
        fmt(cap.canP2P, cap.canSDMA, cap.canRDMA, capStr, sizeof(capStr));
        fmt(actP2P, actSDMA, actRDMA, actStr, sizeof(actStr));
        snprintf(line, sizeof(line), "  %4d  | %-18s | %-18s%s\n", peer, capStr, actStr,
                 cap.sameHost ? " (intra-node)"
                 : lsaPeer    ? " (fabric)"
                              : "");
        buf += line;
      }
      fwrite(buf.data(), 1, buf.size(), stderr);
      fflush(stderr);
    }
  }

  return 0;
}

/* ========================================================================== */
/*                           ccoDevCommGetError                            */
/* ========================================================================== */

// The live engine with this id, or end(). Ids are never reused, so a destroyed
// DevComm (or a copy of one) finds nothing. Caller holds comm->allocMutex.
static auto FindProxyEngine(ccoComm* comm, uint64_t engineId) {
  return std::find_if(comm->proxyEngines.begin(), comm->proxyEngines.end(),
                      [engineId](const auto& entry) { return entry.first == engineId; });
}

int ccoDevCommGetError(ccoComm* comm, const ccoDevComm* devComm, ccoDevCommError* err) {
  if (comm == nullptr || devComm == nullptr || err == nullptr) return -1;
  *err = ccoDevCommError{};
  if (devComm->proxy.engineId == 0) return 0;
  // The lock keeps a concurrent destroy from freeing the engine.
  std::lock_guard<std::mutex> lock(comm->allocMutex);
  auto it = FindProxyEngine(comm, devComm->proxy.engineId);
  return it == comm->proxyEngines.end() ? 0 : ccoProxyEngineGetError(it->second, err);
}

/* ========================================================================== */
/*                           ccoDevCommDestroy                             */
/* ========================================================================== */

int ccoDevCommDestroy(ccoComm* comm, ccoDevComm* devComm) {
  if (!devComm) return 0;

  // devComm is the caller's host struct (filled by ccoDevCommCreate); read its
  // device-pointer fields directly to release the resources they reference.
  ccoDevComm& hostShadow = *devComm;

  // ccoProxy first, so no proxy thread runs while the rest is torn down. With
  // comm == nullptr, ccoCommDestroy already stopped it.
  if (hostShadow.proxy.engineId != 0 && comm != nullptr) {
    ccoProxyEngine* engine = nullptr;
    {
      std::lock_guard<std::mutex> lock(comm->allocMutex);
      auto it = FindProxyEngine(comm, hostShadow.proxy.engineId);
      if (it != comm->proxyEngines.end()) {
        engine = it->second;
        comm->proxyEngines.erase(it);
      }
    }
    ccoProxyEngineDestroy(engine);  // null: not live on comm
  }
  hostShadow.proxy = {};

  auto& ibgda = hostShadow.ibgda;

  // Resource window: undoes ccoMemAlloc + ccoWindowRegister done in
  // DevCommCreate. WindowDeregister handles MR deregister, peer-VA unmap,
  // imported handle release, and frees the GPU ccoWindowDevice. MemFree
  // then releases the physical pages and returns the slot to vaManager.
  if (const auto& rw = hostShadow.resourceWindow_inlined; rw.winBase && comm) {
    void* const localPtr = rw.winBase + static_cast<size_t>(rw.lsaRank) * comm->perRankSize;
    auto it = std::find_if(comm->windows.begin(), comm->windows.end(),
                           [&](const ccoWindowHost* wh) { return wh && wh->localPtr == localPtr; });
    if (it != comm->windows.end()) {
      (void)ccoWindowDeregister(comm, (*it)->devPtr);
      (void)ccoMemFree(comm, localPtr);
    }
  }

  // QP endpoints array. signalBuf/Shadows/counterBuf are sub-pointers into
  // the resource window — they were freed above by ccoWindowDeregister +
  // ccoMemFree, so no separate hipFree needed.
  if (ibgda.endpoints) {
    std::vector<application::RdmaEndpoint> eps;
    {
      std::lock_guard<std::mutex> lock(gDevCommEpsMutex);
      auto it = gDevCommEps.find(ibgda.endpoints);
      if (it != gDevCommEps.end()) {
        eps = std::move(it->second);
        gDevCommEps.erase(it);
      }
    }
    if (!eps.empty() && comm && comm->ctx) {
      // The endpoints' GPU-side rings are uncached memory too.
      mori::application::FlushL2BeforeFree(comm->hipDev);
      comm->ctx->DestroyAdditionalEndpoints(eps, ibgda.numQpPerPe);
    }
    HIP_RUNTIME_CHECK(hipFree(ibgda.endpoints));
  }

  // SDMA pool: signalBuf lives in the resource window, released above.
  if (hostShadow.sdma.peerSignalPtrs) HIP_RUNTIME_CHECK(hipFree(hostShadow.sdma.peerSignalPtrs));

  ccoWindowTableNode* node = hostShadow.windowTable;
  while (node) {
    ccoWindowTableNode nodeHost;
    HIP_RUNTIME_CHECK(
        hipMemcpy(&nodeHost, node, sizeof(ccoWindowTableNode), hipMemcpyDeviceToHost));
    HIP_RUNTIME_CHECK(hipFree(node));
    node = nodeHost.next;
  }

  return 0;
}

/* ========================================================================== */
/*                             ccoBarrierAll                               */
/* ========================================================================== */

int ccoBarrierAll(ccoComm* comm) {
  comm->bootNet->Barrier();
  return 0;
}

int ccoAllgather(ccoComm* comm, const void* mine, void* all, size_t bytes) {
  if (!comm || !mine || !all) return -1;
  comm->bootNet->Allgather(const_cast<void*>(mine), all, bytes);
  return 0;
}

ccoDevComm* ccoDevCommCopyToDevice(const ccoDevComm* host) {
  ccoDevComm* device = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&device, sizeof(ccoDevComm)));
  HIP_RUNTIME_CHECK(hipMemcpy(device, host, sizeof(ccoDevComm), hipMemcpyHostToDevice));
  return device;
}

void ccoDevCommFreeDeviceCopy(ccoDevComm* devicePtr) {
  if (devicePtr) HIP_RUNTIME_CHECK(hipFree(devicePtr));
}

}  // namespace cco
}  // namespace mori
