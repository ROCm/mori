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
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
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
#include "cco_proxy_engine.hpp"
#include "src/cco/cco_check.hpp"

// Every error this file logs is also kept for the C ABI's last-error text.
#undef MORI_SHMEM_ERROR
#define MORI_SHMEM_ERROR(...) CCO_ERROR(__VA_ARGS__)

namespace mori {
namespace cco {

namespace detail {
namespace {
thread_local TlsText<2048> tlsErrors;
}  // namespace

void RecordError(const std::string& msg) {
  if (tlsErrors.len != 0) tlsErrors.Append("; ", 2);
  tlsErrors.Append(msg);
}

std::string TakeErrors() {
  std::string out(tlsErrors.text, tlsErrors.len);
  tlsErrors.Clear();
  return out;
}
}  // namespace detail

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
      "no SDMA queues will be created ({}; sdmaQueueCount={}): every ccoSdma put "
      "on this comm will move no bytes",
      why, requestedChannels);
}

int ccoSdmaSetupCommQueues(ccoComm* comm, int requestedChannels) {
#if BUILD_CCO_SDMA
  // Idempotent: the first DevComm that asks fixes the channel count; later ones,
  // including those that ask for 0, reuse it.
  if (comm->sdmaDevHandles != nullptr) {
    int want = std::min(requestedChannels, anvil::kMaxSdmaChannelsPerPair);
    if (want > 0 && want != comm->sdmaNumQueue) {
      MORI_SHMEM_WARN("sdmaQueueCount {} ignored; comm already has {}", requestedChannels,
                      comm->sdmaNumQueue);
    }
    return 0;
  }

  // Only an explicit count creates queues; MORI_ENABLE_SDMA just permits them.
  // Idle queues still cost: each KFD sdma_<gpu_id> read scans their registers.
  if (requestedChannels <= 0) {
    comm->sdmaNumQueue = 0;
    return 0;
  }

  bool anySdmaCapable = false;
  for (int pe = 0; pe < comm->worldSize; pe++) {
    if (comm->ctx->GetPeerCapabilities(pe).canSDMA) {
      anySdmaCapable = true;
      break;
    }
  }
  if (!(comm->ctx->IsSdmaEnabled() && anySdmaCapable)) {
    bool envOn = comm->ctx->IsSdmaEnabled();
    ccoSdmaReportNoQueues(
        true, requestedChannels,
        !envOn ? "MORI_ENABLE_SDMA is not enabled" : "no peer reports SDMA capability");
    comm->sdmaNumQueue = 0;
    return 0;
  }

  // Adopt the count actually connected so device-side indexing stays in bounds.
  try {
    comm->ctx->EnsureSdmaTransport(requestedChannels);
  } catch (const std::exception& e) {
    // e.g. KFD refusing a queue because the engine's slots are taken.
    MORI_SHMEM_ERROR("SDMA queue setup failed: {}", e.what());
    comm->sdmaNumQueue = 0;
    return -1;
  }
  comm->sdmaNumQueue = comm->ctx->SdmaChannels();

  // sdmaDevHandles is lsaSize × sdmaNumQueue, indexed by lsaRank (kernel-facing
  // logical slot). The anvil queue lookup, however, is keyed on the host-global
  // KFD node id of each GPU (exchanged in Context), so it stays correct even
  // under sliced HIP_VISIBLE_DEVICES where HIP ordinals diverge from topology.
  int srcNode = comm->ctx->LocalKfdNode();
  size_t numSlots = static_cast<size_t>(comm->lsaSize) * comm->sdmaNumQueue;
  const size_t slotBytes = numSlots * sizeof(ccoSdmaQueueDeviceHandle*);
  ccoSdmaQueueDeviceHandle** devHandles = nullptr;
  auto fail = [&]() {
    if (devHandles) (void)hipFree(devHandles);
    comm->sdmaNumQueue = 0;
    return -1;
  };
  if (!CCO_HIP_OK(hipMalloc(&devHandles, slotBytes)) ||
      !CCO_HIP_OK(hipMemset(devHandles, 0, slotBytes)))
    return fail();

  for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
    int pe = comm->myNodeStart + lsa;
    if (!comm->ctx->GetPeerCapabilities(pe).canSDMA) continue;
    int dstNode = comm->ctx->KfdNodeId(pe);
    for (int q = 0; q < comm->sdmaNumQueue; q++) {
      // anvil returns its own SdmaQueueDeviceHandle*; cco stores it as an opaque
      // ccoSdmaQueueDeviceHandle* (layout-compatible, byte-copied by sizeof).
      // getSdmaQueue returns null for a pair it never connected, or a channel
      // past what that pair got; slot stays null rather than faulting here.
      auto* queue = anvil::anvil.getSdmaQueue(srcNode, dstNode, q);
      if (queue == nullptr) {
        MORI_SHMEM_ERROR("no SDMA queue for local peer {} channel {}; its puts move no bytes", lsa,
                         q);
        continue;
      }
      auto* handle = queue->deviceHandle();
      if (!CCO_HIP_OK(hipMemcpy(&devHandles[lsa * comm->sdmaNumQueue + q], &handle, sizeof(handle),
                                hipMemcpyHostToDevice)))
        return fail();
    }
  }
  comm->sdmaDevHandles = devHandles;
#else
  ccoSdmaReportNoQueues(requestedChannels > 0, requestedChannels,
                        "this mori was built BUILD_CCO_SDMA=OFF");
  comm->sdmaNumQueue = 0;
#endif  // BUILD_CCO_SDMA
  return 0;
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

// Symmetric-window VMM allocation type. Default = uncached (fine-grained),
// matching mori-shmem's hipDeviceMallocUncached heap: P2P remote reads/writes
// stay coherent over the fabric without coarse-grained L2 coherence handling.
// HIP runtimes before 7.14 still place it in the cached pool (ccoWindowUncached).
// Opt out with CCO_UNCACHED_WINDOW=0 (reverts to coarse-grained pinned memory).
// MUST be used for BOTH the granularity query and the actual hipMemCreate so
// the granularity matches the allocation.
static hipMemAllocationType CcoWindowAllocType() {
  static const bool cached = [] {
    const char* e = getenv("CCO_UNCACHED_WINDOW");
    return e && atoi(e) == 0;
  }();
  if (cached) return hipMemAllocationTypePinned;
  // hipMemAllocationTypeUncached was added on 2025-09-11 (HIP_VERSION > 70051831).
  // Guard the symbol so CCO still builds on older ROCm (e.g. 7.0.0); mirror the
  // shmem path in symmetric_memory.cpp: use the raw value 0x40000000 on the
  // 70051831 build where the symbol may be missing (excluding the buggy
  // 7c9236b16 build), and fall back to Pinned on anything older.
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
                             const ccoCommConfig& config, ccoComm** outComm);

// Caller's config over the defaults; fields past an older caller's `size` keep defaults.
static bool CcoResolveCommConfig(const ccoCommConfig* in, ccoCommConfig* out) {
  const ccoCommConfig defaults = CCO_COMM_CONFIG_INITIALIZER;
  *out = defaults;
  if (in == nullptr) return true;
  if (in->magic != CCO_API_MAGIC) {
    MORI_SHMEM_ERROR(
        "ccoCommCreate: config->magic mismatch (got {:#x}, expect {:#x}) — "
        "must initialize via CCO_COMM_CONFIG_INITIALIZER",
        in->magic, CCO_API_MAGIC);
    return false;
  }
  if (in->version > CCO_API_VERSION) {
    MORI_SHMEM_WARN("ccoCommCreate: config->version={} > runtime CCO_API_VERSION={}", in->version,
                    CCO_API_VERSION);
  }
  constexpr size_t kHead = offsetof(ccoCommConfig, cpuAffinity);
  const size_t n = std::min(in->size, sizeof(ccoCommConfig));
  if (n > kHead) {
    std::memcpy(reinterpret_cast<char*>(out) + kHead, reinterpret_cast<const char*>(in) + kHead,
                n - kHead);
  }
  return true;
}

int ccoCommCreate(const ccoUniqueId& uniqueId, int nRanks, int rank, size_t perRankVmmSize,
                  ccoComm** outComm) {
  return ccoCommCreate(uniqueId, nRanks, rank, perRankVmmSize, nullptr, outComm);
}

// Self-contained overload: build cco's built-in socket bootstrap from the id and
// delegate to the internal helper, which takes ownership (the socket bootstrap is
// Finalize()d + deleted in ccoCommDestroy).
int ccoCommCreate(const ccoUniqueId& uniqueId, int nRanks, int rank, size_t perRankVmmSize,
                  const ccoCommConfig* config, ccoComm** outComm) {
  if (!outComm || nRanks <= 0 || rank < 0 || rank >= nRanks) return -1;
  ccoCommConfig resolved;
  if (!CcoResolveCommConfig(config, &resolved)) return -1;
  application::UniqueId appUid;
  std::memcpy(&appUid, &uniqueId, sizeof(appUid));
  application::SocketBootstrapNetwork* boot = nullptr;
  try {
    boot = new application::SocketBootstrapNetwork(appUid, rank, nRanks);
  } catch (const std::exception& e) {
    MORI_SHMEM_ERROR("ccoCommCreate: bootstrap: {}", e.what());
    return -1;
  }
  return ccoCommCreateImpl(boot, perRankVmmSize, resolved, outComm);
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

// ── LSA-team (vPOD) topology detection ───────────────────────────────────────
// A vPOD is a scale-up fabric domain (AMD UALink) that may span multiple hosts;
// its GPUs are directly flat-VA (P2P) interconnectable. We mirror RCCL's MNNVL
// clique model: group ranks by (ppod_id UUID, vpod_id) read from the per-GPU
// UALink sysfs, gated on the accelerator being ACTIVE/READY. ppod_id (a UUID) is
// what makes the key globally unique — hive_id collides across hosts.
//   Precedence: MORI_CCO_FABRIC_DISABLE=1 -> force host-only LSA
//               MORI_VPOD_ID=<n>          -> explicit override (all-or-none)
//               MORI_CCO_FABRIC_CROSSNODE_LSA=1 -> whole world is one team
//               auto                      -> UALink (ppod_id, vpod_id)
//               else                      -> group by host (default)
enum CcoLsaMode { CCO_LSA_HOST = 0, CCO_LSA_MANUAL = 1, CCO_LSA_FABRIC = 2 };

struct CcoLsaKey {
  int mode;                  // CcoLsaMode
  int vpodId;                // manual value or UALink vpod_id
  int vpodSize;              // UALink vpod_size (0 if n/a)
  unsigned char ppodId[16];  // UALink ppod_id UUID (zeros if n/a)
};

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
static bool CcoReadFabricKey(int hipDev, CcoLsaKey* key) {
  char bdf[32] = {0};
  if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), hipDev) != hipSuccess) return false;
  for (char* p = bdf; *p; ++p) *p = static_cast<char>(tolower(*p));
  std::string dir = std::string("/sys/bus/pci/devices/") + bdf + "/ualink";

  std::string link, state, ppod;
  if (!CcoReadSysfsLine(dir + "/link_type", link)) return false;  // not a UALink GPU
  if (link != "UALoE" && link != "UALLink") return false;
  if (!CcoReadSysfsLine(dir + "/accel_state", state)) return false;
  if (state != "active" && state != "ready") return false;  // not usable yet
  if (!CcoReadSysfsLine(dir + "/ppod_id", ppod)) return false;
  if (!CcoParseUuid(ppod, key->ppodId)) return false;  // zero/garbage UUID

  std::string v;
  key->vpodId = CcoReadSysfsLine(dir + "/vpod_id", v) ? atoi(v.c_str()) : 0;
  key->vpodSize = CcoReadSysfsLine(dir + "/vpod_size", v) ? atoi(v.c_str()) : 0;
  key->mode = CCO_LSA_FABRIC;
  return true;
}

// Compute this rank's LSA-team key by the precedence above.
static void CcoComputeLsaKey(int hipDev, CcoLsaKey* key) {
  memset(key, 0, sizeof(*key));
  key->mode = CCO_LSA_HOST;
  const char* dis = getenv("MORI_CCO_FABRIC_DISABLE");
  if (dis && atoi(dis) != 0) return;  // forced host-only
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
  CcoReadFabricKey(hipDev, key);  // sets FABRIC on success, leaves HOST otherwise
}

// Two ranks share an LSA team iff their keys match. HOST mode is resolved by the
// sameHost predicate instead (this returns false for it).
static bool CcoLsaKeySame(const CcoLsaKey& a, const CcoLsaKey& b) {
  if (a.mode != b.mode) return false;
  if (a.mode == CCO_LSA_MANUAL) return a.vpodId == b.vpodId;
  if (a.mode == CCO_LSA_FABRIC)
    return a.vpodId == b.vpodId && memcmp(a.ppodId, b.ppodId, sizeof(a.ppodId)) == 0;
  return false;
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

// Exports h as a POSIX fd. ROCm 7.14 returns one fd per allocation and closes it at the last
// release (an early close strands the memory); ROCm 10 returns a new caller-owned fd per export.
// A second export of h tells them apart. If that fails the fd is treated as the runtime's: a
// leaked fd is safer than closing a number the runtime closes again.
static hipError_t CcoExportShareFd(hipMemGenericAllocationHandle_t h, int* fd, bool* owns) {
  *fd = -1;
  *owns = false;
  const hipError_t err =
      hipMemExportToShareableHandle(fd, h, hipMemHandleTypePosixFileDescriptor, 0);
  if (err != hipSuccess) return err;
  int again = -1;
  if (hipMemExportToShareableHandle(&again, h, hipMemHandleTypePosixFileDescriptor, 0) !=
          hipSuccess ||
      again < 0) {
    (void)hipGetLastError();
    MORI_SHMEM_WARN("cco: second fd export failed; leaving fd {} to the runtime", *fd);
  } else if (again != *fd) {
    close(again);
    *owns = true;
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

// Frees what a failed ccoCommCreateImpl built, at whatever step it stopped.
static void CcoCommCreateUnwind(ccoComm* comm) {
  if (comm->flatBase) {
    vmmProcessLock vmmLock;
    (void)hipMemAddressFree(comm->flatBase, static_cast<size_t>(comm->lsaSize) * comm->perRankSize);
  }
  comm->vaManager.reset();
  delete comm->ctx;
  if (comm->bootNet) {
    try {
      comm->bootNet->Finalize();
    } catch (...) {
    }
    delete comm->bootNet;
  }
  delete comm;
}

// ccoCommCreateImpl's steps; comm already owns its bootstrap. Returns -1 or throws on failure.
static int CcoCommCreateSteps(ccoComm* comm, size_t perRankVmmSize, const ccoCommConfig& config);

static int ccoCommCreateImpl(application::BootstrapNetwork* bootNet, size_t perRankVmmSize,
                             const ccoCommConfig& config, ccoComm** outComm) {
  *outComm = nullptr;
  ccoComm* comm = nullptr;
  int rc = -1;
  try {
    comm = new ccoComm();
    comm->bootNet = bootNet;
    bootNet = nullptr;
    rc = CcoCommCreateSteps(comm, perRankVmmSize, config);
  } catch (const std::exception& e) {
    // e.g. a peer that died during the bootstrap's collectives.
    MORI_SHMEM_ERROR("ccoCommCreate: {}", e.what());
  } catch (...) {
    MORI_SHMEM_ERROR("ccoCommCreate: unknown exception");
  }
  if (rc == 0) {
    *outComm = comm;
    return 0;
  }
  if (comm) {
    CcoCommCreateUnwind(comm);
  } else if (bootNet) {
    delete bootNet;
  }
  return -1;
}

static int CcoCommCreateSteps(ccoComm* comm, size_t perRankVmmSize, const ccoCommConfig& config) {
  // Pin this thread to its GPU's NUMA-local CPUs before the bootstrap, the
  // Context and any worker thread below (new threads inherit the affinity).
  // This is the bind site for the CCO path; src/shmem/init.cpp binds the shmem
  // path, so without this call a CCO-only job runs unbound. Unbound, two
  // per-node ranks can land on the two SMT siblings of one core and both run at
  // half speed. Requires the caller to have
  // hipSetDevice()'d, the same contract step 2 below relies on when it caches
  // comm->hipDev. config.cpuAffinity=0 or MORI_IGNORE_CPU_AFFINITY=1 disables.
  if (config.cpuAffinity) application::BindCallingThreadToGpuNumaOnce();

  comm->lsaOnly = config.lsaOnly != 0;

  // Step 1: bootstrap
  comm->bootNet->Initialize();
  comm->rank = comm->bootNet->GetLocalRank();
  comm->worldSize = comm->bootNet->GetWorldSize();

  // Socket-path group ID: rank 0's pid plus a per-process comm count, unique per comm.
  static std::atomic<uint32_t> commSeq{0};
  int64_t myId = (static_cast<int64_t>(getpid()) << 24) |
                 static_cast<int64_t>(commSeq.fetch_add(1) & 0xFFFFFFu);
  std::vector<int64_t> allIds(comm->worldSize);
  comm->bootNet->Allgather(&myId, allIds.data(), sizeof(int64_t));
  comm->groupId = allIds[0];

  MORI_SHMEM_TRACE("ccoCommCreate: rank={} worldSize={} groupId={}", comm->rank, comm->worldSize,
                   comm->groupId);

  // lsaOnly decides which collectives later calls run, so all ranks must agree.
  {
    int mine = comm->lsaOnly ? 1 : 0;
    std::vector<int> all(comm->worldSize);
    comm->bootNet->Allgather(&mine, all.data(), sizeof(int));
    const int nLsaOnly = static_cast<int>(std::count(all.begin(), all.end(), 1));
    if (nLsaOnly != 0 && nLsaOnly != comm->worldSize) {
      MORI_SHMEM_ERROR("ccoCommCreate: lsaOnly set on {}/{} ranks — must match on all ranks",
                       nLsaOnly, comm->worldSize);
      return -1;
    }
  }

  // Step 2: context (peer capabilities). NICs stay closed until a peer needs RDMA (below).
  comm->ctx = new application::Context(*comm->bootNet, /*deferRdma=*/true);
  comm->defaultNumQpPerPe = comm->ctx->GetNumQpPerPe();

  // Cache the bound device once (used by topology detection below and later by
  // ccoMemAlloc / ccoWindowRegister). Callers MUST keep the calling thread bound
  // to this device for any later CCO API on this comm.
  if (!CCO_HIP_OK(hipGetDevice(&comm->hipDev))) return -1;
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
  // then we allgather + decide the job-wide grouping. Manual (MORI_VPOD_ID) is
  // all-or-none; UALink fabric grouping only kicks in when EVERY rank reports a
  // ready fabric (else fall back to host LSA + RDMA, like RCCL disabling MNNVL).
  CcoLsaKey myKey;
  CcoComputeLsaKey(comm->hipDev, &myKey);
  std::vector<CcoLsaKey> allKeys(comm->worldSize);
  comm->bootNet->Allgather(&myKey, allKeys.data(), sizeof(CcoLsaKey));

  int manualCnt = 0, fabricCnt = 0;
  for (const auto& k : allKeys) {
    if (k.mode == CCO_LSA_MANUAL)
      manualCnt++;
    else if (k.mode == CCO_LSA_FABRIC)
      fabricCnt++;
  }
  bool vpodMode;
  if (manualCnt > 0) {
    if (manualCnt != comm->worldSize) {
      MORI_SHMEM_ERROR(
          "ccoCommCreate: MORI_VPOD_ID set on {}/{} ranks — manual vPOD grouping must "
          "be all-or-none across the job.",
          manualCnt, comm->worldSize);
      return -1;
    }
    vpodMode = true;
  } else if (fabricCnt == comm->worldSize) {
    vpodMode = true;  // every rank on a ready UALink fabric
  } else {
    vpodMode = false;  // host LSA + RDMA (default / no fabric / mixed readiness)
    if (fabricCnt > 0)
      MORI_SHMEM_INFO(
          "ccoCommCreate: UALink fabric ready on only {}/{} ranks — using host LSA + RDMA",
          fabricCnt, comm->worldSize);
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
        return -1;
      }
    }

    comm->lsaSize = lsaCount;
    comm->myNodeStart = firstInTeam;
    comm->lsaRank = comm->rank - firstInTeam;

    // Sanity: on a UALink fabric the team should match the reported vpod_size
    // (a mismatch just means a subset of the vPOD was launched — informational).
    if (myKey.mode == CCO_LSA_FABRIC && myKey.vpodSize > 0 && lsaCount != myKey.vpodSize) {
      MORI_SHMEM_INFO(
          "ccoCommCreate: LSA team size {} != UALink vpod_size {} (subset of the vPOD "
          "launched?)",
          lsaCount, myKey.vpodSize);
    }

    MORI_SHMEM_INFO(
        "ccoCommCreate: lsa topology rank={} lsaSize={} lsaRank={} lsaStart={} "
        "mode={} spansHosts={}",
        comm->rank, comm->lsaSize, comm->lsaRank, comm->myNodeStart,
        (myKey.mode == CCO_LSA_FABRIC ? "fabric" : (vpodMode ? "manual" : "host")), lsaSpansHosts);
  }

  // Step 3: reserve flat VA. Always 4GB-aligned so stride4G = perRankSize >> 32
  // is lossless. perRankVmmSize == 0 defaults to GPU total memory.
  if (perRankVmmSize == 0) {
    size_t freeMem = 0, totalMem = 0;
    if (!CCO_HIP_OK(hipMemGetInfo(&freeMem, &totalMem))) return -1;
    perRankVmmSize = totalMem;
  }
  perRankVmmSize = AlignUp(perRankVmmSize, 1ULL << 32);
  comm->perRankSize = perRankVmmSize;

  bool anySpansHosts = false;  // some rank's LSA team spans hosts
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
    // The handle type picks ccoWindowRegister's collectives, so all ranks must share it:
    // fabric only if every rank's probe succeeded.
    struct Probe {
      int fabric;
      int spansHosts;
    };
    Probe mine = {comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat) ? 1 : 0,
                  lsaSpansHosts ? 1 : 0};
    std::vector<Probe> allProbes(comm->worldSize);
    comm->bootNet->Allgather(&mine, allProbes.data(), sizeof(Probe));
    int nFabric = 0;
    for (const Probe& p : allProbes) {
      nFabric += p.fabric;
      anySpansHosts = anySpansHosts || p.spansHosts;
    }
    if (mine.fabric && nFabric != comm->worldSize) {
      MORI_SHMEM_INFO("ccoCommCreate: fabric handles on only {}/{} ranks; using the FD path",
                      nFabric, comm->worldSize);
      comm->handleType = static_cast<int>(hipMemHandleTypePosixFileDescriptor);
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
  // Every rank fails together, so none is left waiting in a later collective.
  if (anySpansHosts && comm->handleType != static_cast<int>(hipMemHandleTypeFabricCompat)) {
    MORI_SHMEM_ERROR(
        "ccoCommCreate: an LSA team spans hosts (cross-node vPOD) but fabric handle support "
        "is missing on some rank — cannot map peer VAs across nodes. Fix the fabric/driver, "
        "or scope MORI_VPOD_ID to a single host.");
    return -1;
  }
  if (lsaSpansHosts) {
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
    if (!CCO_HIP_OK(hipMemGetAllocationGranularity(&granularity, &allocProp,
                                                   hipMemAllocationGranularityRecommended)) ||
        !CCO_HIP_OK(hipMemAddressReserve(&comm->flatBase, totalVaSize, granularity, nullptr, 0)))
      return -1;
    comm->vmmGranularity = granularity;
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

  // SDMA queues are set up in ccoDevCommCreate, where reqs.sdmaQueueCount is
  // known; sdmaNumQueue stays 0 until then.

  // RDMA QP endpoints are NOT pre-allocated here. ccoDevCommCreate builds
  // a fresh QP set per DevComm via ctx->CreateAdditionalEndpoints, sized by
  // reqs.gdaContextCount, so multiple DevComms can coexist with independent
  // QP state.

  // Every peer is LSA-mapped on a single node, so windows need no MR until a FULL DevComm.
  // An lsaOnly comm never opens the NIC, so its windows never get an MR either.
  comm->windowMrsEnabled = !comm->lsaOnly && comm->lsaSize < comm->worldSize;
  // Peers outside the LSA team are reached over RDMA; otherwise only a FULL DevComm opens the NIC.
  if (comm->windowMrsEnabled) comm->ctx->EnsureRdmaTransport();

  MORI_SHMEM_INFO(
      "ccoCommCreate: rank={}/{} groupId={} flatBase={} perRankSize={} "
      "granularity={} defaultNumQpPerPe={} rdma={} fabric={}",
      comm->rank, comm->worldSize, comm->groupId, comm->flatBase, comm->perRankSize,
      comm->vmmGranularity, comm->defaultNumQpPerPe, comm->ctx->RdmaTransportEnabled(),
      comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat));
  return 0;
}

/* ========================================================================== */
/*                             ccoCommDestroy                              */
/* ========================================================================== */

int ccoCommDestroy(ccoComm* comm) {
  if (!comm) return 0;
  // Best effort: a failed step is reported, and the rest still runs.
  int rc = 0;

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
    if (ccoWindowDeregister(comm, wh->devPtr) != 0) rc = -1;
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
      if (!meta.isFabric && meta.shareFd >= 0 && meta.ownsShareFd) close(meta.shareFd);
    }
  }
  comm->allocTable.clear();

  if (comm->sdmaDevHandles && !CCO_HIP_OK(hipFree(comm->sdmaDevHandles))) rc = -1;

  // Release flat VA — sized to match the reservation in ccoCommCreate.
  if (comm->flatBase) {
    size_t totalVaSize = static_cast<size_t>(comm->lsaSize) * comm->perRankSize;
    vmmProcessLock vmmLock;
    if (!CCO_HIP_OK(hipMemAddressFree(comm->flatBase, totalVaSize))) rc = -1;
  }

  // The context frees the GPU-side RDMA rings, which are uncached memory too.
  mori::application::FlushL2BeforeFree(comm->hipDev);
  delete comm->ctx;
  comm->bootNet->Finalize();
  delete comm->bootNet;

  delete comm;
  return rc;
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

int ccoMemAlloc(ccoComm* comm, size_t size, void** outPtr) {
  if (outPtr == nullptr) {
    MORI_SHMEM_ERROR("ccoMemAlloc: outPtr is NULL");
    return -1;
  }
  if (size == 0) {
    *outPtr = nullptr;
    return 0;
  }

  // ionic MRs over a >2 GiB VMM allocation that is not a 2 MiB multiple fail with ENOMEM.
  // Only the physical size is padded; the slot keeps vmmGranularity alignment, which is what
  // keeps slotOffset identical across ranks (flatBase is only reserved at that alignment).
  size_t alignedSize = AlignUp(size, comm->vmmGranularity);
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
  hipMemAllocationProp allocProp = {};
  allocProp.type = CcoWindowAllocType();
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

  hipMemGenericAllocationHandle_t physHandle = 0;
  hipError_t err = hipSuccess;
  void* localVa = reinterpret_cast<void*>(slotAddr);
  {
    vmmProcessLock vmmLock;
    err = hipMemCreate(&physHandle, alignedSize, &allocProp, 0);
    if (err != hipSuccess) {
      MORI_SHMEM_ERROR("ccoMemAlloc: hipMemCreate failed: {} ({})", static_cast<int>(err),
                       hipGetErrorString(err));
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

  if (useFabric) {
    err = hipMemExportToShareableHandle(&meta.fabricHandle, physHandle,
                                        hipMemHandleTypeFabricCompat, 0);
  } else {
    err = CcoExportShareFd(physHandle, &meta.shareFd, &meta.ownsShareFd);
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
  if (useFabric) {
    err = hipMemExportToShareableHandle(&meta.fabricHandle, physHandle,
                                        hipMemHandleTypeFabricCompat, 0);
  } else {
    err = CcoExportShareFd(physHandle, &meta.shareFd, &meta.ownsShareFd);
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

  if (!meta.isFabric && meta.shareFd >= 0 && meta.ownsShareFd) close(meta.shareFd);

  return 0;
}

/* ========================================================================== */
/*                         ccoWindowRegister (ptr)                         */
/* ========================================================================== */

// Collective: register wh's RDMA MR, Allgather rkeys, publish lkey/rkeys into its device struct
// with copies on `stream` (null: the null stream), and wait for them.
static int CcoWindowRegisterMr(ccoComm* comm, ccoWindowHost* wh, bool isFabric, int shareFd,
                               size_t dataOffset, hipStream_t stream) {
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
        return -1;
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

  CCO_HIP_TRY(hipMemcpyAsync(wh->peerRkeys_gpu, peerRkeys.data(),
                             sizeof(uint32_t) * comm->worldSize, hipMemcpyHostToDevice, stream));
  CCO_HIP_TRY(hipMemcpyAsync(&wh->devPtr->ibgdaWin.lkey, &lkey, sizeof(lkey), hipMemcpyHostToDevice,
                             stream));
  CCO_HIP_TRY(hipMemcpyAsync(&wh->devPtr->ibgdaWin.iovaBias, &iovaBias, sizeof(iovaBias),
                             hipMemcpyHostToDevice, stream));
  CCO_HIP_TRY(hipStreamSynchronize(stream));

  MORI_SHMEM_INFO("ccoWindowRegister: rank={} win={} lkey={}", comm->rank, (void*)wh->devPtr, lkey);
  for (int pe = 0; pe < comm->worldSize; pe++) {
    MORI_SHMEM_INFO("  PE {}: rkey={}", pe, peerRkeys[pe]);
  }
  return 0;
}

int ccoWindowRegister(ccoComm* comm, void* ptr, size_t size, ccoWindow_t* outWin) {
  return ccoWindowRegister(comm, ptr, size, /*stream=*/nullptr, outWin);
}

int ccoWindowRegister(ccoComm* comm, void* ptr, size_t size, hipStream_t stream,
                      ccoWindow_t* outWin) {
  // Names this register's socket rendezvous; slot offsets differ across ranks once frees diverge.
  const uint64_t windowSeq = comm->windowSeq++;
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

  // Peer addresses are winBase-relative, so every rank must import at the same data offset.
  uint64_t dataOffset = meta.dataOffset;
  std::vector<uint64_t> allDataOffsets(worldSize, 0);
  comm->bootNet->Allgather(&dataOffset, allDataOffsets.data(), sizeof(uint64_t));
  for (int pe = 0; pe < worldSize; pe++) {
    if (allDataOffsets[pe] != dataOffset) {
      MORI_SHMEM_ERROR(
          "ccoWindowRegister: rank {} data offset {} differs from rank {} offset {}; imported "
          "buffers must start at the same offset in their allocations on every rank",
          rank, dataOffset, pe, allDataOffsets[pe]);
      return -1;
    }
  }

  // P2P imported handles — collected during the exchange loop below,
  // ownership later transferred to ccoWindowHost so Deregister can release.
  std::vector<hipMemGenericAllocationHandle_t> p2pImportedHandles;

  // P2P: exchange handles with same-node peers and map their slots into
  // the LSA flat VA.
  std::vector<int> p2pPeers;
  for (int pe = 0; pe < worldSize; pe++) {
    if (CcoCanLsaMapPeer(comm, pe)) {
      p2pPeers.push_back(pe);
    }
  }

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
                           crossNodePeer ? " (cross-node fabric not load/store-reachable?)" : "");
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
                               std::to_string(windowSeq) + "_g" + std::to_string(sortedGroup[0]) +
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

  // Undoes the peer mappings and GPU structs when a later step fails.
  uint32_t* peerRkeys_gpu = nullptr;
  ccoWindowDevice* devPtr = nullptr;
  auto fail = [&]() {
    if (devPtr) (void)hipFree(devPtr);
    if (peerRkeys_gpu) (void)hipFree(peerRkeys_gpu);
    vmmProcessLock vmmLock;
    for (int pe : p2pPeers) {
      void* peerVa = static_cast<char*>(comm->flatBase) +
                     static_cast<size_t>(CcoPeToLsaRank(comm, pe)) * comm->perRankSize + slotOffset;
      (void)hipMemUnmap(peerVa, alignedSize);
    }
    for (auto handle : p2pImportedHandles) (void)hipMemRelease(handle);
    return -1;
  };

  // lkey/rkeys stay 0 until CcoWindowRegisterMr fills them in.
  // The window's device structs are set up on `stream`, so a caller's stream order holds.
  if (!CCO_HIP_OK(hipMalloc(&peerRkeys_gpu, sizeof(uint32_t) * worldSize)) ||
      !CCO_HIP_OK(hipMemsetAsync(peerRkeys_gpu, 0, sizeof(uint32_t) * worldSize, stream)))
    return fail();

  ccoWindowDevice hostShadow = {};
  hostShadow.winBase = static_cast<char*>(comm->flatBase) + slotOffset + dataOffset;
  hostShadow.stride4G = static_cast<uint32_t>(comm->perRankSize >> 32);
  hostShadow.lsaRank = comm->lsaRank;
  hostShadow.ibgdaWin.peerRkeys = peerRkeys_gpu;

  if (!CCO_HIP_OK(hipMalloc(&devPtr, sizeof(ccoWindowDevice))) ||
      !CCO_HIP_OK(hipMemcpyAsync(devPtr, &hostShadow, sizeof(ccoWindowDevice),
                                 hipMemcpyHostToDevice, stream)) ||
      !CCO_HIP_OK(hipStreamSynchronize(stream)))
    return fail();

  auto wh = std::make_unique<ccoWindowHost>();
  wh->localPtr = localPtr;
  wh->size = size;
  wh->devPtr = devPtr;
  wh->peerRkeys_gpu = peerRkeys_gpu;

  if (comm->windowMrsEnabled &&
      CcoWindowRegisterMr(comm, wh.get(), useFabric, meta.shareFd, dataOffset, stream) != 0) {
    application::RdmaDeviceContext* rdmaDevCtx = comm->ctx->GetRdmaDeviceContext();
    if (rdmaDevCtx) rdmaDevCtx->DeregisterRdmaMemoryRegion(localPtr);
    return fail();
  }
  wh->peerImportedHandles = std::move(p2pImportedHandles);

  // Publish into the per-comm window table (drives findWindow lookups).
  ccoComm::WindowTableEntry tableEntry;
  tableEntry.base = reinterpret_cast<uintptr_t>(localPtr);
  tableEntry.size = static_cast<uintptr_t>(size);
  tableEntry.devPtr = devPtr;
  comm->windowTableEntries.push_back(tableEntry);
  comm->windows.push_back(wh.release());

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
  return ccoWindowRegister(comm, externalPtr, size, /*stream=*/nullptr, outWin, localPtr);
}

int ccoWindowRegister(ccoComm* comm, void* externalPtr, size_t size, hipStream_t stream,
                      ccoWindow_t* outWin, void** localPtr) {
  void* ptr = nullptr;
  int ret = ccoMemImport(comm, externalPtr, size, &ptr);
  if (ret != 0) return ret;

  ret = ccoWindowRegister(comm, ptr, size, stream, outWin);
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

  // Best effort: the window is gone either way.
  int rc = 0;
  if (wh->peerRkeys_gpu && !CCO_HIP_OK(hipFree(wh->peerRkeys_gpu))) rc = -1;
  if (wh->devPtr && !CCO_HIP_OK(hipFree(wh->devPtr))) rc = -1;

  comm->windows.erase(comm->windows.begin() + idx);
  delete wh;
  return rc;
}

/* ========================================================================== */
/*                            ccoDevCommCreate                             */
/* ========================================================================== */

// Opens this comm's NICs for a DevComm; a failure (e.g. rail flags that differ) is an error.
static int CcoOpenNics(ccoComm* comm) {
  try {
    comm->ctx->EnsureRdmaTransport();
  } catch (const std::exception& e) {
    MORI_SHMEM_ERROR("ccoDevCommCreate: opening the NICs failed: {}", e.what());
    return -1;
  }
  return 0;
}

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
  // lsaOnly has no NIC: FULL always needs QPs, CROSSNODE/RAIL only across LSA teams.
  if (comm->lsaOnly && reqs->gdaConnectionType != CCO_GDA_CONNECTION_NONE &&
      (reqs->gdaConnectionType == CCO_GDA_CONNECTION_FULL || comm->lsaSize < comm->worldSize)) {
    MORI_SHMEM_ERROR(
        "ccoDevCommCreate: gdaConnectionType {} needs RDMA, which an lsaOnly comm does not open "
        "(lsaSize={} worldSize={})",
        static_cast<int>(reqs->gdaConnectionType), comm->lsaSize, comm->worldSize);
    return -1;
  }

  // FULL reaches LSA peers by NIC loopback; keyed on the requested type so all ranks open theirs.
  if (reqs->gdaConnectionType == CCO_GDA_CONNECTION_FULL && CcoOpenNics(comm) != 0) return -1;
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

  // Releases what hostShadow holds so far when a later step fails.
  auto fail = [&]() {
    (void)ccoDevCommDestroy(comm, &hostShadow);
    return -1;
  };

  // ccoProxy: resolve its connection like GDA's, then agree across ranks.
  const CcoProxyRequest proxyReq = CcoParseProxyRequest(reqs);
  const bool proxyConnValid =
      proxyReq.connType >= CCO_GDA_CONNECTION_NONE && proxyReq.connType <= CCO_GDA_CONNECTION_RAIL;
  // As for GDA: a FULL proxy connection reaches LSA peers by NIC loopback. On an
  // lsaOnly comm it resolves to NONE, which the agreement below reports.
  if (proxyReq.connType == CCO_GDA_CONNECTION_FULL && !comm->lsaOnly && CcoOpenNics(comm) != 0)
    return -1;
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
      if (CcoWindowRegisterMr(comm, wh, isFabric, shareFd, dataOffset, /*stream=*/nullptr) != 0)
        return -1;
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
    if (!CCO_HIP_OK(hipMalloc(&block, epsBytes + numMarks * sizeof(core::WqeReadyMark)))) {
      comm->ctx->DestroyAdditionalEndpoints(newEps, numQpPerPe);
      return -1;
    }
    // From here ccoDevCommDestroy (and so fail()) finds and destroys the endpoints.
    ibgda.endpoints = reinterpret_cast<core::RdmaEndpointDevice*>(block);
    {
      std::lock_guard<std::mutex> lock(gDevCommEpsMutex);
      gDevCommEps[block] = std::move(newEps);
    }
    auto* marks = reinterpret_cast<core::WqeReadyMark*>(block + epsBytes);
    if (!CCO_HIP_OK(hipMemset(marks, 0, numMarks * sizeof(core::WqeReadyMark)))) return fail();
    for (auto& ep : epsHost) {
      ep.wqHandle.readyMarks = ep.wqHandle.sqWqeNum ? marks : nullptr;
      marks += ep.wqHandle.sqWqeNum;
    }
    epsGpu = reinterpret_cast<core::RdmaEndpointDevice*>(block);
    if (!CCO_HIP_OK(hipMemcpy(epsGpu, epsHost.data(), epsBytes, hipMemcpyHostToDevice)))
      return fail();
  }
  ibgda.endpoints = epsGpu;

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
    size_t totalSize = 0;
  } layout;
  if (lsaBarrierCount > 0) layout.lsaBarrierBytes = lsaBarBytes(lsaBarrierCount);
  if (hybridBarrierCount > 0) layout.hybridLsaBarrierBytes = lsaBarBytes(hybridBarrierCount);

  bool needWindow =
      signalCount > 0 || counterCount > 0 || lsaBarrierCount > 0 || hybridBarrierCount > 0;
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
    layout.totalSize = off;
  }

  void* resourceWindowPtr = nullptr;
  ccoWindow_t resourceWindow = nullptr;
  if (layout.totalSize > 0) {
    if (ccoMemAlloc(comm, layout.totalSize, &resourceWindowPtr) != 0) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: resource window MemAlloc failed");
      return fail();
    }
    // resourceWindowPtr is fabric-exportable (ccoMemAlloc) — avoid hipMemset,
    // which returns OOM on UALink fabric pools (ROCm 7.15).
    if (!CCO_HIP_OK(CcoZeroWindowMem(resourceWindowPtr, layout.totalSize))) {
      (void)ccoMemFree(comm, resourceWindowPtr);
      return fail();
    }
    if (ccoWindowRegister(comm, resourceWindowPtr, layout.totalSize, &resourceWindow) != 0) {
      MORI_SHMEM_ERROR("ccoDevCommCreate: resource window Register failed");
      (void)ccoMemFree(comm, resourceWindowPtr);
      return fail();
    }
    hostShadow.resourceWindow = resourceWindow;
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
    if (!CCO_HIP_OK(hipMemcpy(&hostShadow.resourceWindow_inlined, resourceWindow,
                              sizeof(ccoWindowDevice), hipMemcpyDeviceToHost)))
      return fail();
  }
  hostShadow.resourceWindow = resourceWindow;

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
      return fail();
    }
    hostShadow.proxy.connType = proxyConnType;
    std::lock_guard<std::mutex> lock(comm->allocMutex);
    hostShadow.proxy.engineId = comm->nextProxyEngineId++;
    comm->proxyEngines.emplace_back(hostShadow.proxy.engineId, engine);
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
  auto failNodes = [&]() {
    for (auto* node : gpuNodes)
      if (node) (void)hipFree(node);
    return fail();
  };
  for (size_t n = 0; n < numNodes; n++) {
    if (!CCO_HIP_OK(hipMalloc(&gpuNodes[n], sizeof(ccoWindowTableNode)))) {
      gpuNodes[n] = nullptr;
      return failNodes();
    }
    if (!CCO_HIP_OK(hipMemset(gpuNodes[n], 0, sizeof(ccoWindowTableNode)))) return failNodes();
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
    if (!CCO_HIP_OK(
            hipMemcpy(gpuNodes[n], &nodeHost, sizeof(ccoWindowTableNode), hipMemcpyHostToDevice)))
      return failNodes();
  }
  hostShadow.windowTable = gpuNodes[0];

  MORI_SHMEM_TRACE("ccoDevCommCreate: windowTable with {} windows in {} nodes", numWindows,
                   numNodes);

  // SDMA signal pool (per-DevComm). Materialized only if comm-level SDMA
  // queues are up. Pool: [lsaSize × sdmaNumQueue × uint64], shared by all
  // windows. Kernels index via devComm->sdma.signalBuf[lsaPeer * sdmaNumQueue + qId].
  //
  // SPMT-safe peer-pointer exchange: hipIpcOpenMemHandle fails when the
  // handle was exported by the same process, so for SPMT we Allgather raw
  // VAs alongside IPC handles and pick per-peer based on SameProcessP2P.
  // (See shmem's SymmMemManager::Register for the same pattern.)
  // Set up comm SDMA queues from reqs.sdmaQueueCount (0 = none).
  if (ccoSdmaSetupCommQueues(comm, reqs != nullptr ? reqs->sdmaQueueCount : 0) != 0) return fail();

  ccoSdmaContext& sdma = hostShadow.sdma;
  sdma.sdmaNumQueue = static_cast<uint32_t>(comm->sdmaNumQueue);
  if (comm->sdmaNumQueue > 0) {
    size_t poolBytes = static_cast<size_t>(comm->lsaSize) * comm->sdmaNumQueue * sizeof(uint64_t);
    uint64_t* signalBuf = nullptr;
    if (!CCO_HIP_OK(hipMalloc(&signalBuf, poolBytes))) return fail();
    sdma.signalBuf = signalBuf;
    if (!CCO_HIP_OK(hipMemset(sdma.signalBuf, 0, poolBytes))) return fail();

    // Use std::vector for host scratch so any exception thrown by
    // bootNet->Allgather (cross-rank comm) doesn't leak heap.
    hipIpcMemHandle_t myHandle;
    if (!CCO_HIP_OK(hipIpcGetMemHandle(&myHandle, sdma.signalBuf))) return fail();
    std::vector<hipIpcMemHandle_t> handles(comm->worldSize);
    comm->bootNet->Allgather(&myHandle, handles.data(), sizeof(hipIpcMemHandle_t));

    // Also Allgather raw VAs — used for same-process peers where IPC fails.
    uint64_t* myRawVa = sdma.signalBuf;
    std::vector<uint64_t*> rawVas(comm->worldSize, nullptr);
    comm->bootNet->Allgather(&myRawVa, rawVas.data(), sizeof(uint64_t*));

    std::vector<uint64_t*> peerPtrs_host(comm->lsaSize, nullptr);
    peerPtrs_host[comm->lsaRank] = sdma.signalBuf;
    // Closes the IPC mappings opened below; ccoDevCommDestroy only sees them once published.
    auto failIpc = [&]() {
      for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
        if (lsa == comm->lsaRank || !peerPtrs_host[lsa]) continue;
        if (!comm->ctx->SameProcessP2P(comm->myNodeStart + lsa))
          (void)hipIpcCloseMemHandle(peerPtrs_host[lsa]);
      }
      return fail();
    };
    for (int lsa = 0; lsa < comm->lsaSize; lsa++) {
      if (lsa == comm->lsaRank) continue;
      int pe = comm->myNodeStart + lsa;
      if (!comm->ctx->GetPeerCapabilities(pe).canSDMA) continue;

      if (comm->ctx->SameProcessP2P(pe)) {
        // Same process (SPMT): use peer's raw VA, defensively enable peer
        // access for its device. hipIpcMemLazyEnablePeerAccess doesn't run
        // here because we're not opening an IPC handle.
        peerPtrs_host[lsa] = rawVas[pe];
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, rawVas[pe]) == hipSuccess &&
            attr.device != hipInvalidDeviceId) {
          hipError_t peerErr = hipDeviceEnablePeerAccess(attr.device, 0);
          (void)hipGetLastError();
          if (peerErr != hipSuccess && peerErr != hipErrorPeerAccessAlreadyEnabled) {
            MORI_SHMEM_WARN(
                "ccoDevCommCreate: hipDeviceEnablePeerAccess(peer={}, "
                "device={}) failed: {}",
                pe, attr.device, hipGetErrorString(peerErr));
          }
        } else {
          (void)hipGetLastError();
        }
      } else {
        // Cross-process: standard IPC open.
        void* mapped = nullptr;
        hipError_t ipcErr =
            hipIpcOpenMemHandle(&mapped, handles[pe], hipIpcMemLazyEnablePeerAccess);
        // Lazy peer setup can leave hipErrorPeerAccessAlreadyEnabled as the
        // sticky last error even when the IPC mapping succeeded.  Torch checks
        // that state on its next runtime call, so consume it here.
        (void)hipGetLastError();
        if (!CCO_HIP_OK(ipcErr)) return failIpc();
        peerPtrs_host[lsa] = reinterpret_cast<uint64_t*>(mapped);
      }
    }
    uint64_t** peerSignalPtrs = nullptr;
    if (!CCO_HIP_OK(hipMalloc(&peerSignalPtrs, sizeof(uint64_t*) * comm->lsaSize)))
      return failIpc();
    if (!CCO_HIP_OK(hipMemcpy(peerSignalPtrs, peerPtrs_host.data(),
                              sizeof(uint64_t*) * comm->lsaSize, hipMemcpyHostToDevice))) {
      (void)hipFree(peerSignalPtrs);
      return failIpc();
    }
    sdma.peerSignalPtrs = peerSignalPtrs;

    sdma.deviceHandles = comm->sdmaDevHandles;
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
        //   P2P  — sameHost peer with capability (LSA flat-VA covers
        //          intra-node; window-level FD exchange happens in WindowRegister).
        //   SDMA — this DevComm allocated an SDMA signal pool AND peer canSDMA.
        //   RDMA — this DevComm allocated a GDA or proxy QP for peer.
        const bool actP2P = cap.canP2P && cap.sameHost;
        const bool actSDMA = sdmaPoolActive && cap.canSDMA;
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
                 cap.sameHost ? " (intra-node)" : "");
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
  // Best effort: a failed step is reported, and the rest still runs.
  int rc = 0;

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
  // Look up the wh->localPtr before Deregister erases the entry.
  if (hostShadow.resourceWindow && comm) {
    void* resourceWindowLocalPtr = nullptr;
    for (auto* wh : comm->windows) {
      if (wh && wh->devPtr == hostShadow.resourceWindow) {
        resourceWindowLocalPtr = wh->localPtr;
        break;
      }
    }
    if (ccoWindowDeregister(comm, hostShadow.resourceWindow) != 0) rc = -1;
    if (resourceWindowLocalPtr && ccoMemFree(comm, resourceWindowLocalPtr) != 0) rc = -1;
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
    if (!CCO_HIP_OK(hipFree(ibgda.endpoints))) rc = -1;
  }

  // SDMA pool cleanup. peerSignalPtrs is a GPU array of host-mapped peer
  // pointers — only the cross-process entries came from hipIpcOpenMemHandle
  // and need a matching close; same-process entries are raw VAs into a peer
  // thread's signalBuf and must NOT be passed to hipIpcCloseMemHandle.
  auto& sdma = hostShadow.sdma;
  if (sdma.peerSignalPtrs) {
    std::vector<uint64_t*> peerPtrs_host(hostShadow.lsaSize, nullptr);
    if (!CCO_HIP_OK(hipMemcpy(peerPtrs_host.data(), sdma.peerSignalPtrs,
                              sizeof(uint64_t*) * hostShadow.lsaSize, hipMemcpyDeviceToHost))) {
      rc = -1;  // the IPC mappings leak; nothing else knows them
      std::fill(peerPtrs_host.begin(), peerPtrs_host.end(), nullptr);
    }
    for (int lsa = 0; lsa < hostShadow.lsaSize; lsa++) {
      if (lsa == hostShadow.lsaRank) continue;
      if (!peerPtrs_host[lsa]) continue;
      int pe = hostShadow.myNodeStart + lsa;
      if (comm && comm->ctx && comm->ctx->SameProcessP2P(pe)) continue;
      (void)hipIpcCloseMemHandle(peerPtrs_host[lsa]);
    }
    if (!CCO_HIP_OK(hipFree(sdma.peerSignalPtrs))) rc = -1;
  }
  if (sdma.signalBuf && !CCO_HIP_OK(hipFree(sdma.signalBuf))) rc = -1;

  ccoWindowTableNode* node = hostShadow.windowTable;
  while (node) {
    ccoWindowTableNode nodeHost;
    // Without the node's contents the rest of the list cannot be found; it leaks.
    const bool read =
        CCO_HIP_OK(hipMemcpy(&nodeHost, node, sizeof(ccoWindowTableNode), hipMemcpyDeviceToHost));
    if (!CCO_HIP_OK(hipFree(node)) || !read) rc = -1;
    node = read ? nodeHost.next : nullptr;
  }

  return rc;
}

/* ========================================================================== */
/*                             ccoBarrierAll                               */
/* ========================================================================== */

int ccoBarrierAll(ccoComm* comm) {
  comm->bootNet->Barrier();
  return 0;
}

ccoDevComm* ccoDevCommCopyToDevice(const ccoDevComm* host) {
  if (host == nullptr) return nullptr;
  ccoDevComm* device = nullptr;
  if (!CCO_HIP_OK(hipMalloc(&device, sizeof(ccoDevComm)))) return nullptr;
  if (!CCO_HIP_OK(hipMemcpy(device, host, sizeof(ccoDevComm), hipMemcpyHostToDevice))) {
    (void)hipFree(device);
    return nullptr;
  }
  return device;
}

void ccoDevCommFreeDeviceCopy(ccoDevComm* devicePtr) {
  if (devicePtr) (void)CCO_HIP_OK(hipFree(devicePtr));
}

}  // namespace cco
}  // namespace mori
