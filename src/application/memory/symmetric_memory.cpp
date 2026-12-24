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
#include "mori/application/memory/symmetric_memory.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "hip/hip_runtime_api.h"
#include "mori/application/bootstrap/local_bootstrap.hpp"
#include "mori/application/memory/l2_flush.hpp"
#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/application/transport/sdma/anvil.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/core/core.hpp"
#include "mori/shmem/internal.hpp"
#include "mori/utils/hip_compat.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {

namespace application {

/* ---------------------------------------------------------------------------------------------- */
/*                                    Constructor / Destructor                                   */
/* ---------------------------------------------------------------------------------------------- */

SymmMemManager::SymmMemManager(BootstrapNetwork& bootNet, Context& context)
    : bootNet(bootNet), context(context) {}

namespace {

// Registration keys: what a PE contributes when a pointer is registered again. 0: not pooled.
constexpr uint64_t kKeyConflict = ~uint64_t{0};  // pooled, but smaller than the request
enum KeyTag : uint64_t { kTagRegistered = 1, kTagStaticHeap, kTagVMM };

uint64_t Mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Every PE computes the same key for one registration: its peers' pointers, or its heap offset.
uint64_t RegKey(KeyTag tag, const uintptr_t* words, int n) {
  uint64_t h = Mix64(tag);
  for (int i = 0; i < n; i++) h = Mix64(h ^ words[i]);
  return (h == 0 || h == kKeyConflict) ? 1 : h;
}

// Teardown frees warn and clear the error instead of exiting: the caller's next HIP call must not
// see it.
void FreeDeviceTolerant(void* ptr, const char* name) {
  if (ptr == nullptr) return;
  hipError_t err = hipFree(ptr);
  if (err != hipSuccess) {
    MORI_APP_WARN("hipFree failed for {} {:p}: {}", name, ptr, hipGetErrorString(err));
    (void)hipGetLastError();
  }
}

// Frees a SymmMemObj's device copy and the arrays it owns; withSdma also frees its SDMA buffers,
// which heap sub-regions share with the heap.
void FreeGpuMemObj(SymmMemObj* gpuMemObj, bool withSdma) {
  if (gpuMemObj == nullptr) return;
  SymmMemObj host{};
  hipError_t err = hipMemcpy(&host, gpuMemObj, sizeof(SymmMemObj), hipMemcpyDeviceToHost);
  if (err == hipSuccess) {
    if (withSdma) {
      FreeDeviceTolerant(host.signalPtrs, "signalPtrs");
      FreeDeviceTolerant(host.expectSignalsPtr, "expectSignalsPtr");
      FreeDeviceTolerant(host.peerSignalPtrs, "peerSignalPtrs");
      FreeDeviceTolerant(host.deviceHandles_d, "deviceHandles_d");
    }
    FreeDeviceTolerant(host.peerPtrs, "peerPtrs");
    FreeDeviceTolerant(host.p2pPeerPtrs, "p2pPeerPtrs");
    FreeDeviceTolerant(host.peerRkeys, "peerRkeys");
  } else {
    MORI_APP_WARN("hipMemcpy failed for GPU SymmMemObj during deregistration: {}",
                  hipGetErrorString(err));
    (void)hipGetLastError();
  }
  FreeDeviceTolerant(gpuMemObj, "SymmMemObj");
}

// The host copy's arrays; vmmLkeyInfo/vmmRkeyInfo belong to the VMM heap object.
void FreeCpuMemObj(SymmMemObj* cpuMemObj) {
  free(cpuMemObj->peerPtrs);
  free(cpuMemObj->p2pPeerPtrs);
  free(cpuMemObj->peerRkeys);
  free(cpuMemObj->ipcMemHandles);
  delete cpuMemObj;
}

}  // namespace

SymmMemManager::~SymmMemManager() {
  // Objects still live at finalize go the way their free path would.
  while (!memObjPool.empty()) {
    void* ptr = memObjPool.begin()->first;
    auto info = objInfos.find(ptr);
    ObjKind kind = info == objInfos.end() ? ObjKind::Registered : info->second.kind;
    switch (kind) {
      case ObjKind::StaticHeapSubRegion:
        DeregisterStaticHeapSubRegion(ptr);
        break;
      case ObjKind::VMM:
        VMMDeregisterSymmMemObj(ptr);
        break;
      case ObjKind::Malloc:
        DropPoolObj(ptr);
        FreeDeviceTolerant(ptr, "shmem_malloc buffer");
        break;
      case ObjKind::HostMalloc:
        DropPoolObj(ptr);
        free(ptr);
        break;
      default:
        DropPoolObj(ptr);
    }
  }
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    Basic Memory Allocation                                    */
/* ---------------------------------------------------------------------------------------------- */

SymmMemObjPtr SymmMemManager::HostMalloc(size_t size, size_t alignment) {
  void* ptr = nullptr;
  int status = posix_memalign(&ptr, alignment, size);
  assert(!status);
  memset(ptr, 0, size);
  SymmMemObjPtr obj = RegisterSymmMemObj(ptr, size);
  if (!obj.IsValid()) {
    free(ptr);
    return obj;
  }
  objInfos[ptr].kind = ObjKind::HostMalloc;
  return obj;
}

void SymmMemManager::HostFree(void* localPtr) {
  free(localPtr);
  DropPoolObj(localPtr);
}

SymmMemObjPtr SymmMemManager::Malloc(size_t size) {
  void* ptr = nullptr;
  // Use the Context-cached snapshot rather than getenv() so this stays
  // consistent with the transport selection that was made when the Context
  // was constructed. Without this, late env mutations (e.g. a test setting
  // MORI_ENABLE_SDMA after worker init) flip allocations to uncached
  // hipExtMallocWithFlags while transport selection still believes P2P,
  // producing cache/IPC inconsistency hangs.
  if (context.IsSdmaEnabled()) {
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags(&ptr, size, hipDeviceMallocUncached));
  } else {
    HIP_RUNTIME_CHECK(hipMalloc(&ptr, size));
  }
  HIP_RUNTIME_CHECK(hipMemset(ptr, 0, size));
  SymmMemObjPtr obj = RegisterSymmMemObj(ptr, size);
  if (!obj.IsValid()) {
    FreeDeviceTolerant(ptr, "rejected allocation");
    return obj;
  }
  objInfos[ptr].kind = ObjKind::Malloc;
  return obj;
}

SymmMemObjPtr SymmMemManager::ExtMallocWithFlags(size_t size, unsigned int flags) {
  void* ptr = nullptr;
  HIP_RUNTIME_CHECK(hipExtMallocWithFlags(&ptr, size, flags));
  HIP_RUNTIME_CHECK(hipMemset(ptr, 0, size));
  SymmMemObjPtr obj = RegisterSymmMemObj(ptr, size);
  if (!obj.IsValid()) {
    FreeDeviceTolerant(ptr, "rejected allocation");
    return obj;
  }
  objInfos[ptr].kind = ObjKind::Malloc;
  return obj;
}

// Collective: the memory is released only after every peer has closed its mapping of it.
void SymmMemManager::Free(void* localPtr) {
  DropPoolObj(localPtr);
  bootNet.Barrier();
  HIP_RUNTIME_CHECK(hipFree(localPtr));
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    SymmMemObj Registration                                    */
/* ---------------------------------------------------------------------------------------------- */

SymmMemObjPtr SymmMemManager::RegisterSymmMemObj(void* localPtr, size_t size, bool heap_begin,
                                                 bool rdmaRegister) {
  int worldSize = bootNet.GetWorldSize();
  int rank = bootNet.GetLocalRank();

  // Already registered on every PE as one registration, e.g. a shmem_malloc'd buffer: share the
  // object instead of mapping it again. The pool holds one peer set per pointer, so any other mix
  // of pooled PEs is rejected on all of them before anything is acquired.
  if (!heap_begin) {
    uint64_t key = 0;
    auto info = objInfos.find(localPtr);
    if (info != objInfos.end()) {
      key = memObjPool.at(localPtr).cpu->size >= size ? info->second.key : kKeyConflict;
    }
    std::vector<uint64_t> keys(worldSize);
    bootNet.Allgather(&key, keys.data(), sizeof(uint64_t));
    bool same = std::all_of(keys.begin(), keys.end(), [&](uint64_t k) { return k == keys[0]; });
    if (same && keys[0] != 0 && keys[0] != kKeyConflict) return memObjPool.at(localPtr);
    if (!same || keys[0] != 0) {
      MORI_APP_ERROR(
          "RegisterSymmMemObj {:p} ({} bytes): the PEs' pointers are pooled with different peers "
          "or a smaller size; deregister them first",
          localPtr, size);
      return SymmMemObjPtr{};
    }
  }

  SymmMemObj* cpuMemObj = new SymmMemObj();
  cpuMemObj->localPtr = localPtr;
  cpuMemObj->size = size;
  cpuMemObj->sdmaNumQueue = anvil::GetSdmaNumChannels();

  // Exchange pointers (RDMA virtual addresses)
  cpuMemObj->peerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  bootNet.Allgather(&localPtr, cpuMemObj->peerPtrs, sizeof(uintptr_t));
  // Before P2P peers' entries become local mappings.
  uint64_t key = RegKey(kTagRegistered, cpuMemObj->peerPtrs, worldSize);

  // P2P context: exchange ipc mem handles and open them for all same-node peers
  // p2pPeerPtrs layout:
  //   - [rank]: local pointer (self)
  //   - [same-node peers]: P2P pointers from hipIpcOpenMemHandle
  //   - [different-node peers]: 0
  cpuMemObj->p2pPeerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  cpuMemObj->p2pPeerPtrs[rank] = reinterpret_cast<uintptr_t>(localPtr);  // Set self pointer

  hipIpcMemHandle_t handle;
  HIP_RUNTIME_CHECK(hipIpcGetMemHandle(&handle, localPtr));
  cpuMemObj->ipcMemHandles =
      static_cast<hipIpcMemHandle_t*>(calloc(worldSize, sizeof(hipIpcMemHandle_t)));
  bootNet.Allgather(&handle, cpuMemObj->ipcMemHandles, sizeof(hipIpcMemHandle_t));

  // Open IPC handles for all same-node peers to establish P2P data path.
  // Skip same-process peers: hipIpcOpenMemHandle fails within the same process;
  // the peer's pointer is already valid and can be used directly.
  for (int i = 0; i < worldSize; i++) {
    if (!context.CanUseP2P(i)) continue;
    if (context.SameProcessP2P(i)) {
      // Direct pointer access — no IPC handle needed within the same process.
      // We must still enable peer access from our current device to the peer's
      // device, because hipIpcOpenMemHandle's lazy-enable path is skipped here.
      cpuMemObj->p2pPeerPtrs[i] = cpuMemObj->peerPtrs[i];
      hipPointerAttribute_t attr{};
      hipError_t attrErr =
          hipPointerGetAttributes(&attr, reinterpret_cast<const void*>(cpuMemObj->peerPtrs[i]));
      if (attrErr == hipSuccess && attr.device != hipInvalidDeviceId) {
        hipError_t peerErr = hipDeviceEnablePeerAccess(attr.device, 0);
        (void)hipGetLastError();
        if (peerErr != hipSuccess && peerErr != hipErrorPeerAccessAlreadyEnabled) {
          MORI_APP_WARN("hipDeviceEnablePeerAccess(peer={}) failed: {}", attr.device,
                        hipGetErrorString(peerErr));
        }
      } else {
        (void)hipGetLastError();
        MORI_APP_WARN("hipPointerGetAttributes failed for same-process peer {} ptr {:p}: {}", i,
                      reinterpret_cast<void*>(cpuMemObj->peerPtrs[i]), hipGetErrorString(attrErr));
      }
      continue;
    }
    HIP_RUNTIME_CHECK(hipIpcOpenMemHandle(reinterpret_cast<void**>(&cpuMemObj->p2pPeerPtrs[i]),
                                          cpuMemObj->ipcMemHandles[i],
                                          hipIpcMemLazyEnablePeerAccess));
  }

  // Update peerPtrs based on transport type:
  // - For RDMA transport: keep remote VA (already allgathered) in peerPtrs
  // - For P2P/SDMA transport: use P2P pointer from hipIpcOpenMemHandle
  // Note: p2pPeerPtrs always contains P2P pointers when available
  for (int i = 0; i < worldSize; i++) {
    if (i == rank) continue;
    if (context.GetTransportType(i) != TransportType::RDMA) {
      cpuMemObj->peerPtrs[i] = cpuMemObj->p2pPeerPtrs[i];
    }
  }

  // Rdma context: set lkey and exchange rkeys
  cpuMemObj->peerRkeys = static_cast<uint32_t*>(calloc(worldSize, sizeof(uint32_t)));
  cpuMemObj->peerRkeys[rank] = 0;
  RdmaDeviceContext* rdmaDeviceContext = context.GetRdmaDeviceContext();
  // Only register the symmetric buffer as an RDMA MR if at least one peer is
  // actually reachable via RDMA. Otherwise (e.g. single-node 2-GPU runs that
  // use only P2P/SDMA) ibv_reg_mr can still fail -- typically EINVAL on large
  // heaps when the host's memlock/IB stack rejects the registration -- and
  // bring down init even though no RDMA traffic will ever flow.
  bool anyRdmaPeer = false;
  for (int i = 0; i < worldSize; i++) {
    if (i == rank) continue;
    if (context.GetTransportType(i) == TransportType::RDMA) {
      anyRdmaPeer = true;
      break;
    }
  }
  if (context.IsProxyEnabled() && rdmaDeviceContext && anyRdmaPeer && rdmaRegister) {
    if (heap_begin) {
      application::RdmaMemoryRegion mr =
          rdmaDeviceContext->RegisterRdmaMemoryRegionAuto(localPtr, size);
      cpuMemObj->lkey = mr.lkey;
      cpuMemObj->peerRkeys[rank] = mr.rkey;
      bootNet.Allgather(&cpuMemObj->peerRkeys[rank], cpuMemObj->peerRkeys, sizeof(uint32_t));
      heapLkey_ = mr.lkey;
      heapRkeys_.assign(cpuMemObj->peerRkeys, cpuMemObj->peerRkeys + worldSize);
      heapAddr_ = reinterpret_cast<uintptr_t>(localPtr);
      heapBytes_ = size;

      const auto& allCtxs = context.GetAllRdmaDeviceContexts();
      int numNics = static_cast<int>(allCtxs.size());
      if (numNics > 1) {
        perNicLkeys.resize(numNics, 0);
        perNicPeerRkeys.resize(numNics);
        for (int n = 0; n < numNics; n++) {
          bootNet.Barrier();
          perNicPeerRkeys[n].resize(worldSize, 0);
          if (allCtxs[n]) {
            auto mr2 = allCtxs[n]->RegisterRdmaMemoryRegionAuto(localPtr, size);
            perNicLkeys[n] = mr2.lkey;
            perNicPeerRkeys[n][rank] = mr2.rkey;
          }
          bootNet.Allgather(&perNicPeerRkeys[n][rank], perNicPeerRkeys[n].data(), sizeof(uint32_t));
        }
      }
    } else {
      uintptr_t addr = reinterpret_cast<uintptr_t>(localPtr);
      bool inHeap = heapBytes_ != 0 && addr >= heapAddr_ && addr + size <= heapAddr_ + heapBytes_;
      if (inHeap) {
        cpuMemObj->lkey = heapLkey_;
        cpuMemObj->peerRkeys[rank] = heapRkeys_[rank];
      } else {
        // Memory outside the static heap needs its own region; over several NICs the proxy
        // replaces the keys with the heap's per-NIC ones, so only one NIC can reach it.
        if (context.GetAllRdmaDeviceContexts().size() > 1) {
          MORI_APP_WARN(
              "host proxy: buffer {:p} is outside the static heap, which is the only memory the "
              "proxy reaches over several NICs",
              localPtr);
        }
        application::RdmaMemoryRegion mr =
            rdmaDeviceContext->RegisterRdmaMemoryRegionAuto(localPtr, size);
        cpuMemObj->lkey = mr.lkey;
        cpuMemObj->peerRkeys[rank] = mr.rkey;
      }
      bootNet.Allgather(&cpuMemObj->peerRkeys[rank], cpuMemObj->peerRkeys, sizeof(uint32_t));
    }
  } else {
    // Native path — main's original code
    // SDMA/P2P-only transits pass rdmaRegister=false to skip ibv_reg_mr (the
    // buffer is never an RDMA src/dst). This dodges the ionic single-MR limit
    // (ibv_reg_mr fails at >=~2 GiB) for the hierarchical AllGather's intra
    // node-block. The rkey stays 0 and the Allgather below still runs, so the
    // collective register stays in lockstep.
    if (rdmaDeviceContext && anyRdmaPeer && rdmaRegister) {
      application::RdmaMemoryRegion mr =
          rdmaDeviceContext->RegisterRdmaMemoryRegionAuto(localPtr, size);
      cpuMemObj->lkey = mr.lkey;
      cpuMemObj->peerRkeys[rank] = mr.rkey;
    }
    bootNet.Allgather(&cpuMemObj->peerRkeys[rank], cpuMemObj->peerRkeys, sizeof(uint32_t));
  }

  // Copy memory object to GPU memory, we need to access it from GPU directly
  SymmMemObj* gpuMemObj;
  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj, sizeof(SymmMemObj)));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj, cpuMemObj, sizeof(SymmMemObj), hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerPtrs, cpuMemObj->peerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->p2pPeerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->p2pPeerPtrs, cpuMemObj->p2pPeerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerRkeys, sizeof(uint32_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerRkeys, cpuMemObj->peerRkeys,
                              sizeof(uint32_t) * worldSize, hipMemcpyHostToDevice));

  SetupSdmaResources(cpuMemObj, gpuMemObj);
  SymmMemObjPtr result{cpuMemObj, gpuMemObj};
  if (heap_begin) return result;
  return AddToPool(localPtr, result, ObjKind::Registered, key);
}

// SDMA queues and completion signals toward same-host SDMA peers, owned by this object.
void SymmMemManager::SetupSdmaResources(SymmMemObj* cpuMemObj, SymmMemObj* gpuMemObj) {
  int worldSize = bootNet.GetWorldSize();
  int rank = bootNet.GetLocalRank();
  // SDMA peers (same-host). The anvil queue key is each GPU's host-global KFD
  // node id (exchanged in Context), while the device-handle array is addressed
  // by GLOBAL pe in the kernels (deviceHandles_d + pe * numQueues). Keep the two
  // separate: KFD node ids stay correct under multi-node / sliced
  // HIP_VISIBLE_DEVICES runs, where HIP ordinals diverge from topology.
  std::vector<int> sdmaPeers;  // global pe
  for (int i = 0; i < worldSize; i++) {
    if (context.GetTransportType(i) != TransportType::SDMA) continue;
    sdmaPeers.push_back(i);
  }
  if (!sdmaPeers.empty()) {
    int srcNode = context.LocalKfdNode();                // KFD node id of self
    int numOfQueuesPerDevice = gpuMemObj->sdmaNumQueue;  // all sdma queues are inited
    // Allocate based on worldSize because indexing uses pe * numQ where pe ranges
    // 0..worldSize-1. Using sdmaPeers.size causes buffer overflow.
    size_t numDevices = static_cast<size_t>(worldSize);
    HIP_RUNTIME_CHECK(
        hipMalloc(&gpuMemObj->deviceHandles_d,
                  numDevices * numOfQueuesPerDevice * sizeof(anvil::SdmaQueueDeviceHandle*)));
    HIP_RUNTIME_CHECK(
        hipMemset(gpuMemObj->deviceHandles_d, 0,
                  numDevices * numOfQueuesPerDevice * sizeof(anvil::SdmaQueueDeviceHandle*)));

    for (int dstPe : sdmaPeers) {
      int dstNode = context.KfdNodeId(dstPe);  // KFD node id -> anvil queue key
      for (size_t q = 0; q < numOfQueuesPerDevice; q++) {
        auto* queue = anvil::anvil.getSdmaQueue(srcNode, dstNode, q);
        if (queue == nullptr) {
          MORI_APP_ERROR("SDMA queue missing for node pair {} -> {}: idx={}", srcNode, dstNode, q);
          continue;
        }
        auto* handle = queue->deviceHandle();
        HIP_RUNTIME_CHECK(hipMemcpy(&gpuMemObj->deviceHandles_d[dstPe * numOfQueuesPerDevice + q],
                                    &handle, sizeof(handle), hipMemcpyHostToDevice));
      }
    }

    size_t signalArraySize = sizeof(HSAuint64) * numDevices * numOfQueuesPerDevice;
    HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->signalPtrs, signalArraySize));
    HIP_RUNTIME_CHECK(hipMemset(gpuMemObj->signalPtrs, 0, signalArraySize));
    HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->expectSignalsPtr, signalArraySize));
    HIP_RUNTIME_CHECK(hipMemset(gpuMemObj->expectSignalsPtr, 0, signalArraySize));

    // Exchange signal memory via IPC so each PE can write to remote PE's signalPtrs.
    // Also allgather raw pointers for same-process peers (SPMT) where IPC fails.
    hipIpcMemHandle_t signalHandle;
    HIP_RUNTIME_CHECK(hipIpcGetMemHandle(&signalHandle, gpuMemObj->signalPtrs));

    auto* signalHandles =
        static_cast<hipIpcMemHandle_t*>(calloc(worldSize, sizeof(hipIpcMemHandle_t)));
    bootNet.Allgather(&signalHandle, signalHandles, sizeof(hipIpcMemHandle_t));

    HSAuint64* mySignalPtr = gpuMemObj->signalPtrs;
    auto* rawSignalPtrs = static_cast<HSAuint64**>(calloc(worldSize, sizeof(HSAuint64*)));
    bootNet.Allgather(&mySignalPtr, rawSignalPtrs, sizeof(HSAuint64*));

    auto* peerSignalPtrsHost = static_cast<HSAuint64**>(calloc(worldSize, sizeof(HSAuint64*)));
    peerSignalPtrsHost[rank] = gpuMemObj->signalPtrs;
    for (int i = 0; i < worldSize; i++) {
      if (context.GetTransportType(i) != TransportType::SDMA) continue;
      if (i == rank) continue;
      if (context.SameProcessP2P(i)) {
        peerSignalPtrsHost[i] = rawSignalPtrs[i];
        hipPointerAttribute_t attr{};
        hipError_t attrErr = hipPointerGetAttributes(&attr, rawSignalPtrs[i]);
        if (attrErr == hipSuccess && attr.device != hipInvalidDeviceId) {
          hipError_t peerErr = hipDeviceEnablePeerAccess(attr.device, 0);
          (void)hipGetLastError();
          if (peerErr != hipSuccess && peerErr != hipErrorPeerAccessAlreadyEnabled) {
            MORI_APP_WARN("hipDeviceEnablePeerAccess(peer={}) failed for SDMA signal: {}",
                          attr.device, hipGetErrorString(peerErr));
          }
        } else {
          (void)hipGetLastError();
          MORI_APP_WARN(
              "hipPointerGetAttributes failed for same-process SDMA signal peer {} ptr {:p}: {}", i,
              reinterpret_cast<void*>(rawSignalPtrs[i]), hipGetErrorString(attrErr));
        }
        continue;
      }
      void* mappedPtr = nullptr;
      HIP_RUNTIME_CHECK(
          hipIpcOpenMemHandle(&mappedPtr, signalHandles[i], hipIpcMemLazyEnablePeerAccess));
      peerSignalPtrsHost[i] = reinterpret_cast<HSAuint64*>(mappedPtr);
    }
    // No exchange follows these opens: without the barrier a PE could free its signal memory
    // (e.g. shmem_free right after shmem_malloc) while a peer still waits to import it.
    bootNet.Barrier();
    free(rawSignalPtrs);

    HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerSignalPtrs, sizeof(HSAuint64*) * worldSize));
    HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerSignalPtrs, peerSignalPtrsHost,
                                sizeof(HSAuint64*) * worldSize, hipMemcpyHostToDevice));
    cpuMemObj->peerSignalPtrsHost = peerSignalPtrsHost;
    free(signalHandles);
  }
}

SymmMemObjPtr SymmMemManager::AddToPool(void* localPtr, SymmMemObjPtr obj, ObjKind kind,
                                        uint64_t key) {
  memObjPool[localPtr] = obj;
  objInfos[localPtr] = {kind, key};
  return obj;
}

void SymmMemManager::DropPoolObj(void* localPtr) {
  auto it = memObjPool.find(localPtr);
  if (it == memObjPool.end()) return;
  ReleaseSymmMemObj(localPtr, it->second);
  memObjPool.erase(it);
  objInfos.erase(localPtr);
}

// Registrations are not counted: callers register on every use, and a buffer freed after one
// deregistration may come back at the same address.
void SymmMemManager::DeregisterSymmMemObj(void* localPtr) {
  auto it = objInfos.find(localPtr);
  if (it != objInfos.end() && it->second.kind == ObjKind::Registered) DropPoolObj(localPtr);
}

void SymmMemManager::DeregisterHeapObj(SymmMemObjPtr heapObj) {
  if (!heapObj.IsValid()) return;
  // In proxy mode the heap is also registered on every NIC.
  for (const auto& nicCtx : context.GetAllRdmaDeviceContexts()) {
    if (nicCtx) nicCtx->DeregisterRdmaMemoryRegion(heapObj.cpu->localPtr);
  }
  ReleaseSymmMemObj(heapObj.cpu->localPtr, heapObj);
}

// Closes the IPC mappings of the peers' SDMA signals; the device arrays go with FreeGpuMemObj.
void SymmMemManager::CloseSdmaPeerSignals(SymmMemObj* cpuMemObj) {
  int rank = bootNet.GetLocalRank();
  int worldSize = bootNet.GetWorldSize();
  if (cpuMemObj->peerSignalPtrsHost) {
    for (int i = 0; i < worldSize; i++) {
      if (context.GetTransportType(i) != TransportType::SDMA) continue;
      if (i == rank) continue;
      if (context.SameProcessP2P(i)) continue;
      if (cpuMemObj->peerSignalPtrsHost[i] != nullptr) {
        hipError_t closeErr =
            hipIpcCloseMemHandle(reinterpret_cast<void*>(cpuMemObj->peerSignalPtrsHost[i]));
        if (closeErr != hipSuccess) {
          MORI_APP_WARN("hipIpcCloseMemHandle failed for SDMA signal peer {}: {}", i,
                        hipGetErrorString(closeErr));
          (void)hipGetLastError();
        }
      }
    }
    free(cpuMemObj->peerSignalPtrsHost);
  }
  cpuMemObj->peerSignalPtrsHost = nullptr;
}

// Undoes RegisterSymmMemObj for one object: RDMA registration, IPC mappings, SDMA resources and
// metadata. The memory itself stays with its owner.
void SymmMemManager::ReleaseSymmMemObj(void* localPtr, SymmMemObjPtr memObjPtr) {
  RdmaDeviceContext* rdmaDeviceContext = context.GetRdmaDeviceContext();
  if (rdmaDeviceContext) rdmaDeviceContext->DeregisterRdmaMemoryRegion(localPtr);

  // Close IPC handles for peers that had P2P connection.
  // Skip same-process peers: their p2pPeerPtrs are direct VA pointers, not
  // IPC-mapped, so hipIpcCloseMemHandle would fail.
  int rank = bootNet.GetLocalRank();
  int worldSize = bootNet.GetWorldSize();
  for (int i = 0; i < worldSize; i++) {
    if (!context.CanUseP2P(i)) continue;
    if (context.SameProcessP2P(i)) continue;
    if (memObjPtr.cpu->p2pPeerPtrs && memObjPtr.cpu->p2pPeerPtrs[i] != 0) {
      void* peerPtr = reinterpret_cast<void*>(memObjPtr.cpu->p2pPeerPtrs[i]);
      hipError_t closeErr = hipIpcCloseMemHandle(peerPtr);
      if (closeErr != hipSuccess) {
        MORI_APP_WARN("hipIpcCloseMemHandle failed for peer {} ptr {:p}: {}", i, peerPtr,
                      hipGetErrorString(closeErr));
        (void)hipGetLastError();  // tolerated: do not hand it to the caller's next HIP call
      } else {
        memObjPtr.cpu->p2pPeerPtrs[i] = 0;
      }
    }
  }

  CloseSdmaPeerSignals(memObjPtr.cpu);
  FreeCpuMemObj(memObjPtr.cpu);
  FreeGpuMemObj(memObjPtr.gpu, /*withSdma=*/true);
}

SymmMemObjPtr SymmMemManager::RegisterStaticHeapSubRegion(void* localPtr, size_t size,
                                                          SymmMemObjPtr* heapObj) {
  int worldSize = bootNet.GetWorldSize();
  int rank = bootNet.GetLocalRank();

  SymmMemObj* cpuMemObj = new SymmMemObj();
  cpuMemObj->localPtr = localPtr;
  cpuMemObj->size = size;

  // Calculate offset from heap base
  uintptr_t heapBase = reinterpret_cast<uintptr_t>(heapObj->cpu->localPtr);
  uintptr_t localAddr = reinterpret_cast<uintptr_t>(localPtr);
  size_t offset = localAddr - heapBase;

  cpuMemObj->peerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  for (int i = 0; i < worldSize; i++) {
    cpuMemObj->peerPtrs[i] = heapObj->cpu->peerPtrs[i] + offset;
  }

  // Zero for peers the heap has no P2P mapping of (other nodes).
  cpuMemObj->p2pPeerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  for (int i = 0; i < worldSize; i++) {
    if (heapObj->cpu->p2pPeerPtrs[i] != 0)
      cpuMemObj->p2pPeerPtrs[i] = heapObj->cpu->p2pPeerPtrs[i] + offset;
  }

  cpuMemObj->ipcMemHandles =
      static_cast<hipIpcMemHandle_t*>(calloc(worldSize, sizeof(hipIpcMemHandle_t)));
  memcpy(cpuMemObj->ipcMemHandles, heapObj->cpu->ipcMemHandles,
         sizeof(hipIpcMemHandle_t) * worldSize);

  cpuMemObj->peerRkeys = static_cast<uint32_t*>(calloc(worldSize, sizeof(uint32_t)));
  memcpy(cpuMemObj->peerRkeys, heapObj->cpu->peerRkeys, sizeof(uint32_t) * worldSize);
  cpuMemObj->lkey = heapObj->cpu->lkey;
  cpuMemObj->sdmaNumQueue = heapObj->cpu->sdmaNumQueue;

  SymmMemObj* gpuMemObj;
  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj, sizeof(SymmMemObj)));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj, cpuMemObj, sizeof(SymmMemObj), hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerPtrs, cpuMemObj->peerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->p2pPeerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->p2pPeerPtrs, cpuMemObj->p2pPeerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerRkeys, sizeof(uint32_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerRkeys, cpuMemObj->peerRkeys,
                              sizeof(uint32_t) * worldSize, hipMemcpyHostToDevice));

  // Copy SDMA resources from heap object (shared across all heap allocations)
  if (heapObj->gpu->deviceHandles_d != nullptr) {
    std::vector<int> dstDeviceIds;
    for (int i = 0; i < worldSize; i++) {
      if (context.GetTransportType(i) != TransportType::SDMA) continue;
      dstDeviceIds.push_back(i);  // only the count is used below
    }

    if (dstDeviceIds.size() != 0) {
      int numOfQueuesPerDevice = cpuMemObj->sdmaNumQueue;
      gpuMemObj->deviceHandles_d = heapObj->gpu->deviceHandles_d;
      gpuMemObj->signalPtrs = heapObj->gpu->signalPtrs;
      gpuMemObj->expectSignalsPtr = heapObj->gpu->expectSignalsPtr;
      gpuMemObj->peerSignalPtrs = heapObj->gpu->peerSignalPtrs;
    }
  }

  return AddToPool(localPtr, SymmMemObjPtr{cpuMemObj, gpuMemObj}, ObjKind::StaticHeapSubRegion,
                   RegKey(kTagStaticHeap, &offset, 1));
}

void SymmMemManager::DeregisterStaticHeapSubRegion(void* localPtr) {
  auto it = memObjPool.find(localPtr);
  if (it == memObjPool.end()) return;
  // RDMA region, IPC mappings and SDMA resources belong to the heap object.
  FreeCpuMemObj(it->second.cpu);
  FreeGpuMemObj(it->second.gpu, /*withSdma=*/false);
  memObjPool.erase(it);
  objInfos.erase(localPtr);
}

void SymmMemManager::VMMDeregisterSymmMemObj(void* localPtr) {
  auto it = memObjPool.find(localPtr);
  if (it == memObjPool.end()) return;
  // RDMA keys and IPC mappings belong to the VMM heap object.
  FreeCpuMemObj(it->second.cpu);
  FreeGpuMemObj(it->second.gpu, /*withSdma=*/false);
  memObjPool.erase(it);
  objInfos.erase(localPtr);
}

SymmMemObjPtr SymmMemManager::Get(void* localPtr) const {
  if (memObjPool.find(localPtr) == memObjPool.end()) return SymmMemObjPtr{};
  return memObjPool.at(localPtr);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM Heap Support Check                                     */
/* ---------------------------------------------------------------------------------------------- */

bool SymmMemManager::IsVMMSupported() const {
  int currentDev = 0;
  if (hipGetDevice(&currentDev) != hipSuccess) {
    return false;
  }

  int vmm = 0;
  return (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported,
                                currentDev) == hipSuccess &&
          vmm != 0);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                VMM Heap Initialization Helpers                                */
/* ---------------------------------------------------------------------------------------------- */

// A PE keeps one fd per local chunk, the runtime may keep one per imported peer chunk, and mapping
// an allocation briefly holds one per peer chunk not yet imported; containers often start with a
// soft limit of 1024.
static void RaiseOpenFileLimit(size_t chunkFds) {
  rlim_t want = static_cast<rlim_t>(chunkFds) + 1024;
  rlimit lim{};
  if (getrlimit(RLIMIT_NOFILE, &lim) != 0 || lim.rlim_cur >= want) return;
  rlim_t old = lim.rlim_cur;
  lim.rlim_cur = std::min(want, lim.rlim_max);
  if (setrlimit(RLIMIT_NOFILE, &lim) != 0) lim.rlim_cur = old;
  if (lim.rlim_cur < want) {
    MORI_APP_WARN("VMM heap: open file limit {} is below the {} a full heap needs; raise ulimit -n",
                  lim.rlim_cur, want);
  } else {
    MORI_APP_INFO("VMM heap: open file limit raised from {} to {}", old, lim.rlim_cur);
  }
}

// Whether this process can open n more fds under its soft limit.
static bool CanOpenFds(size_t n) {
  rlimit lim{};
  if (getrlimit(RLIMIT_NOFILE, &lim) != 0 || lim.rlim_cur == RLIM_INFINITY) return true;
  size_t open = 0;
  if (DIR* dir = opendir("/proc/self/fd")) {
    while (readdir(dir) != nullptr) open++;
    closedir(dir);
  }
  return open + n + 64 <= lim.rlim_cur;
}

// Step 1: Determine the chunk size. Device code finds a chunk with a shift, so it is a power of
// two; it is also a multiple of the HIP allocation granularity and at least the default minimum.
size_t SymmMemManager::DetermineVMMChunkSize(size_t userChunkSize, HeapType heapType) {
  int currentDev = 0;
  size_t recommended = 0;
  vmmMinChunkSize = 4 * 1024;
  if (hipGetDevice(&currentDev) == hipSuccess) {
    hipMemAllocationProp allocProp = ConfigureAllocationProp(heapType, currentDev);
    size_t minGranularity = 0;
    if (hipMemGetAllocationGranularity(&minGranularity, &allocProp,
                                       hipMemAllocationGranularityMinimum) == hipSuccess &&
        minGranularity > 0) {
      vmmMinChunkSize = minGranularity;
    }
    if (hipMemGetAllocationGranularity(&recommended, &allocProp,
                                       hipMemAllocationGranularityRecommended) != hipSuccess) {
      recommended = 0;
    }
  }
  size_t chunkSize = userChunkSize != 0 ? userChunkSize : recommended;
  chunkSize = std::max({chunkSize, vmmMinChunkSize, shmem::DEFAULT_VMM_MIN_CHUNK_SIZE});
  size_t pow2 = size_t{1} << (63 - __builtin_clzll(chunkSize));
  if (pow2 < chunkSize) pow2 <<= 1;
  if (userChunkSize != 0 && pow2 != userChunkSize) {
    MORI_APP_WARN("VMM chunk size {} rounded to {} (a power of two, at least {})", userChunkSize,
                  pow2, std::max(vmmMinChunkSize, shmem::DEFAULT_VMM_MIN_CHUNK_SIZE));
  }
  return pow2;
}

// Step 2: Calculate total virtual address space size
size_t SymmMemManager::CalculateTotalVirtualSize(size_t perPeerSize, int worldSize) {
  vmmPerPeerSize = perPeerSize;
  size_t p2pPeCount = 0;

  for (int pe = 0; pe < worldSize; ++pe) {
    if (context.CanUseP2P(pe)) {
      p2pPeCount++;
    }
  }

  // Allocate virtual space for self and all same-node peers (P2P capable)
  // This is independent of transport type selection
  size_t totalSize = vmmPerPeerSize * (p2pPeCount + 1);

  MORI_APP_TRACE("VMM Heap: world={} p2pPeers={} totalVA={}", worldSize, p2pPeCount, totalSize);
  return totalSize;
}

// Step 3: Reserve virtual address space
bool SymmMemManager::ReserveVirtualAddressSpace(size_t totalSize, size_t chunkSize) {
  hipError_t result = hipMemAddressReserve(&vmmVirtualBasePtr, totalSize, chunkSize, nullptr, 0);
  if (result != hipSuccess) {
    MORI_APP_ERROR("VMM Init failed: hipMemAddressReserve size={} align={} err={}", totalSize,
                   chunkSize, result);
    return false;
  }

  // Verify alignment
  if (reinterpret_cast<uintptr_t>(vmmVirtualBasePtr) % chunkSize != 0) {
    MORI_APP_WARN("VMM Init: vmmVirtualBasePtr {:p} is NOT aligned to chunkSize={}",
                  vmmVirtualBasePtr, chunkSize);
  }

  int myPe = bootNet.GetLocalRank();
  MORI_APP_TRACE("VMM Init: rank={} vmmVirtualBasePtr={:p} (aligned to {} bytes)", myPe,
                 vmmVirtualBasePtr, chunkSize);
  return true;
}

// Step 4: Setup peer base pointers for each PE
void SymmMemManager::SetupPeerBasePointers(int worldSize, int myPe) {
  vmmPeerBasePtrs.resize(worldSize);

  size_t virtualOffset = 0;
  for (int i = 0; i < worldSize; ++i) {
    int pe = (myPe + i) % worldSize;

    // Allocate virtual address space for self and same-node peers (P2P capable)
    // Note: This is independent of transport type - we maintain P2P pointers
    // even when using RDMA transport
    if (pe == myPe || context.CanUseP2P(pe)) {
      vmmPeerBasePtrs[pe] =
          static_cast<void*>(static_cast<char*>(vmmVirtualBasePtr) + virtualOffset);
      virtualOffset += vmmPerPeerSize;
    } else {
      vmmPeerBasePtrs[pe] = nullptr;
    }
  }
}

// Step 5: Initialize chunk tracking structures
void SymmMemManager::InitializeChunkTracking() {
  vmmChunks.resize(vmmMaxChunks);

  int worldSize = bootNet.GetWorldSize();
  for (size_t i = 0; i < vmmMaxChunks; ++i) {
    vmmChunks[i].peerRkeys.resize(worldSize, 0);
  }
}

// Step 6: Create SymmMemObj for VMM heap
SymmMemObjPtr SymmMemManager::CreateVMMHeapObject(size_t virtualSize, int worldSize, int myPe) {
  SymmMemObj* cpuHeapObj = new SymmMemObj();
  cpuHeapObj->localPtr = vmmVirtualBasePtr;
  cpuHeapObj->size = virtualSize;
  cpuHeapObj->sdmaNumQueue = anvil::GetSdmaNumChannels();

  // Exchange virtual base pointers among all PEs
  cpuHeapObj->peerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  bootNet.Allgather(&vmmVirtualBasePtr, cpuHeapObj->peerPtrs, sizeof(uintptr_t));

  // Setup P2P peer pointers (vmmPeerBasePtrs) and update peerPtrs for non-RDMA transports
  cpuHeapObj->p2pPeerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  for (int pe = 0; pe < worldSize; ++pe) {
    if (vmmPeerBasePtrs[pe] != nullptr) {
      cpuHeapObj->p2pPeerPtrs[pe] = reinterpret_cast<uintptr_t>(vmmPeerBasePtrs[pe]);
      // For P2P transports, use local vmmPeerBasePtrs; for RDMA, keep remote VA
      if (context.GetTransportType(pe) != TransportType::RDMA) {
        cpuHeapObj->peerPtrs[pe] = cpuHeapObj->p2pPeerPtrs[pe];
      }
    }
  }

  // VMM doesn't need IPC handles - access is managed through hipMemSetAccess
  cpuHeapObj->ipcMemHandles =
      static_cast<hipIpcMemHandle_t*>(calloc(worldSize, sizeof(hipIpcMemHandle_t)));

  // Initialize VMMChunkKey arrays (nvshmem-style: key + next_addr per chunk)
  uintptr_t heapBase = reinterpret_cast<uintptr_t>(vmmVirtualBasePtr);

  cpuHeapObj->vmmLkeyInfo = static_cast<VMMChunkKey*>(calloc(vmmMaxChunks, sizeof(VMMChunkKey)));
  cpuHeapObj->vmmRkeyInfo =
      static_cast<VMMChunkKey*>(calloc(worldSize * vmmMaxChunks, sizeof(VMMChunkKey)));

  // Initialize VMMChunkKey arrays with next_addr values
  for (size_t i = 0; i < vmmMaxChunks; ++i) {
    uintptr_t chunkEnd = heapBase + (i + 1) * vmmChunkSize;
    uintptr_t heapEnd = heapBase + virtualSize;
    cpuHeapObj->vmmLkeyInfo[i].next_addr = (chunkEnd < heapEnd) ? chunkEnd : heapEnd;
    cpuHeapObj->vmmLkeyInfo[i].key = 0;  // Will be set when chunk is allocated

    // Initialize rkey info for all PEs
    for (int pe = 0; pe < worldSize; ++pe) {
      cpuHeapObj->vmmRkeyInfo[i * worldSize + pe].next_addr = cpuHeapObj->vmmLkeyInfo[i].next_addr;
      cpuHeapObj->vmmRkeyInfo[i * worldSize + pe].key = 0;  // Will be set when chunk is allocated
    }
  }

  cpuHeapObj->vmmNumChunks = vmmMaxChunks;
  cpuHeapObj->worldSize = worldSize;

  // Keep lkey and peerRkeys as nullptr for VMM heap to distinguish from static heap
  cpuHeapObj->lkey = 0;
  cpuHeapObj->peerRkeys = nullptr;

  // Copy heap object to GPU memory
  SymmMemObj* gpuHeapObj;
  HIP_RUNTIME_CHECK(hipMalloc(&gpuHeapObj, sizeof(SymmMemObj)));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuHeapObj, cpuHeapObj, sizeof(SymmMemObj), hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuHeapObj->peerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuHeapObj->peerPtrs, cpuHeapObj->peerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuHeapObj->p2pPeerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuHeapObj->p2pPeerPtrs, cpuHeapObj->p2pPeerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  // Allocate and copy VMM-specific RDMA key info to GPU
  HIP_RUNTIME_CHECK(hipMalloc(&gpuHeapObj->vmmLkeyInfo, sizeof(VMMChunkKey) * vmmMaxChunks));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuHeapObj->vmmLkeyInfo, cpuHeapObj->vmmLkeyInfo,
                              sizeof(VMMChunkKey) * vmmMaxChunks, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(
      hipMalloc(&gpuHeapObj->vmmRkeyInfo, sizeof(VMMChunkKey) * worldSize * vmmMaxChunks));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuHeapObj->vmmRkeyInfo, cpuHeapObj->vmmRkeyInfo,
                              sizeof(VMMChunkKey) * worldSize * vmmMaxChunks,
                              hipMemcpyHostToDevice));

  gpuHeapObj->vmmNumChunks = vmmMaxChunks;
  gpuHeapObj->worldSize = worldSize;

  // Set lkey and peerRkeys to 0/nullptr for VMM heap
  gpuHeapObj->lkey = 0;
  gpuHeapObj->peerRkeys = nullptr;

  // Heap allocations share the heap's SDMA queues and signals, as static heap sub-regions do.
  SetupSdmaResources(cpuHeapObj, gpuHeapObj);

  return SymmMemObjPtr{cpuHeapObj, gpuHeapObj};
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM Heap Initialization                                    */
/* ---------------------------------------------------------------------------------------------- */

bool SymmMemManager::InitializeVMMHeap(size_t virtualSize, size_t chunkSize, HeapType heapType) {
  std::lock_guard<std::mutex> lock(vmmLock);

  if (vmmInitialized) {
    return true;  // Already initialized
  }

  int worldSize = bootNet.GetWorldSize();
  int myPe = bootNet.GetLocalRank();

  // Step 1: Determine optimal chunk size; the heap is a whole number of chunks
  chunkSize = DetermineVMMChunkSize(chunkSize, heapType);
  virtualSize = (virtualSize + chunkSize - 1) / chunkSize * chunkSize;
  vmmChunkSize = chunkSize;
  vmmVirtualSize = virtualSize;
  vmmMaxChunks = virtualSize / chunkSize;

  MORI_APP_TRACE("VMM Heap Init: vSize={} chunkSize={} maxChunks={} world={}", vmmVirtualSize,
                 vmmChunkSize, vmmMaxChunks, worldSize);

  // Step 2: Calculate total virtual address space size
  size_t totalVirtualSize = CalculateTotalVirtualSize(virtualSize, worldSize);

  // Step 3: Reserve virtual address space
  if (!ReserveVirtualAddressSpace(totalVirtualSize, chunkSize)) {
    return false;
  }
  vmmReservedSize = totalVirtualSize;
  RaiseOpenFileLimit(totalVirtualSize / chunkSize);

  // Step 4: Setup peer base pointers
  SetupPeerBasePointers(worldSize, myPe);

  // Step 5: Initialize chunk tracking
  InitializeChunkTracking();

  // Step 6: Create VMM heap object
  vmmHeapObj = CreateVMMHeapObject(virtualSize, worldSize, myPe);

  vmmInitialized = true;
  return true;
}

/*                                    VMM Heap Finalization                                      */
/* ---------------------------------------------------------------------------------------------- */

void SymmMemManager::FinalizeVMMHeap() {
  std::lock_guard<std::mutex> lock(vmmLock);

  if (!vmmInitialized) {
    return;
  }

  int rank = bootNet.GetLocalRank();

  // Deregister per-chunk RDMA registrations and clean up resources
  RdmaDeviceContext* rdmaDeviceContext = context.GetRdmaDeviceContext();
  if (rdmaDeviceContext) {
    for (size_t i = 0; i < vmmMaxChunks; ++i) {
      if (vmmChunks[i].isAllocated && vmmChunks[i].rdmaRegistered) {
        void* chunkPtr =
            static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[rank]) + i * vmmChunkSize);
        rdmaDeviceContext->DeregisterRdmaMemoryRegion(chunkPtr);
        MORI_APP_TRACE("FinalizeVMMHeap: Deregistered RDMA for chunk {} at {:p}", i, chunkPtr);
      }
    }
  }

  // Step 1: First unmap all peer virtual address spaces (imported chunks)
  // This must be done before unmapping local chunks and before releasing imported handles
  int worldSize = bootNet.GetWorldSize();
  for (int pe = 0; pe < worldSize; ++pe) {
    if (pe == rank) continue;  // Skip self

    // Only process same-node peers that have P2P mappings
    if (context.CanUseP2P(pe) && vmmPeerBasePtrs[pe] != nullptr) {
      for (size_t i = 0; i < vmmMaxChunks; ++i) {
        if (vmmChunks[i].mappedPeers.count(pe) > 0) {
          void* peerChunkPtr =
              static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[pe]) + i * vmmChunkSize);

          hipError_t result = hipMemUnmap(peerChunkPtr, vmmChunkSize);
          if (result != hipSuccess) {
            MORI_APP_WARN("FinalizeVMMHeap: Failed to unmap peer chunk {} from PE {}, err={}", i,
                          pe, result);
          } else {
            MORI_APP_TRACE("FinalizeVMMHeap: Unmapped chunk {} from PE {} at {:p}", i, pe,
                           peerChunkPtr);
          }
        }
      }
    }
  }

  // Step 2: Free all allocated chunks in local PE's virtual address space
  std::vector<hipMemGenericAllocationHandle_t> toRelease;
  for (size_t i = 0; i < vmmMaxChunks; ++i) {
    if (vmmChunks[i].isAllocated) {
      void* chunkPtr =
          static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[rank]) + i * vmmChunkSize);

      // Release all imported handles from P2P peers
      for (auto& pair : vmmChunks[i].importedHandles) {
        HIP_RUNTIME_CHECK(hipMemRelease(pair.second));
        MORI_APP_TRACE("FinalizeVMMHeap: Released imported handle from PE {} for chunk {}",
                       pair.first, i);
      }
      vmmChunks[i].importedHandles.clear();

      // All chunks use granularity size (vmmChunkSize)
      HIP_RUNTIME_CHECK(hipMemUnmap(chunkPtr, vmmChunkSize));
      toRelease.push_back(vmmChunks[i].handle);
      vmmChunks[i].isAllocated = false;
    }
  }
  // The unmaps waited for every device with access; write back the L2 while the pages are ours.
  FlushL2BeforeRelease(toRelease);
  for (auto handle : toRelease) HIP_RUNTIME_CHECK(hipMemRelease(handle));
  for (auto& chunk : vmmChunks) CloseExportedFd(chunk);

  // Step 3: Synchronize GPU to ensure all operations are complete
  hipError_t syncResult = hipDeviceSynchronize();
  if (syncResult != hipSuccess) {
    MORI_APP_WARN("FinalizeVMMHeap: hipDeviceSynchronize failed: {}", syncResult);
  }

  // Step 4: Free the reservation: this PE's heap and its same-node peers' (not worldSize heaps)
  if (vmmVirtualBasePtr) {
    MORI_APP_TRACE("FinalizeVMMHeap: Freeing virtual address space at {:p}, size={} bytes",
                   vmmVirtualBasePtr, vmmReservedSize);
    HIP_RUNTIME_CHECK(hipMemAddressFree(vmmVirtualBasePtr, vmmReservedSize));
    vmmVirtualBasePtr = nullptr;
    vmmReservedSize = 0;
  }

  // Step 5: Clean up VMM heap object: its arrays, SDMA resources and chunk key tables
  if (vmmHeapObj.IsValid()) {
    SymmMemObj host{};
    if (hipMemcpy(&host, vmmHeapObj.gpu, sizeof(SymmMemObj), hipMemcpyDeviceToHost) == hipSuccess) {
      FreeDeviceTolerant(host.vmmRkeyInfo, "vmmRkeyInfo");
      FreeDeviceTolerant(host.vmmLkeyInfo, "vmmLkeyInfo");
    } else {
      (void)hipGetLastError();
    }
    CloseSdmaPeerSignals(vmmHeapObj.cpu);
    free(vmmHeapObj.cpu->vmmRkeyInfo);
    free(vmmHeapObj.cpu->vmmLkeyInfo);
    FreeCpuMemObj(vmmHeapObj.cpu);
    FreeGpuMemObj(vmmHeapObj.gpu, /*withSdma=*/true);
    vmmHeapObj = SymmMemObjPtr{nullptr, nullptr};
  }

  // Clean up VA Manager
  if (heapVAManager) {
    heapVAManager->Reset();
    heapVAManager.reset();
    MORI_APP_TRACE("VA Manager cleaned up for rank {}", rank);
  }

  vmmChunks.clear();
  vmmPeerBasePtrs.clear();
  vmmMinChunkSize = 0;
  vmmPerPeerSize = 0;
  vmmInitialized = false;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM Chunk Allocation Helpers                               */
/* ---------------------------------------------------------------------------------------------- */

// Step 1: Allocate virtual address from VA manager
uintptr_t SymmMemManager::AllocateVirtualAddress(size_t size) {
  uintptr_t allocAddr = heapVAManager->Allocate(size, 256);

  if (allocAddr == 0) {
    MORI_APP_ERROR("VA allocation failed for size {} bytes", size);

    // Log VA manager stats for debugging
    size_t totalBlocks, freeBlocks, allocatedBlocks, totalFreeSpace, largestFreeBlock;
    heapVAManager->GetStats(totalBlocks, freeBlocks, allocatedBlocks, totalFreeSpace,
                            largestFreeBlock);
    MORI_APP_ERROR("VA stats: total={} free={} alloc={} freeSpace={} largest={}", totalBlocks,
                   freeBlocks, allocatedBlocks, totalFreeSpace, largestFreeBlock);
  }

  return allocAddr;
}

// Step 2: Verify VA allocation consistency across all PEs
bool SymmMemManager::VerifyVAConsistency(uintptr_t allocAddr, size_t size, size_t offset, int rank,
                                         int worldSize) {
  struct VAInfo {
    size_t offset;
    size_t size;
  };
  VAInfo myVAInfo = {offset, size};
  std::vector<VAInfo> allVAInfo(worldSize);

  bootNet.Allgather(&myVAInfo, allVAInfo.data(), sizeof(VAInfo));

  bool vaConsistent = true;
  for (int pe = 0; pe < worldSize; ++pe) {
    if (allVAInfo[pe].offset != offset || allVAInfo[pe].size != size) {
      MORI_APP_ERROR(
          "VMMAlloc: rank={} symmetric memory violated! Self: offset=0x{:x} size={}, "
          "PE {}: offset=0x{:x} size={}",
          rank, offset, size, pe, allVAInfo[pe].offset, allVAInfo[pe].size);
      vaConsistent = false;
    }
  }

  if (!vaConsistent) {
    MORI_APP_ERROR("VMMAlloc: rank={} aborting due to inconsistent offset/size", rank);
    heapVAManager->Free(allocAddr);
    return false;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} verified all {} PEs have matching offset=0x{:x} size={}", rank,
                 worldSize, offset, size);
  return true;
}

// Helper: Cleanup already allocated chunks on error
// Call after hipMemRelease: closing the exported fd first leaks the chunk's memory (ROCm 7.14).
void SymmMemManager::CloseExportedFd(VMMChunkInfo& chunk) {
  if (chunk.shareableHandle != -1) close(chunk.shareableHandle);
  chunk.shareableHandle = -1;
}

void SymmMemManager::CleanupAllocatedChunks(size_t startChunk, size_t numToClean) {
  for (size_t j = 0; j < numToClean; ++j) {
    size_t cleanupIdx = startChunk + j;
    if (vmmChunks[cleanupIdx].refCount > 1) {
      // Reused chunk, just decrement refCount
      vmmChunks[cleanupIdx].refCount--;
    } else if (vmmChunks[cleanupIdx].refCount == 1) {
      // Newly created chunk, fully release it: the peers' chunks mapped at its index first
      VMMChunkInfo& chunk = vmmChunks[cleanupIdx];
      for (int pe : chunk.mappedPeers) {
        void* peerPtr =
            static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[pe]) + cleanupIdx * vmmChunkSize);
        HIP_RUNTIME_CHECK(hipMemUnmap(peerPtr, vmmChunkSize));
        HIP_RUNTIME_CHECK(hipMemRelease(chunk.importedHandles[pe]));
      }
      chunk.mappedPeers.clear();
      chunk.importedHandles.clear();
      void* cleanupPtr = static_cast<void*>(
          static_cast<char*>(vmmPeerBasePtrs[bootNet.GetLocalRank()]) + cleanupIdx * vmmChunkSize);
      HIP_RUNTIME_CHECK(hipMemUnmap(cleanupPtr, vmmChunkSize));
      HIP_RUNTIME_CHECK(hipMemRelease(chunk.handle));
      CloseExportedFd(chunk);
      chunk.isAllocated = false;
      chunk.refCount = 0;
    }
  }
}

// Step 3: Configure HIP allocation properties based on heap type
hipMemAllocationProp SymmMemManager::ConfigureAllocationProp(HeapType heapType, int deviceId) {
  hipMemAllocationProp allocProp = {};
#if HIP_VERSION > 70051831
  allocProp.type =
      (heapType == HeapType::Normal) ? hipMemAllocationTypePinned : hipMemAllocationTypeUncached;
#elif HIP_VERSION == 70051831
  if (heapType == HeapType::Uncached && strcmp(HIP_VERSION_GITHASH, "7c9236b16") != 0) {
    allocProp.type = static_cast<hipMemAllocationType>(0x40000000);
  } else {
    allocProp.type = hipMemAllocationTypePinned;
    if (heapType == HeapType::Uncached) {
      MORI_APP_WARN(
          "Uncached heap type requested but ROCm build {} has a known issue with "
          "hipMemAllocationTypeUncached, falling back to Pinned memory",
          HIP_VERSION_GITHASH);
    }
  }
#else
  allocProp.type = hipMemAllocationTypePinned;
  if (heapType == HeapType::Uncached) {
    MORI_APP_WARN(
        "Uncached heap type requested but ROCm version does not support "
        "hipMemAllocationTypeUncached, falling back to Pinned memory");
  }
#endif
  allocProp.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
  allocProp.location.type = hipMemLocationTypeDevice;
  allocProp.location.id = deviceId;
  return allocProp;
}

// Step 4: Allocate single physical chunk
bool SymmMemManager::AllocateSingleChunk(VMMChunkInfo& chunk, size_t chunkIdx, void* chunkPtr,
                                         size_t chunkSize, const hipMemAllocationProp& allocProp,
                                         int rank, int currentDev) {
  hipError_t result;

  // Create physical memory handle
  result = hipMemCreate(&chunk.handle, chunkSize, &allocProp, 0);
  if (result != hipSuccess) {
    MORI_APP_ERROR("VMMAlloc failed: hipMemCreate chunk={} size={} dev={} err={}", chunkIdx,
                   chunkSize, currentDev, result);
    return false;
  }

  // Map physical memory to local virtual address
  result = hipMemMap(chunkPtr, chunkSize, 0, chunk.handle, 0);
  if (result != hipSuccess) {
    MORI_APP_ERROR("VMMAlloc failed: hipMemMap chunk={} addr={:p} size={} err={}", chunkIdx,
                   chunkPtr, chunkSize, result);
    HIP_RUNTIME_CHECK(hipMemRelease(chunk.handle));
    return false;
  }

  // Set access permissions for local device
  hipMemAccessDesc accessDesc;
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = currentDev;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;

  result = hipMemSetAccess(chunkPtr, chunkSize, &accessDesc, 1);
  if (result != hipSuccess) {
    MORI_APP_ERROR("VMMAlloc failed: hipMemSetAccess chunk={} addr={:p} err={}", chunkIdx, chunkPtr,
                   result);
    HIP_RUNTIME_CHECK(hipMemUnmap(chunkPtr, chunkSize));
    HIP_RUNTIME_CHECK(hipMemRelease(chunk.handle));
    return false;
  }

  // Export shareable handle for cross-process sharing (P2P and RDMA)
  result = hipMemExportToShareableHandle((void*)&chunk.shareableHandle, chunk.handle,
                                         hipMemHandleTypePosixFileDescriptor, 0);
  if (result != hipSuccess) {
    MORI_APP_ERROR(
        "VMMAlloc failed: hipMemExportToShareableHandle chunk={} err={} (open file limit?)",
        chunkIdx, result);
    chunk.shareableHandle = -1;
    HIP_RUNTIME_CHECK(hipMemUnmap(chunkPtr, chunkSize));
    HIP_RUNTIME_CHECK(hipMemRelease(chunk.handle));
    return false;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} created chunk={} size={} fd={} (shared for P2P & RDMA)", rank,
                 chunkIdx, chunkSize, chunk.shareableHandle);

  chunk.isAllocated = true;
  chunk.refCount = 1;
  chunk.size = chunkSize;
  return true;
}

// Step 5: Import and map peer chunk for P2P access
bool SymmMemManager::ImportPeerChunk(VMMChunkInfo& chunk, size_t chunkIdx, void* peerChunkPtr,
                                     size_t chunkSize, int handleValue, int pe, int rank,
                                     int currentDev) {
  hipError_t result;

  // Import the shareable handle from the target PE
  hipMemGenericAllocationHandle_t importedHandle;
  result = hipMemImportFromShareableHandleCompat(&importedHandle, handleValue,
                                                 hipMemHandleTypePosixFileDescriptor);
  if (result != hipSuccess) {
    MORI_APP_ERROR("Failed to import shareable handle from PE {}, chunk {}, hipError: {}", pe,
                   chunkIdx, result);
    return false;
  }

  // Map to peer's virtual address space
  result = hipMemMap(peerChunkPtr, chunkSize, 0, importedHandle, 0);
  if (result != hipSuccess) {
    MORI_APP_ERROR("Failed hipMemMap imported PE={} chunk={} err={}", pe, chunkIdx, result);
    HIP_RUNTIME_CHECK(hipMemRelease(importedHandle));
    return false;
  }

  // Set access permissions for this peer virtual mapping
  hipMemAccessDesc accessDesc;
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = currentDev;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;

  result = hipMemSetAccess(peerChunkPtr, chunkSize, &accessDesc, 1);
  if (result != hipSuccess) {
    MORI_APP_ERROR("Failed hipMemSetAccess PE={} chunk={} err={}", pe, chunkIdx, result);
    HIP_RUNTIME_CHECK(hipMemUnmap(peerChunkPtr, chunkSize));
    HIP_RUNTIME_CHECK(hipMemRelease(importedHandle));
    return false;
  }

  // Mark this chunk as mapped from this peer and save the imported handle
  chunk.mappedPeers.insert(pe);
  chunk.importedHandles[pe] = importedHandle;

  MORI_APP_TRACE("Mapped chunk={} from PE={} to {:p}", chunkIdx, pe, peerChunkPtr);
  return true;
}

// Step 6: Register P2P peer memory mapping (exchange FDs and map peer chunks)
bool SymmMemManager::RegisterP2PPeerMemory(const std::vector<int>& localShareableHandles,
                                           size_t startChunk, size_t chunksNeeded, int rank,
                                           int worldSize, int currentDev) {
  MORI_APP_TRACE("VMMAlloc: rank={} registering P2P peer memory", rank);

  // Find all same-node peers that can use P2P
  // Note: This is independent of transport type - we maintain P2P memory mapping
  // even when using RDMA transport
  std::vector<int> p2pPeers;
  for (int pe = 0; pe < worldSize; ++pe) {
    if (context.CanUseP2P(pe)) {
      p2pPeers.push_back(pe);
    }
  }

  if (p2pPeers.empty()) {
    MORI_APP_TRACE("VMMAlloc: rank={} no P2P peers, skip P2P registration", rank);
    return true;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} found {} P2P peers for memory mapping", rank, p2pPeers.size());

  // Build global-to-peer rank mapping
  std::vector<int> globalToPeerRank(worldSize, -1);
  std::vector<int> sortedP2pPeers = p2pPeers;
  sortedP2pPeers.push_back(rank);
  std::sort(sortedP2pPeers.begin(), sortedP2pPeers.end());

  int peerRank = 0;
  for (int globalRank : sortedP2pPeers) {
    globalToPeerRank[globalRank] = peerRank++;
  }

  int myPeerRank = globalToPeerRank[rank];
  int p2pWorldSize = sortedP2pPeers.size();

  MORI_APP_TRACE("VMMAlloc: rank={} peerRank={}/{}", rank, myPeerRank, p2pWorldSize);

  // Initialize local bootstrap network for P2P group
  application::LocalBootstrapNetwork localBootstrap(myPeerRank, p2pWorldSize);
  localBootstrap.Initialize();

  // Verify chunk allocation consistency across P2P peers
  struct ChunkInfo {
    size_t startChunk;
    size_t chunksNeeded;
  };
  ChunkInfo myChunkInfo = {startChunk, chunksNeeded};
  std::vector<ChunkInfo> allChunkInfo(worldSize);

  bootNet.Allgather(&myChunkInfo, allChunkInfo.data(), sizeof(ChunkInfo));

  bool chunkConsistent = true;
  for (int i = 0; i < p2pWorldSize; ++i) {
    int globalRank = sortedP2pPeers[i];
    if (allChunkInfo[globalRank].startChunk != startChunk ||
        allChunkInfo[globalRank].chunksNeeded != chunksNeeded) {
      MORI_APP_ERROR(
          "VMMAlloc: rank={} chunk mismatch! Self=[{},+{}), peer_idx={} global_rank={} "
          "has=[{},+{})",
          rank, startChunk, chunksNeeded, i, globalRank, allChunkInfo[globalRank].startChunk,
          allChunkInfo[globalRank].chunksNeeded);
      chunkConsistent = false;
    }
  }

  if (!chunkConsistent) {
    MORI_APP_ERROR("VMMAlloc: rank={} aborting due to inconsistent chunk allocation", rank);
    localBootstrap.Finalize();
    return false;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} verified all {} P2P peers have matching chunks=[{},+{})", rank,
                 p2pWorldSize - 1, startChunk, chunksNeeded);

  // Prepare local FDs for exchange
  std::vector<int> localFdsForExchange;
  for (size_t i = 0; i < chunksNeeded; ++i) {
    localFdsForExchange.push_back(static_cast<int>(localShareableHandles[i]));
  }

  // Exchange file descriptors via LocalBootstrap
  std::vector<std::vector<int>> p2pFds;
  bool exchangeSuccess = localBootstrap.ExchangeFileDescriptors(localFdsForExchange, p2pFds);

  if (!exchangeSuccess) {
    MORI_APP_ERROR("VMMAlloc: rank={} FD exchange failed! P2P requires same physical machine",
                   rank);
    localBootstrap.Finalize();
    return false;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} exchanged FDs with {} peers", rank, p2pPeers.size());

  // Convert peer-rank-indexed FDs to global-rank-indexed FDs
  std::vector<std::vector<int>> allFds(worldSize);
  for (int globalRank = 0; globalRank < worldSize; ++globalRank) {
    int pRank = globalToPeerRank[globalRank];
    if (pRank >= 0 && pRank < (int)p2pFds.size()) {
      allFds[globalRank] = p2pFds[pRank];
    }
  }

  // Import and map peer chunks
  bool mapped = true;
  for (int pe : p2pPeers) {
    MORI_APP_TRACE("VMMAlloc: rank={} importing from peer={}", rank, pe);

    for (size_t i = 0; i < chunksNeeded; ++i) {
      size_t chunkIdx = startChunk + i;

      // Skip if this peer chunk has already been mapped
      if (chunkIdx < vmmMaxChunks && vmmChunks[chunkIdx].mappedPeers.count(pe) > 0) {
        MORI_APP_TRACE("VMMAlloc: rank={} chunk={} already mapped from PE={}, skip", rank, chunkIdx,
                       pe);
        continue;
      }

      // Get the imported FD from exchange result
      int handleValue = -1;
      if (pe < (int)allFds.size() && i < allFds[pe].size()) {
        handleValue = allFds[pe][i];
      }

      if (handleValue == -1) {
        MORI_APP_ERROR("VMMAlloc: rank={} got no fd from PE {} for chunk {} (open file limit?)",
                       rank, pe, chunkIdx);
        mapped = false;
        continue;
      }

      // Calculate target address in peer's virtual space
      void* peerChunkPtr =
          static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[pe]) + chunkIdx * vmmChunkSize);

      // Import and map peer chunk
      mapped &= ImportPeerChunk(vmmChunks[chunkIdx], chunkIdx, peerChunkPtr, vmmChunkSize,
                                handleValue, pe, rank, currentDev);
      // The runtime may keep its own fd per import; ours goes now, not after every import.
      close(handleValue);
      allFds[pe][i] = -1;
    }
  }

  // An import holds its own reference; a received FD left open keeps the peer's chunk allocated
  // after both sides have released it.
  for (int pe : p2pPeers) {
    if (pe == rank) continue;  // allFds[rank] are our own exported FDs
    for (int fd : allFds[pe]) {
      if (fd >= 0) close(fd);
    }
  }

  // Clean up LocalBootstrapNetwork
  localBootstrap.Finalize();
  MORI_APP_TRACE("VMMAlloc: rank={} LocalBootstrap finalized", rank);
  MORI_APP_TRACE("VMMAlloc: rank={} P2P peer memory registration done, chunks={}", rank,
                 chunksNeeded);

  return mapped;
}

// Step 7: Register RDMA memory regions for all chunks
void SymmMemManager::RegisterRdmaChunks(size_t startChunk, size_t chunksNeeded, int rank,
                                        int worldSize) {
  RdmaDeviceContext* rdmaDeviceContext = context.GetRdmaDeviceContext();
  if (!rdmaDeviceContext) {
    return;
  }

  MORI_APP_TRACE("VMMAlloc: rank={} RDMA register {} chunks", rank, chunksNeeded);

  // Collect local chunk RDMA keys
  std::vector<uint32_t> localChunkRkeys(chunksNeeded);

  for (size_t i = 0; i < chunksNeeded; ++i) {
    size_t chunkIdx = startChunk + i;

    // Skip if this chunk already has RDMA registration (for reused chunks)
    if (vmmChunks[chunkIdx].rdmaRegistered) {
      localChunkRkeys[i] = vmmChunks[chunkIdx].peerRkeys[rank];
      MORI_APP_TRACE("VMMAlloc: rank={} chunk={} RDMA reuse lkey={}", rank, chunkIdx,
                     vmmChunks[chunkIdx].lkey);
      continue;
    }

    void* chunkPtr =
        static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[rank]) + chunkIdx * vmmChunkSize);

    // Register this chunk for RDMA access using dmabuf
    int dmabufFd = vmmChunks[chunkIdx].shareableHandle;
    if (dmabufFd < 0) {
      MORI_APP_ERROR("VMMAlloc: rank={} chunk={} fd not exported, cannot register RDMA", rank,
                     chunkIdx);
      continue;
    }

    application::RdmaMemoryRegion mr =
        rdmaDeviceContext->RegisterRdmaMemoryRegionDmabuf(chunkPtr, vmmChunkSize, dmabufFd);

    vmmChunks[chunkIdx].lkey = mr.lkey;
    vmmChunks[chunkIdx].peerRkeys[rank] = mr.rkey;
    vmmChunks[chunkIdx].rdmaRegistered = true;
    localChunkRkeys[i] = mr.rkey;

    // Update vmmHeapObj's VMMChunkKey arrays
    vmmHeapObj.cpu->vmmLkeyInfo[chunkIdx].key = mr.lkey;
    vmmHeapObj.cpu->vmmRkeyInfo[chunkIdx * worldSize + rank].key = mr.rkey;

    MORI_APP_TRACE("VMMAlloc: rank={} RDMA chunk={} addr={:p} fd={} lkey={} rkey={}", rank,
                   chunkIdx, chunkPtr, dmabufFd, mr.lkey, mr.rkey);
  }

  // Exchange rkeys via bootstrap network
  std::vector<uint32_t> allChunkRkeysFlat(worldSize * chunksNeeded, 0);
  for (size_t i = 0; i < chunksNeeded; ++i) {
    allChunkRkeysFlat[rank * chunksNeeded + i] = localChunkRkeys[i];
  }

  bootNet.Allgather(localChunkRkeys.data(), allChunkRkeysFlat.data(),
                    sizeof(uint32_t) * chunksNeeded);

  MORI_APP_TRACE("VMMAlloc: rank={} RDMA rkeys exchanged", rank);

  // Store remote rkeys for each chunk
  for (int pe = 0; pe < worldSize; ++pe) {
    for (size_t i = 0; i < chunksNeeded; ++i) {
      size_t chunkIdx = startChunk + i;
      uint32_t rkeyValue = allChunkRkeysFlat[pe * chunksNeeded + i];
      vmmChunks[chunkIdx].peerRkeys[pe] = rkeyValue;
      vmmHeapObj.cpu->vmmRkeyInfo[chunkIdx * worldSize + pe].key = rkeyValue;
    }
  }

  // Synchronize updated VMMChunkKey to GPU for these chunks
  size_t keysOffset = startChunk * worldSize * sizeof(VMMChunkKey);
  size_t keysSize = chunksNeeded * worldSize * sizeof(VMMChunkKey);
  HIP_RUNTIME_CHECK(hipMemcpy(reinterpret_cast<char*>(vmmHeapObj.gpu->vmmRkeyInfo) + keysOffset,
                              vmmHeapObj.cpu->vmmRkeyInfo + startChunk * worldSize, keysSize,
                              hipMemcpyHostToDevice));

  // Synchronize lkey info to GPU
  HIP_RUNTIME_CHECK(hipMemcpy(vmmHeapObj.gpu->vmmLkeyInfo + startChunk,
                              vmmHeapObj.cpu->vmmLkeyInfo + startChunk,
                              chunksNeeded * sizeof(VMMChunkKey), hipMemcpyHostToDevice));
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM Chunk Allocation                                       */
/* ---------------------------------------------------------------------------------------------- */

SymmMemObjPtr SymmMemManager::VMMAllocChunk(size_t size, HeapType heapType) {
  std::lock_guard<std::mutex> lock(vmmLock);

  if (!vmmInitialized || !heapVAManager) {
    MORI_APP_WARN("VMMAllocChunk failed: VMM heap not initialized");
    return SymmMemObjPtr{nullptr, nullptr};
  }

  int worldSize = bootNet.GetWorldSize();
  int rank = bootNet.GetLocalRank();

  // Step 1: Allocate virtual address from VA manager
  uintptr_t allocAddr = AllocateVirtualAddress(size);
  if (allocAddr == 0) {
    return SymmMemObjPtr{nullptr, nullptr};
  }

  void* startPtr = reinterpret_cast<void*>(allocAddr);
  uintptr_t baseAddr = reinterpret_cast<uintptr_t>(vmmPeerBasePtrs[rank]);
  size_t offset = allocAddr - baseAddr;

  // Step 2: Verify VA allocation consistency across all PEs
  if (!VerifyVAConsistency(allocAddr, size, offset, rank, worldSize)) {
    return SymmMemObjPtr{nullptr, nullptr};
  }

  // Step 3: Calculate chunk information
  size_t startChunk = offset / vmmChunkSize;
  size_t endOffset = offset + size;
  size_t endChunk = (endOffset + vmmChunkSize - 1) / vmmChunkSize;
  size_t chunksNeeded = endChunk - startChunk;

  MORI_APP_TRACE("VMMAlloc: rank={} VA={:p} size={} chunks=[{},{})", rank, startPtr, size,
                 startChunk, endChunk);

  // Step 4: Check if these chunks already have physical memory allocated
  bool needPhysicalAlloc = false;
  for (size_t i = 0; i < chunksNeeded; ++i) {
    size_t chunkIdx = startChunk + i;
    if (chunkIdx >= vmmMaxChunks || !vmmChunks[chunkIdx].isAllocated) {
      needPhysicalAlloc = true;
      break;
    }
  }

  // Step 5: Allocate physical memory if needed, otherwise reuse existing
  if (needPhysicalAlloc) {
    MORI_APP_TRACE("VMMAlloc: rank={} allocating {} NEW chunks", rank, chunksNeeded);

    int currentDev = 0;
    hipError_t result = hipGetDevice(&currentDev);
    if (result != hipSuccess) {
      MORI_APP_WARN("VMMAllocChunk failed: Cannot get current device, hipError: {}", result);
      heapVAManager->Free(allocAddr);
      return SymmMemObjPtr{nullptr, nullptr};
    }

    // Configure allocation properties based on heap type
    hipMemAllocationProp allocProp = ConfigureAllocationProp(heapType, currentDev);

    // Initialize local shareable handles (for P2P exchange)
    std::vector<int> localShareableHandles(chunksNeeded);
    for (size_t i = 0; i < chunksNeeded; ++i) {
      size_t chunkIdx = startChunk + i;
      localShareableHandles[i] = (chunkIdx < vmmMaxChunks && vmmChunks[chunkIdx].isAllocated)
                                     ? vmmChunks[chunkIdx].shareableHandle
                                     : -1;
    }

    // Allocate physical memory for each chunk
    size_t chunksDone = 0;
    for (size_t i = 0; i < chunksNeeded; ++i, ++chunksDone) {
      size_t chunkIdx = startChunk + i;

      // Reuse chunks that already have physical memory allocated
      if (vmmChunks[chunkIdx].isAllocated) {
        vmmChunks[chunkIdx].refCount++;
        MORI_APP_TRACE("VMMAlloc: rank={} reusing chunk {} (refCount={}, fd={})", rank, chunkIdx,
                       vmmChunks[chunkIdx].refCount, vmmChunks[chunkIdx].shareableHandle);
        continue;
      }

      // Allocate new physical chunk
      void* localChunkPtr =
          static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[rank]) + chunkIdx * vmmChunkSize);

      if (!AllocateSingleChunk(vmmChunks[chunkIdx], chunkIdx, localChunkPtr, vmmChunkSize,
                               allocProp, rank, currentDev)) {
        break;
      }

      localShareableHandles[i] = vmmChunks[chunkIdx].shareableHandle;
    }

    // Mapping receives every P2P peer's fd for each chunk at once.
    size_t p2pPeers = 0;
    for (int pe = 0; pe < worldSize; ++pe) p2pPeers += (pe != rank && context.CanUseP2P(pe));
    bool fdsOk = CanOpenFds(chunksNeeded * p2pPeers);
    if (!fdsOk) {
      MORI_APP_ERROR(
          "VMMAlloc: rank={} cannot receive {} peer fds under the open file limit; "
          "raise ulimit -n",
          rank, chunksNeeded * p2pPeers);
    }

    // The exchanges below are collective: a PE whose hipMemCreate failed must stop all of them.
    int allocOk = (chunksDone == chunksNeeded && fdsOk) ? 1 : 0;
    std::vector<int> allAllocOk(worldSize);
    bootNet.Allgather(&allocOk, allAllocOk.data(), sizeof(int));
    if (std::find(allAllocOk.begin(), allAllocOk.end(), 0) != allAllocOk.end()) {
      MORI_APP_ERROR("VMMAlloc: rank={} physical allocation of {} bytes failed on some PE", rank,
                     size);
      CleanupAllocatedChunks(startChunk, chunksDone);
      heapVAManager->Free(allocAddr);
      return SymmMemObjPtr{nullptr, nullptr};
    }

    // Step 6: Register P2P peer memory mapping; every PE fails the allocation if one could not.
    int mapOk = RegisterP2PPeerMemory(localShareableHandles, startChunk, chunksNeeded, rank,
                                      worldSize, currentDev)
                    ? 1
                    : 0;
    std::vector<int> allMapOk(worldSize);
    bootNet.Allgather(&mapOk, allMapOk.data(), sizeof(int));
    if (std::find(allMapOk.begin(), allMapOk.end(), 0) != allMapOk.end()) {
      MORI_APP_ERROR("VMMAlloc: rank={} P2P mapping of {} bytes failed on some PE", rank, size);
      CleanupAllocatedChunks(startChunk, chunksNeeded);
      heapVAManager->Free(allocAddr);
      return SymmMemObjPtr{nullptr, nullptr};
    }

    // Step 7: RDMA registration for RDMA transport
    RegisterRdmaChunks(startChunk, chunksNeeded, rank, worldSize);
  } else {
    // Every chunk is already backed: this allocation shares them with live ones.
    for (size_t i = 0; i < chunksNeeded; ++i) vmmChunks[startChunk + i].refCount++;
    MORI_APP_TRACE("VMMAlloc: rank={} REUSE {} chunks at VA=0x{:x}", rank, chunksNeeded, allocAddr);
  }

  // Step 8: Register and return SymmMemObj
  MORI_APP_TRACE("VMMAlloc: done VA={:p} size={}", startPtr, size);
  return VMMRegisterSymmMemObj(startPtr, size, startChunk, chunksNeeded);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM Chunk Deallocation                                     */
/* ---------------------------------------------------------------------------------------------- */

void SymmMemManager::VMMFreeChunk(void* localPtr) {
  std::lock_guard<std::mutex> lock(vmmLock);

  if (!vmmInitialized || !localPtr) {
    return;
  }

  int rank = bootNet.GetLocalRank();
  int worldSize = bootNet.GetWorldSize();

  // Find chunk index in local PE's virtual address space
  uintptr_t baseAddr = reinterpret_cast<uintptr_t>(vmmPeerBasePtrs[rank]);
  uintptr_t ptrAddr = reinterpret_cast<uintptr_t>(localPtr);

  if (ptrAddr < baseAddr || ptrAddr >= baseAddr + vmmPerPeerSize) {
    return;  // Not in local PE's VMM range
  }

  // Find allocation size by checking registered object
  auto it = memObjPool.find(localPtr);
  if (it == memObjPool.end()) {
    return;
  }

  size_t allocSize = it->second.cpu->size;

  // Calculate chunk range correctly
  size_t offset = ptrAddr - baseAddr;
  size_t startChunk = offset / vmmChunkSize;
  size_t endOffset = offset + allocSize;
  size_t endChunk = (endOffset + vmmChunkSize - 1) / vmmChunkSize;
  size_t chunksToFree = endChunk - startChunk;

  size_t chunkIdx = startChunk;

  MORI_APP_TRACE("VMMFreeChunk: RANK {} freeing ptr={:p} size={} chunks=[{},{})", rank, localPtr,
                 allocSize, startChunk, endChunk);

  // Verify free consistency across all PEs (symmetric memory requirement)
  // Note: ShmemFree has already synchronized all PEs before calling this function
  struct FreeInfo {
    size_t offset;  // Offset relative to each PE's heap base (must be identical)
    size_t size;    // Allocation size (must be identical)
  };
  FreeInfo myFreeInfo = {offset, allocSize};
  std::vector<FreeInfo> allFreeInfo(worldSize);

  bootNet.Allgather(&myFreeInfo, allFreeInfo.data(), sizeof(FreeInfo));

  bool freeConsistent = true;
  for (int pe = 0; pe < worldSize; ++pe) {
    if (allFreeInfo[pe].offset != offset || allFreeInfo[pe].size != allocSize) {
      MORI_APP_ERROR(
          "VMMFree: rank={} symmetric memory violated! Self: offset=0x{:x} size={}, PE {}: "
          "offset=0x{:x} size={}",
          rank, offset, allocSize, pe, allFreeInfo[pe].offset, allFreeInfo[pe].size);
      freeConsistent = false;
    }
  }

  if (!freeConsistent) {
    MORI_APP_ERROR(
        "VMMFree: rank={} detected inconsistent free, but continuing (may cause future issues)",
        rank);
    // Don't abort here - just log the error and continue to avoid resource leaks
  } else {
    MORI_APP_TRACE("VMMFree: rank={} verified all {} PEs freeing matching offset=0x{:x} size={}",
                   rank, worldSize, offset, allocSize);
  }

  // No barrier needed here - ShmemFree entry barrier ensures synchronized entry
  // VA Manager is deterministic: same state + same inputs = same output
  if (heapVAManager) {
    heapVAManager->Free(ptrAddr);
    MORI_APP_TRACE("VMMFreeChunk: RANK {} freed VA at 0x{:x} of size {} bytes", rank, ptrAddr,
                   allocSize);
  }

  // Step 1: First unmap from peer virtual address spaces for same-node peers
  for (int pe = 0; pe < worldSize; ++pe) {
    if (pe == rank) continue;  // Skip self

    if (context.CanUseP2P(pe) && vmmPeerBasePtrs[pe] != nullptr) {
      for (size_t i = 0; i < chunksToFree; ++i) {
        size_t idx = chunkIdx + i;

        if (idx < vmmMaxChunks && vmmChunks[idx].isAllocated && vmmChunks[idx].refCount == 1 &&
            vmmChunks[idx].mappedPeers.count(pe) > 0) {
          void* peerChunkPtr =
              static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[pe]) + idx * vmmChunkSize);

          // All chunks use granularity size (vmmChunkSize)
          hipError_t result = hipMemUnmap(peerChunkPtr, vmmChunkSize);
          if (result != hipSuccess) {
            MORI_APP_WARN("Failed to unmap peer memory for PE {} chunk {}, hipError: {}", pe, idx,
                          result);
          } else {
            // Release the imported handle if exists
            auto handleIt = vmmChunks[idx].importedHandles.find(pe);
            if (handleIt != vmmChunks[idx].importedHandles.end()) {
              HIP_RUNTIME_CHECK(hipMemRelease(handleIt->second));
              vmmChunks[idx].importedHandles.erase(handleIt);
              MORI_APP_TRACE(
                  "VMMFreeChunk: RANK {} released imported handle from PE {} for chunk {}", rank,
                  pe, idx);
            }

            // Successfully unmapped, remove from mappedPeers
            vmmChunks[idx].mappedPeers.erase(pe);
          }
        }
      }
    }
  }

  // Step 2: Free chunks from local PE's virtual address space
  RdmaDeviceContext* rdmaDeviceContext = context.GetRdmaDeviceContext();
  std::vector<hipMemGenericAllocationHandle_t> toRelease;
  std::vector<size_t> releasedChunks;
  for (size_t i = 0; i < chunksToFree; ++i) {
    size_t idx = chunkIdx + i;
    if (idx < vmmMaxChunks && vmmChunks[idx].isAllocated) {
      vmmChunks[idx].refCount--;

      MORI_APP_TRACE("VMMFreeChunk: RANK {} decrement chunk {} refCount to {}", rank, idx,
                     vmmChunks[idx].refCount);

      // Only release physical resources when refCount reaches 0
      if (vmmChunks[idx].refCount == 0) {
        void* chunkPtr =
            static_cast<void*>(static_cast<char*>(vmmPeerBasePtrs[rank]) + idx * vmmChunkSize);

        // Deregister RDMA memory region if registered
        if (vmmChunks[idx].rdmaRegistered && rdmaDeviceContext) {
          rdmaDeviceContext->DeregisterRdmaMemoryRegion(chunkPtr);
          vmmChunks[idx].rdmaRegistered = false;
          vmmChunks[idx].lkey = 0;
          std::fill(vmmChunks[idx].peerRkeys.begin(), vmmChunks[idx].peerRkeys.end(), 0);

          // Clear vmmHeapObj's VMMChunkKey arrays for this chunk (keep next_addr, clear key)
          vmmHeapObj.cpu->vmmLkeyInfo[idx].key = 0;
          for (int pe = 0; pe < worldSize; ++pe) {
            vmmHeapObj.cpu->vmmRkeyInfo[idx * worldSize + pe].key = 0;
          }

          MORI_APP_TRACE("VMMFreeChunk: RANK {} deregistered RDMA for chunk {} at {:p}", rank, idx,
                         chunkPtr);
        }

        HIP_RUNTIME_CHECK(hipMemUnmap(chunkPtr, vmmChunkSize));
        toRelease.push_back(vmmChunks[idx].handle);
        releasedChunks.push_back(idx);
        vmmChunks[idx].isAllocated = false;
        vmmChunks[idx].size = 0;
        vmmChunks[idx].mappedPeers.clear();
        vmmChunks[idx].importedHandles.clear();

        MORI_APP_TRACE("VMMFreeChunk: RANK {} fully released chunk {} (physical resources freed)",
                       rank, idx);
      } else {
        MORI_APP_TRACE(
            "VMMFreeChunk: RANK {} chunk {} still in use (refCount={}), physical resources "
            "retained",
            rank, idx, vmmChunks[idx].refCount);
      }
    }
  }
  // The unmaps waited for every device with access; write back the L2 while the pages are ours.
  FlushL2BeforeRelease(toRelease);
  for (auto handle : toRelease) HIP_RUNTIME_CHECK(hipMemRelease(handle));
  for (size_t idx : releasedChunks) CloseExportedFd(vmmChunks[idx]);

  // Step 3: Synchronize cleared VMMChunkKey to GPU for fully freed chunks (refCount == 0)
  for (size_t i = 0; i < chunksToFree; ++i) {
    size_t idx = chunkIdx + i;
    if (idx < vmmMaxChunks && !vmmChunks[idx].isAllocated) {
      // This chunk was fully freed (refCount reached 0), sync cleared keys to GPU
      size_t keysOffset = idx * worldSize * sizeof(VMMChunkKey);
      size_t keysSize = worldSize * sizeof(VMMChunkKey);
      HIP_RUNTIME_CHECK(hipMemcpy(reinterpret_cast<char*>(vmmHeapObj.gpu->vmmRkeyInfo) + keysOffset,
                                  vmmHeapObj.cpu->vmmRkeyInfo + idx * worldSize, keysSize,
                                  hipMemcpyHostToDevice));

      HIP_RUNTIME_CHECK(hipMemcpy(vmmHeapObj.gpu->vmmLkeyInfo + idx,
                                  vmmHeapObj.cpu->vmmLkeyInfo + idx, sizeof(VMMChunkKey),
                                  hipMemcpyHostToDevice));

      MORI_APP_TRACE("VMMFreeChunk: RANK {} synced cleared keys to GPU for chunk {}", rank, idx);
    }
  }

  VMMDeregisterSymmMemObj(localPtr);

  // Note: ShmemFree will synchronize all PEs after this function returns
  MORI_APP_TRACE("VMMFreeChunk: rank={} free complete", rank);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    VMM SymmMemObj Registration                                */
/* ---------------------------------------------------------------------------------------------- */

SymmMemObjPtr SymmMemManager::VMMRegisterSymmMemObj(void* localPtr, size_t size, size_t startChunk,
                                                    size_t numChunks) {
  int worldSize = bootNet.GetWorldSize();
  int rank = bootNet.GetLocalRank();

  SymmMemObj* cpuMemObj = new SymmMemObj();
  cpuMemObj->localPtr = localPtr;
  cpuMemObj->size = size;
  cpuMemObj->sdmaNumQueue = anvil::GetSdmaNumChannels();

  // Calculate peer pointers based on VMM per-PE virtual address spaces
  cpuMemObj->peerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));
  cpuMemObj->p2pPeerPtrs = static_cast<uintptr_t*>(calloc(worldSize, sizeof(uintptr_t)));

  uintptr_t localOffset =
      reinterpret_cast<uintptr_t>(localPtr) - reinterpret_cast<uintptr_t>(vmmVirtualBasePtr);
  // Set peer pointers to corresponding addresses in each PE's virtual address space; P2P pointers
  // stay zero for peers on other nodes.
  for (int pe = 0; pe < worldSize; ++pe) {
    cpuMemObj->peerPtrs[pe] = vmmHeapObj.cpu->peerPtrs[pe] + localOffset;
    if (vmmHeapObj.cpu->p2pPeerPtrs[pe] != 0)
      cpuMemObj->p2pPeerPtrs[pe] = vmmHeapObj.cpu->p2pPeerPtrs[pe] + localOffset;
  }
  MORI_APP_TRACE("VMMRegister: localPtr={:p} size={} offset={}", localPtr, size, localOffset);

  // VMM doesn't need IPC handles - access is managed through hipMemSetAccess and shareable handles
  cpuMemObj->ipcMemHandles =
      static_cast<hipIpcMemHandle_t*>(calloc(worldSize, sizeof(hipIpcMemHandle_t)));

  // For VMM allocations: directly point to vmmHeapObj's VMMChunkKey arrays (shared across all VMM
  // objects) This allows accessing keys for all chunks in the heap
  cpuMemObj->vmmLkeyInfo = vmmHeapObj.cpu->vmmLkeyInfo;
  cpuMemObj->vmmRkeyInfo = vmmHeapObj.cpu->vmmRkeyInfo;
  cpuMemObj->vmmNumChunks = vmmHeapObj.cpu->vmmNumChunks;
  cpuMemObj->worldSize = worldSize;

  // Keep lkey and peerRkeys as nullptr/0 for VMM allocations to distinguish from static heap
  cpuMemObj->lkey = 0;
  cpuMemObj->peerRkeys = nullptr;

  MORI_APP_TRACE("VMMRegister: startChunk={} numChunks={} chunkSize={} spans [{}, {})", startChunk,
                 numChunks, vmmChunkSize, startChunk, startChunk + numChunks);
  SymmMemObj* gpuMemObj;
  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj, sizeof(SymmMemObj)));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj, cpuMemObj, sizeof(SymmMemObj), hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->peerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->peerPtrs, cpuMemObj->peerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  HIP_RUNTIME_CHECK(hipMalloc(&gpuMemObj->p2pPeerPtrs, sizeof(uintptr_t) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(gpuMemObj->p2pPeerPtrs, cpuMemObj->p2pPeerPtrs,
                              sizeof(uintptr_t) * worldSize, hipMemcpyHostToDevice));

  // For VMM allocations: point to vmmHeapObj's GPU VMMChunkKey arrays (not allocating new memory)
  gpuMemObj->vmmLkeyInfo = vmmHeapObj.gpu->vmmLkeyInfo;
  gpuMemObj->vmmRkeyInfo = vmmHeapObj.gpu->vmmRkeyInfo;
  gpuMemObj->peerRkeys = nullptr;  // Not used for VMM allocations
  // SDMA queues and signals belong to the heap object.
  gpuMemObj->deviceHandles_d = vmmHeapObj.gpu->deviceHandles_d;
  gpuMemObj->signalPtrs = vmmHeapObj.gpu->signalPtrs;
  gpuMemObj->expectSignalsPtr = vmmHeapObj.gpu->expectSignalsPtr;
  gpuMemObj->peerSignalPtrs = vmmHeapObj.gpu->peerSignalPtrs;

  MORI_APP_TRACE("VMMRegister: rank={} done addr={:p} size={}", rank, localPtr, size);
  return AddToPool(localPtr, SymmMemObjPtr{cpuMemObj, gpuMemObj}, ObjKind::VMM,
                   RegKey(kTagVMM, &localOffset, 1));
}

}  // namespace application
}  // namespace mori
