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
#include <arpa/inet.h>
#ifdef MORI_WITH_MPI
#include <mpi.h>
#endif
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "hip/hip_runtime_api.h"
#include "mori/application/application.hpp"
#include "mori/application/bootstrap/socket_bootstrap.hpp"
#include "mori/application/memory/l2_flush.hpp"
#include "mori/application/utils/cpu_affinity.hpp"
#include "mori/core/transport/rdma/proxy/proxy_thread.hpp"
#include "mori/core/utils/utils.hpp"
#include "mori/shmem/internal.hpp"
#include "mori/shmem/shmem_api.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {
namespace shmem {

static std::vector<std::unique_ptr<core::ProxyThread>> proxyThreads;
static void* proxyRingsHost[core::PROXY_MAX_NICS] = {};

/* ---------------------------------------------------------------------------------------------- */
/*                                      ShmemStatesSingleton                                     */
/* ---------------------------------------------------------------------------------------------- */

#ifdef MORI_MULTITHREAD_SUPPORT
// rank → device id, populated by RegisterRankDevice at ShmemInit.
// Used by FFI handlers (XLA / custom calls) where the calling thread's
// hipGetDevice() does NOT match the rank's device.
static std::mutex g_rank_to_device_mu;
static std::unordered_map<int, int> g_rank_to_device;
#endif

ShmemStates* ShmemStatesSingleton::GetInstance() {
#ifdef MORI_MULTITHREAD_SUPPORT
  // One instance per GPU, indexed by the calling thread's current HIP device.
  // hipGetDevice() reads thread-local HIP state, so it is very cheap.
  static ShmemStatesSingleton s_inst;
  int id = -1;
  HIP_RUNTIME_CHECK(hipGetDevice(&id));
  if (MORI_UNLIKELY(id < 0 || id >= mori::kMaxGpusPerNode)) {
    MORI_SHMEM_ERROR("hipGetDevice() returned out-of-range id {}, max supported is {}", id,
                     mori::kMaxGpusPerNode - 1);
    assert(false);
  }
  return &s_inst.states_[id];
#else
  static ShmemStates states;
  return &states;
#endif
}

#ifdef MORI_MULTITHREAD_SUPPORT
void ShmemStatesSingleton::RegisterRankDevice(int rank, int deviceId) {
  std::lock_guard<std::mutex> lk(g_rank_to_device_mu);
  g_rank_to_device[rank] = deviceId;
}

int ShmemStatesSingleton::GetDeviceByRank(int rank) {
  std::lock_guard<std::mutex> lk(g_rank_to_device_mu);
  auto it = g_rank_to_device.find(rank);
  return it == g_rank_to_device.end() ? -1 : it->second;
}
#endif

/* ---------------------------------------------------------------------------------------------- */
/*                                          Helper Functions                                     */
/* ---------------------------------------------------------------------------------------------- */

// Parse size strings with various suffixes (G/GB/GiB, M/MB/MiB, K/KB/KiB)
static size_t ParseSizeString(const std::string& sizeStr) {
  if (sizeStr.empty()) {
    return 0;
  }

  std::string numStr = sizeStr;
  size_t multiplier = 1;

  // Try three-character suffixes first (GiB, MiB, KiB)
  if (numStr.size() >= 3) {
    std::string suffix = numStr.substr(numStr.size() - 3);
    if (suffix == "GiB" || suffix == "gib") {
      multiplier = 1024ULL * 1024ULL * 1024ULL;
      numStr.erase(numStr.size() - 3);
    } else if (suffix == "MiB" || suffix == "mib") {
      multiplier = 1024ULL * 1024ULL;
      numStr.erase(numStr.size() - 3);
    } else if (suffix == "KiB" || suffix == "kib") {
      multiplier = 1024ULL;
      numStr.erase(numStr.size() - 3);
    }
  }

  // Try two-character suffixes (GB, MB, KB)
  if (multiplier == 1 && numStr.size() >= 2) {
    std::string suffix = numStr.substr(numStr.size() - 2);
    if (suffix == "GB" || suffix == "gb" || suffix == "Gb") {
      multiplier = 1024ULL * 1024ULL * 1024ULL;
      numStr.erase(numStr.size() - 2);
    } else if (suffix == "MB" || suffix == "mb" || suffix == "Mb") {
      multiplier = 1024ULL * 1024ULL;
      numStr.erase(numStr.size() - 2);
    } else if (suffix == "KB" || suffix == "kb" || suffix == "Kb") {
      multiplier = 1024ULL;
      numStr.erase(numStr.size() - 2);
    }
  }

  // Fallback to single-character suffixes (G, M, K)
  if (multiplier == 1 && !numStr.empty()) {
    char lastChar = numStr.back();
    if (lastChar == 'G' || lastChar == 'g') {
      multiplier = 1024ULL * 1024ULL * 1024ULL;
      numStr.pop_back();
    } else if (lastChar == 'M' || lastChar == 'm') {
      multiplier = 1024ULL * 1024ULL;
      numStr.pop_back();
    } else if (lastChar == 'K' || lastChar == 'k') {
      multiplier = 1024ULL;
      numStr.pop_back();
    }
  }

  return std::stoull(numStr) * multiplier;
}

// Check if ROCm version is >= 7.0 (required for VMM support)
static bool IsROCmVersionGreaterThan7() {
  int hipVersion;
  hipError_t result = hipRuntimeGetVersion(&hipVersion);
  if (result != hipSuccess) {
    MORI_SHMEM_WARN("Failed to get HIP runtime version");
    return false;
  }

  int hip_major = hipVersion / 10000000;
  int hip_minor = (hipVersion / 100000) % 100;

  MORI_SHMEM_TRACE("Detected HIP version: {}.{} (version code: {})", hip_major, hip_minor,
                   hipVersion);

  return hip_major >= 7;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      RDMA States Initialization                               */
/* ---------------------------------------------------------------------------------------------- */

void RdmaStatesInit(ShmemStates* states) {
  states->rdmaStates = new RdmaStates();
  RdmaStates* rdmaStates = states->rdmaStates;

  int rank = states->bootStates->rank;
  int worldSize = states->bootStates->worldSize;
  rdmaStates->commContext = new application::Context(*states->bootStates->bootNet);
  // SHMEM consumes the initial RDMA endpoint set (worldSize × numQpPerPe QPs)
  // via Context::GetRdmaEndpoints() later in CopyRdmaEndpointsToGpu(). Build &
  // connect them now — this is a collective op (one AllToAll + per-peer RTR/RTS).
  // CCO skips this step because it builds its own per-DevComm QP sets via
  // ctx->CreateAdditionalEndpoints().
  rdmaStates->commContext->BuildInitialEndpoints();
  MORI_SHMEM_TRACE("RdmaStatesInit: rank {}, worldSize {}", rank, worldSize);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                 Heap Initialization Helpers                                    */
/* ---------------------------------------------------------------------------------------------- */

// Configure heap type from environment variable
static application::HeapType ConfigureHeapType() {
  const char* heapTypeEnv = std::getenv("MORI_SHMEM_HEAP_TYPE");
  application::HeapType heapType = application::HeapType::Uncached;  // Default to uncached

  if (heapTypeEnv) {
    std::string heapTypeStr(heapTypeEnv);
    if (heapTypeStr == "normal" || heapTypeStr == "NORMAL") {
      heapType = application::HeapType::Normal;
      MORI_SHMEM_INFO("Heap type: Normal (cached)");
    } else if (heapTypeStr == "uncached" || heapTypeStr == "UNCACHED") {
      heapType = application::HeapType::Uncached;
      MORI_SHMEM_INFO("Heap type: Uncached");
    } else {
      MORI_SHMEM_WARN("Unknown MORI_SHMEM_HEAP_TYPE '{}', defaulting to uncached", heapTypeStr);
      heapType = application::HeapType::Uncached;
    }
  } else {
    MORI_SHMEM_INFO("MORI_SHMEM_HEAP_TYPE not set, defaulting to uncached");
  }

  return heapType;
}

// Initialize static heap mode
static void InitializeStaticHeap(ShmemStates* states, application::HeapType heapType) {
  MORI_SHMEM_TRACE("Initializing static symmetric heap");

  // Parse heap size from environment variable
  const char* heapSizeEnv = std::getenv("MORI_SHMEM_HEAP_SIZE");
  size_t heapSize = DEFAULT_STATIC_SYMMETRIC_HEAP_SIZE;
  if (heapSizeEnv) {
    heapSize = ParseSizeString(heapSizeEnv);
  }

  MORI_SHMEM_TRACE("Static heap size: {} bytes ({} MB)", heapSize, heapSize / (1024 * 1024));

  // Allocate GPU memory based on heap type
  void* staticHeapPtr = nullptr;
  if (heapType == application::HeapType::Uncached) {
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags(&staticHeapPtr, heapSize, hipDeviceMallocUncached));
  } else {
    HIP_RUNTIME_CHECK(hipMalloc(&staticHeapPtr, heapSize));
  }

  // Initialize memory
  HIP_RUNTIME_CHECK(hipMemset(staticHeapPtr, 0, heapSize));

  // Register with symmetric memory manager
  application::SymmMemObjPtr heapObj =
      states->memoryStates->symmMemMgr->RegisterSymmMemObj(staticHeapPtr, heapSize, true);

  if (!heapObj.IsValid()) {
    MORI_SHMEM_ERROR("Failed to allocate static symmetric heap!");
    throw std::runtime_error("Failed to allocate static symmetric heap");
  }

  // Store heap metadata
  states->memoryStates->staticHeapBasePtr = heapObj.cpu->localPtr;
  states->memoryStates->staticHeapSize = heapSize;
  states->memoryStates->staticHeapObj = heapObj;

  // IMPORTANT: Start with a small offset to avoid collision between heap base address
  // and first ShmemMalloc allocation. Without this, when staticHeapUsed == 0,
  // the first ShmemMalloc would return staticHeapBasePtr, which is the same address
  // as the heap itself in memObjPool, causing the heap's SymmMemObj to be overwritten.
  constexpr size_t HEAP_INITIAL_OFFSET = 256;
  states->memoryStates->staticHeapUsed = HEAP_INITIAL_OFFSET;

  // Initialize VA manager for static heap to enable memory reuse
  states->memoryStates->symmMemMgr->InitHeapVAManager(
      reinterpret_cast<uintptr_t>(states->memoryStates->staticHeapBasePtr), heapSize);

  MORI_SHMEM_TRACE("Static heap allocated at {} (local), size {} bytes, initial offset {} bytes",
                   states->memoryStates->staticHeapBasePtr, heapSize, HEAP_INITIAL_OFFSET);
  MORI_SHMEM_INFO("Static heap initialized successfully");
}

// Initialize VMM heap mode with fallback to static heap
static bool TryInitializeVMMHeap(ShmemStates* states, application::HeapType heapType) {
  MORI_SHMEM_TRACE("Initializing VMM-based dynamic heap");

  // Check ROCm and hardware VMM support
  bool rocmSupportsVMM = IsROCmVersionGreaterThan7();
  bool hardwareSupportsVMM = states->memoryStates->symmMemMgr->IsVMMSupported();
  MORI_SHMEM_INFO("VMM support: ROCm >= 7.0: {}, Hardware: {}", rocmSupportsVMM,
                  hardwareSupportsVMM);

  if (!rocmSupportsVMM || !hardwareSupportsVMM) {
    MORI_SHMEM_INFO("VMM not supported, will fallback to static heap");
    return false;
  }

  // The host proxy posts a transfer with one key per object; VMM chunks each have their own.
  application::Context* context = states->rdmaStates->commContext;
  if (context->IsProxyEnabled()) {
    for (int pe = 0; pe < states->bootStates->worldSize; ++pe) {
      if (context->GetTransportType(pe) == application::TransportType::RDMA) {
        MORI_SHMEM_WARN(
            "VMM heap is not supported with MORI_ENABLE_HOST_PROXY; using the static heap");
        return false;
      }
    }
  }

  // Parse VMM configuration from environment variables
  const char* chunkSizeEnv = std::getenv("MORI_SHMEM_VMM_CHUNK_SIZE");
  const char* vmmHeapSizeEnv = std::getenv("MORI_SHMEM_HEAP_SIZE");

  size_t chunkSize = 0;  // 0 means auto-detect
  size_t vmmHeapSize = DEFAULT_VMM_SYMMETRIC_HEAP_SIZE;

  if (chunkSizeEnv) {
    chunkSize = std::max(ParseSizeString(chunkSizeEnv), DEFAULT_VMM_MIN_CHUNK_SIZE);
  }
  if (vmmHeapSizeEnv) {
    vmmHeapSize = ParseSizeString(vmmHeapSizeEnv);
  }

  MORI_SHMEM_TRACE("VMM heap config: virtual size {} bytes ({} MB), chunk size {} bytes ({} KB)",
                   vmmHeapSize, vmmHeapSize / (1024 * 1024), chunkSize, chunkSize / 1024);

  // Try to initialize VMM heap
  bool success =
      states->memoryStates->symmMemMgr->InitializeVMMHeap(vmmHeapSize, chunkSize, heapType);

  if (success) {
    // Store VMM heap metadata
    states->memoryStates->useVMMHeap = true;
    states->memoryStates->vmmHeapInitialized = true;
    vmmHeapSize = states->memoryStates->symmMemMgr->GetVMMHeapSize();
    states->memoryStates->vmmHeapVirtualSize = vmmHeapSize;
    states->memoryStates->vmmHeapChunkSize = states->memoryStates->symmMemMgr->GetVMMChunkSize();
    states->memoryStates->vmmHeapObj = states->memoryStates->symmMemMgr->GetVMMHeapObj();
    states->memoryStates->vmmHeapBaseAddr = states->memoryStates->vmmHeapObj.cpu->localPtr;

    // Initialize VA Manager for VMM heap to enable memory reuse
    // Pass granularity (chunkSize) to ensure VA blocks don't cross physical memory boundaries
    states->memoryStates->symmMemMgr->InitHeapVAManager(
        reinterpret_cast<uintptr_t>(states->memoryStates->vmmHeapBaseAddr), vmmHeapSize,
        states->memoryStates->vmmHeapChunkSize);

    MORI_SHMEM_TRACE(
        "VMM heap VA Manager initialized: base={}, size={} bytes, granularity={} bytes",
        states->memoryStates->vmmHeapBaseAddr, vmmHeapSize, states->memoryStates->vmmHeapChunkSize);
    MORI_SHMEM_INFO("VMM heap initialized successfully");
    return true;
  } else {
    MORI_SHMEM_INFO("Failed to initialize VMM heap, will fallback to static heap");
    return false;
  }
}

/* ---------------------------------------------------------------------------------------------- */
/*                                   Memory States Initialization                                */
/* ---------------------------------------------------------------------------------------------- */

void MemoryStatesInit(ShmemStates* states) {
  application::Context* context = states->rdmaStates->commContext;

  // Create memory management objects
  states->memoryStates = new MemoryStates();
  states->memoryStates->symmMemMgr =
      new application::SymmMemManager(*states->bootStates->bootNet, *context);
  // No RDMA device, no memory regions: P2P and SDMA address peers without them.
  if (application::RdmaDeviceContext* rdma = context->GetRdmaDeviceContext())
    states->memoryStates->mrMgr = new application::RdmaMemoryRegionManager(*rdma);

  // Handle Isolation mode (no heap allocation needed)
  if (states->mode == ShmemMode::Isolation) {
    MORI_SHMEM_INFO("Running in isolation mode (no heap allocation)");
    return;
  }

  // Configure heap type (applies to both VMM and static heap)
  application::HeapType heapType = ConfigureHeapType();
  states->memoryStates->heapType = heapType;

  // Initialize heap based on mode
  switch (states->mode) {
    case ShmemMode::VMHeap: {
      // Try to initialize VMM heap
      bool vmmSuccess = TryInitializeVMMHeap(states, heapType);
      if (vmmSuccess) {
        return;  // VMM heap initialized successfully
      }
      // Fallback to static heap if VMM initialization failed
      MORI_SHMEM_INFO("Falling back to static heap mode");
      states->mode = ShmemMode::StaticHeap;
      // Fall through to StaticHeap case
      [[fallthrough]];
    }

    case ShmemMode::StaticHeap: {
      InitializeStaticHeap(states, heapType);
      break;
    }

    default: {
      MORI_SHMEM_ERROR("Unknown heap mode: {}", static_cast<int>(states->mode));
      throw std::runtime_error("Unknown heap mode");
    }
  }
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      GPU States Initialization                                */
/* ---------------------------------------------------------------------------------------------- */

// Copy transport types to GPU device memory
static void CopyTransportTypesToGpu(ShmemStates* states) {
  GpuStates* gpuStates = &states->gpuStates;
  int worldSize = states->bootStates->worldSize;

  HIP_RUNTIME_CHECK(
      hipMalloc(&gpuStates->transportTypes, sizeof(application::TransportType) * worldSize));
  HIP_RUNTIME_CHECK(hipMemcpy(
      gpuStates->transportTypes, states->rdmaStates->commContext->GetTransportTypes().data(),
      sizeof(application::TransportType) * worldSize, hipMemcpyHostToDevice));
}

// Copy RDMA endpoints to GPU device memory
static void CopyRdmaEndpointsToGpu(ShmemStates* states) {
  GpuStates* gpuStates = &states->gpuStates;
  if (!states->rdmaStates->commContext->RdmaTransportEnabled()) {
    return;
  }

  size_t numEndpoints = static_cast<size_t>(gpuStates->worldSize) * gpuStates->numQpPerPe;

  // Allocate and copy endpoints.
  // Convert from host-side application::RdmaEndpoint (which contains ibverbs handles and QP
  // connection parameters unused by device kernels) to the GPU-side ShmemRdmaEndpoint that
  // only contains the fields device kernels actually access.
  HIP_RUNTIME_CHECK(hipMalloc(&gpuStates->rdmaEndpoints, sizeof(ShmemRdmaEndpoint) * numEndpoints));
  {
    const auto& hostEndpoints = states->rdmaStates->commContext->GetRdmaEndpoints();
    std::vector<ShmemRdmaEndpoint> shmemEndpoints(numEndpoints);
    for (size_t i = 0; i < numEndpoints; i++) {
      shmemEndpoints[i].vendorId = hostEndpoints[i].vendorId;
      shmemEndpoints[i].qpn = hostEndpoints[i].handle.qpn;
      shmemEndpoints[i].wqHandle = hostEndpoints[i].wqHandle;
      shmemEndpoints[i].cqHandle = hostEndpoints[i].cqHandle;
      shmemEndpoints[i].atomicIbuf = hostEndpoints[i].atomicIbuf;
    }
    HIP_RUNTIME_CHECK(hipMemcpy(gpuStates->rdmaEndpoints, shmemEndpoints.data(),
                                sizeof(ShmemRdmaEndpoint) * numEndpoints, hipMemcpyHostToDevice));
  }

  // Allocate and initialize endpoint locks
  size_t lockSize = numEndpoints * sizeof(uint32_t);
  HIP_RUNTIME_CHECK(hipMalloc(&gpuStates->endpointLock, lockSize));
  HIP_RUNTIME_CHECK(hipMemset(gpuStates->endpointLock, 0, lockSize));
}

// Configure heap information for GPU based on current heap mode
static void ConfigureHeapInfoForGpu(ShmemStates* states) {
  GpuStates* gpuStates = &states->gpuStates;
  gpuStates->useVMMHeap = states->memoryStates->useVMMHeap;

  switch (states->mode) {
    case ShmemMode::Isolation: {
      // No heap in isolation mode
      gpuStates->heapBaseAddr = 0;
      gpuStates->heapEndAddr = 0;
      gpuStates->heapObj = nullptr;
      gpuStates->vmmChunkSizeShift = 0;
      MORI_SHMEM_TRACE("Isolation mode: no heap info for GPU");
      break;
    }

    case ShmemMode::VMHeap: {
      // VMM heap mode (check if actually initialized)
      if (states->memoryStates->useVMMHeap && states->memoryStates->vmmHeapInitialized) {
        uintptr_t heapBase = reinterpret_cast<uintptr_t>(states->memoryStates->vmmHeapBaseAddr);
        gpuStates->heapBaseAddr = heapBase;
        gpuStates->heapEndAddr = heapBase + states->memoryStates->vmmHeapVirtualSize;
        gpuStates->heapObj = states->memoryStates->vmmHeapObj.gpu;
        gpuStates->vmmChunkSizeShift =
            static_cast<uint8_t>(__builtin_ctzll(states->memoryStates->vmmHeapChunkSize));

        MORI_SHMEM_TRACE(
            "VMM heap configured for GPU: base=0x{:x}, end=0x{:x}, size={} bytes, "
            "chunkSize={} (shift={}), heapObj=0x{:x}",
            gpuStates->heapBaseAddr, gpuStates->heapEndAddr,
            gpuStates->heapEndAddr - gpuStates->heapBaseAddr,
            states->memoryStates->vmmHeapChunkSize, gpuStates->vmmChunkSizeShift,
            reinterpret_cast<uintptr_t>(gpuStates->heapObj));
      } else {
        MORI_SHMEM_ERROR("VMM heap mode but heap not properly initialized");
      }
      break;
    }

    case ShmemMode::StaticHeap: {
      // Static heap mode (single contiguous allocation)
      if (states->memoryStates->staticHeapObj.IsValid()) {
        uintptr_t heapBase = reinterpret_cast<uintptr_t>(states->memoryStates->staticHeapBasePtr);
        gpuStates->heapBaseAddr = heapBase;
        gpuStates->heapEndAddr = heapBase + states->memoryStates->staticHeapSize;
        gpuStates->heapObj = states->memoryStates->staticHeapObj.gpu;
        gpuStates->vmmChunkSizeShift = 0;  // No chunking

        MORI_SHMEM_TRACE(
            "Static heap configured for GPU: base=0x{:x}, end=0x{:x}, size={} bytes, "
            "heapObj=0x{:x}",
            gpuStates->heapBaseAddr, gpuStates->heapEndAddr,
            gpuStates->heapEndAddr - gpuStates->heapBaseAddr,
            reinterpret_cast<uintptr_t>(gpuStates->heapObj));
      } else {
        MORI_SHMEM_ERROR("Static heap mode but heap object is invalid");
      }
      break;
    }

    default: {
      MORI_SHMEM_ERROR("Unknown heap mode: {}", static_cast<int>(states->mode));
      break;
    }
  }
}

// Allocate internal synchronization memory for device barriers
static bool AllocateInternalSync(ShmemStates* states) {
  GpuStates* gpuStates = &states->gpuStates;
  constexpr size_t MORI_INTERNAL_SYNC_SIZE = 128 * sizeof(uint64_t);
  constexpr size_t ALIGNMENT = 256;
  void* syncPtr = nullptr;

  switch (states->mode) {
    case ShmemMode::StaticHeap: {
      uintptr_t allocAddr = states->memoryStates->symmMemMgr->GetHeapVAManager()->Allocate(
          MORI_INTERNAL_SYNC_SIZE, ALIGNMENT);
      if (allocAddr == 0) {
        MORI_SHMEM_ERROR("Out of static heap memory for internal sync buffer!");
      } else {
        syncPtr = reinterpret_cast<void*>(allocAddr);
        states->memoryStates->symmMemMgr->RegisterStaticHeapSubRegion(
            syncPtr, MORI_INTERNAL_SYNC_SIZE, &states->memoryStates->staticHeapObj);
      }
      break;
    }

    case ShmemMode::VMHeap: {
      application::SymmMemObjPtr syncObj = states->memoryStates->symmMemMgr->VMMAllocChunk(
          MORI_INTERNAL_SYNC_SIZE, states->memoryStates->heapType);
      if (syncObj.IsValid()) {
        syncPtr = syncObj.cpu->localPtr;
      } else {
        MORI_SHMEM_ERROR("Failed to allocate internal sync buffer from VMM heap!");
      }
      break;
    }

    case ShmemMode::Isolation: {
      application::SymmMemObjPtr syncObj =
          states->memoryStates->symmMemMgr->Malloc(MORI_INTERNAL_SYNC_SIZE);
      if (syncObj.IsValid()) {
        syncPtr = syncObj.cpu->localPtr;
      } else {
        MORI_SHMEM_ERROR("Failed to allocate internal sync buffer in isolation mode!");
      }
      break;
    }

    default:
      MORI_SHMEM_ERROR("Unknown ShmemMode for internal sync allocation: {}",
                       static_cast<int>(states->mode));
      break;
  }

  if (syncPtr == nullptr) return false;
  gpuStates->internalSyncPtr = reinterpret_cast<uint64_t*>(syncPtr);
  HIP_RUNTIME_CHECK(hipMemset(gpuStates->internalSyncPtr, 0, MORI_INTERNAL_SYNC_SIZE));
  MORI_SHMEM_TRACE("Internal sync pointer allocated at 0x{:x} (mode={})",
                   reinterpret_cast<uintptr_t>(gpuStates->internalSyncPtr),
                   static_cast<int>(states->mode));
  return true;
}

static void FinalizeInternalSync(const ShmemStates* states) {
  if (states->gpuStates.internalSyncPtr == nullptr) {
    return;
  }

  void* syncPtr = reinterpret_cast<void*>(states->gpuStates.internalSyncPtr);
  switch (states->mode) {
    case ShmemMode::StaticHeap: {
      states->memoryStates->symmMemMgr->DeregisterStaticHeapSubRegion(syncPtr);
      states->memoryStates->symmMemMgr->GetHeapVAManager()->Free(
          reinterpret_cast<uintptr_t>(syncPtr));
      break;
    }
    case ShmemMode::VMHeap: {
      states->memoryStates->symmMemMgr->VMMFreeChunk(syncPtr);
      break;
    }
    case ShmemMode::Isolation: {
      states->memoryStates->symmMemMgr->Free(syncPtr);
      break;
    }
    default:
      break;
  }
  MORI_SHMEM_TRACE("Internal sync memory freed (mode={})", static_cast<int>(states->mode));
}

// CopyGpuStatesToDevice is in runtime.cpp

// Collective. The largest message every PE's ports accept, up to MAX_RDMA_MSG_SIZE.
static uint32_t AgreeMaxRdmaMsgSize(ShmemStates* states) {
  const application::Context* ctx = states->rdmaStates->commContext;
  uint32_t limit = MAX_RDMA_MSG_SIZE;
  auto capToDevice = [&](application::RdmaDeviceContext* dev) {
    const ibv_port_attr* port =
        dev->GetRdmaDevice()->GetPortAttr(ctx->GetRdmaEndpointConfig().portId);
    if (port != nullptr) limit = CapToPortMsgSize(limit, port->max_msg_sz);
  };
  if (ctx->RdmaTransportEnabled()) capToDevice(ctx->GetRdmaDeviceContext());
  for (const auto& dev : ctx->GetAllRdmaDeviceContexts()) capToDevice(dev.get());

  std::vector<uint32_t> all(states->bootStates->worldSize);
  states->bootStates->bootNet->Allgather(&limit, all.data(), sizeof(limit));
  return *std::min_element(all.begin(), all.end());
}

// Returns false on every PE when any PE could not set up its GPU states.
static bool GpuStateInit(ShmemStates* states) {
  // Initialize basic GPU states (in-place, no heap alloc)
  states->gpuStates = {};
  states->gpuStates.rank = states->bootStates->rank;
  states->gpuStates.worldSize = states->bootStates->worldSize;
  states->gpuStates.numQpPerPe = states->rdmaStates->commContext->GetNumQpPerPe();
  states->gpuStates.maxRdmaMsgSize = AgreeMaxRdmaMsgSize(states);

  // Check if IBGDA proxy mode is requested
  if (states->rdmaStates->commContext->IsProxyEnabled()) {
    MORI_SHMEM_INFO("Rank {}: CPU host proxy RDMA mode enabled", states->bootStates->rank);
    // Determine number of NICs for per-NIC ring allocation
    int numNics = 1;
    if (states->rdmaStates && states->rdmaStates->commContext) {
      numNics =
          static_cast<int>(states->rdmaStates->commContext->GetAllRdmaDeviceContexts().size());
      if (numNics < 1) numNics = 1;
      if (numNics > core::PROXY_MAX_NICS) numNics = core::PROXY_MAX_NICS;
    }

    // Allocate one ProxyRing per NIC. Each ring has its own gpu_head so
    // GPU warps targeting different NICs don't contend on the same atomic.
    // proxyRingsHost[] keeps the host pointer for the CPU proxy thread and cleanup.
    // gpuStates.proxyRings[] stores the GPU device pointer for the GPU kernels.
    int allocated = 0;
    for (int n = 0; n < numNics; n++) {
      void* ringPtr = nullptr;
      int allocErr = posix_memalign(&ringPtr, 4096, sizeof(core::ProxyRing));
      if (allocErr == 0 && ringPtr) {
        auto* ring = static_cast<core::ProxyRing*>(ringPtr);
        hipError_t regErr = hipHostRegister(ring, sizeof(core::ProxyRing),
                                            hipHostRegisterMapped | hipHostRegisterPortable);
        if (regErr == hipSuccess) {
          memset(ring, 0, sizeof(core::ProxyRing));
          proxyRingsHost[n] = ring;
          void* ringDev = nullptr;
          hipHostGetDevicePointer(&ringDev, ring, 0);
          states->gpuStates.proxyRings[n] = ringDev ? static_cast<core::ProxyRing*>(ringDev) : ring;
          allocated++;
        } else {
          free(ringPtr);
        }
      }
    }
    states->gpuStates.numProxyRings = allocated;
    states->gpuStates.numNics = numNics;
    states->gpuStates.localGpuIdx = states->gpuStates.rank % numNics;
    MORI_SHMEM_INFO("Proxy: {} rings allocated for {} NICs, localGpuIdx={}", allocated, numNics,
                    states->gpuStates.localGpuIdx);

    // Copy transport types to GPU — override RDMA → PROXY for inter-node peers
    int worldSize = states->bootStates->worldSize;
    std::vector<application::TransportType> types(
        states->rdmaStates->commContext->GetTransportTypes().begin(),
        states->rdmaStates->commContext->GetTransportTypes().end());
    for (int i = 0; i < worldSize; i++) {
      if (types[i] == application::TransportType::RDMA)
        types[i] = application::TransportType::PROXY;
    }
    HIP_RUNTIME_CHECK(hipMalloc(&states->gpuStates.transportTypes,
                                sizeof(application::TransportType) * worldSize));
    HIP_RUNTIME_CHECK(hipMemcpy(states->gpuStates.transportTypes, types.data(),
                                sizeof(application::TransportType) * worldSize,
                                hipMemcpyHostToDevice));
  } else {
    // Copy communication metadata to GPU
    CopyTransportTypesToGpu(states);
  }
  CopyRdmaEndpointsToGpu(states);

  // Configure heap information for GPU access
  ConfigureHeapInfoForGpu(states);

  // Allocate internal synchronization memory for device barriers
  int ok = AllocateInternalSync(states) ? 1 : 0;
  int worldSize = states->bootStates->worldSize;
  std::vector<int> allOk(worldSize);
  states->bootStates->bootNet->Allgather(&ok, allOk.data(), sizeof(int));
  for (int pe = 0; pe < worldSize; ++pe) {
    if (allOk[pe] == 0) {
      MORI_SHMEM_ERROR("Rank {}: internal sync buffer allocation failed on PE {}",
                       states->bootStates->rank, pe);
      return false;
    }
  }

  // Copy complete state to device
  CopyGpuStatesToDevice(states);
  return true;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Shmem Mode Configuration                                 */
/* ---------------------------------------------------------------------------------------------- */

// Determine and configure shmem mode from environment variable
static ShmemMode ConfigureShmemMode() {
  const char* modeEnv = std::getenv("MORI_SHMEM_MODE");

  if (!modeEnv) {
    MORI_SHMEM_INFO("MORI_SHMEM_MODE not set, defaulting to static heap mode");
    return ShmemMode::StaticHeap;
  }

  std::string modeStr(modeEnv);

  if (modeStr == "isolation" || modeStr == "ISOLATION") {
    MORI_SHMEM_INFO("Shmem mode: Isolation");
    return ShmemMode::Isolation;
  } else if (modeStr == "static_heap" || modeStr == "STATIC_HEAP") {
    MORI_SHMEM_INFO("Shmem mode: Static Heap");
    return ShmemMode::StaticHeap;
  } else if (modeStr == "vmm_heap" || modeStr == "VMM_HEAP") {
    MORI_SHMEM_INFO("Shmem mode: VMM Heap");
    return ShmemMode::VMHeap;
  } else {
    MORI_SHMEM_WARN("Unknown MORI_SHMEM_MODE '{}', defaulting to static heap", modeStr);
    return ShmemMode::StaticHeap;
  }
}

// Initialize bootstrap states from bootstrap network
static void InitializeBootStates(ShmemStates* states, application::BootstrapNetwork* bootNet) {
  states->bootStates = new BootStates();
  states->bootStates->bootNet = bootNet;
  states->bootStates->bootNet->Initialize();
  states->bootStates->rank = states->bootStates->bootNet->GetLocalRank();
  states->bootStates->worldSize = states->bootStates->bootNet->GetWorldSize();

  MORI_SHMEM_TRACE("Bootstrap initialized: rank={}, worldSize={}", states->bootStates->rank,
                   states->bootStates->worldSize);

#ifdef MORI_MULTITHREAD_SUPPORT
  // Record rank → device mapping so FFI / custom-call handlers (XLA, etc.)
  // running on framework worker threads can route to the right ShmemStates.
  // We capture the current device of the calling user thread (which already
  // did hipSetDevice() before ShmemInit per the SPMT contract).
  int dev = -1;
  if (hipGetDevice(&dev) == hipSuccess && dev >= 0) {
    ShmemStatesSingleton::RegisterRankDevice(states->bootStates->rank, dev);
    MORI_SHMEM_TRACE("Registered rank {} -> device {}", states->bootStates->rank, dev);
  }
#endif
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Main Initialization                                      */
/* ---------------------------------------------------------------------------------------------- */

static void TeardownStates(ShmemStates* states);

int ShmemInit(application::BootstrapNetwork* bootNet) {
  ShmemStates* states = ShmemStatesSingleton::GetInstance();

  if (states->status == ShmemStatesStatus::Initialized) {
    MORI_SHMEM_INFO("Shmem already initialized, skipping");
    delete bootNet;
    return 0;
  }

  // Pin this thread to its GPU's NUMA-local CPUs before any buffer allocation or
  // worker-thread spawn below (new threads inherit the affinity). This is the
  // single bind site for the shmem/EP path: every init entry funnels here, and
  // per the SPMT contract the caller has already hipSetDevice()'d its GPU, so the
  // calling thread's current device is the rank's GPU in both one-rank-per-GPU
  // and SPMT (one process, one such thread per GPU) layouts.
  application::BindCallingThreadToGpuNumaOnce();

  // Configure shmem mode
  states->mode = ConfigureShmemMode();

  // Initialize all subsystems
  InitializeBootStates(states, bootNet);
  RdmaStatesInit(states);
  MemoryStatesInit(states);
  if (!GpuStateInit(states)) {
    // Every PE unwinds; objects still live are released locally with the heap.
    TeardownStates(states);
    MORI_SHMEM_ERROR("Shmem initialization failed");
    return -1;
  }

  // Start per-NIC proxy threads if proxy mode is enabled
  if (states->rdmaStates->commContext->IsProxyEnabled() && states->gpuStates.numProxyRings > 0) {
    auto* ctx = states->rdmaStates->commContext;
    const auto& hostEndpoints = ctx->GetRdmaEndpoints();
    int numNics = states->gpuStates.numNics;
    int numQpPerPe = ctx->GetNumQpPerPe();
    const auto& perNicLkeys = states->memoryStates->symmMemMgr->perNicLkeys;
    const auto& perNicRkeys = states->memoryStates->symmMemMgr->perNicPeerRkeys;
    int myLocalGpu = states->gpuStates.localGpuIdx;
    int gpuId = states->gpuStates.rank % numNics;

    for (int n = 0; n < numNics; n++) {
      if (!states->gpuStates.proxyRings[n]) continue;

      // Build QP vector for this NIC only (full size, nulls for other NICs' QPs)
      std::vector<core::ProxyQpHandle> nicQps(hostEndpoints.size());
      int nicQpCount = 0;
      for (size_t i = 0; i < hostEndpoints.size(); i++) {
        if (hostEndpoints[i].ibvHandle.qp != nullptr) {
          int pe = i / numQpPerPe;
          int peerLocalGpu = pe % numNics;
          int nicIdx = (numNics > 1) ? (std::max(myLocalGpu, peerLocalGpu) % numNics) : 0;
          if (nicIdx != n) continue;
          uint32_t lkey = (nicIdx < (int)perNicLkeys.size()) ? perNicLkeys[nicIdx] : 0;
          uint32_t rkey = 0;
          if (nicIdx < (int)perNicRkeys.size() && pe < (int)perNicRkeys[nicIdx].size()) {
            rkey = perNicRkeys[nicIdx][pe];
          }
          bool nativeAtomics =
              (hostEndpoints[i].vendorId == application::RdmaDeviceVendorId::Mellanox);
          nicQps[i] = {hostEndpoints[i].ibvHandle.qp,
                       hostEndpoints[i].ibvHandle.cq,
                       lkey,
                       rkey,
                       hostEndpoints[i].ibvHandle.recvBuf,
                       hostEndpoints[i].ibvHandle.recvLkey,
                       hostEndpoints[i].ibvHandle.recvCount,
                       nativeAtomics};
          nicQpCount++;
        }
      }
      if (nicQpCount > 0) {
        auto thread = std::make_unique<core::ProxyThread>();
        thread->Init(static_cast<core::ProxyRing*>(proxyRingsHost[n]), std::move(nicQps), gpuId,
                     states->gpuStates.heapBaseAddr, states->gpuStates.heapEndAddr);
        thread->Start();
        proxyThreads.push_back(std::move(thread));
      }
    }
  }

  static std::atomic<uint64_t> lastSessionId{0};
  states->sessionId = ++lastSessionId;
  states->status = ShmemStatesStatus::Initialized;
  MORI_SHMEM_INFO("Shmem initialization completed");
  return 0;
}

bool ShmemIsInitialized() {
  return ShmemStatesSingleton::GetInstance()->status == ShmemStatesStatus::Initialized;
}

uint64_t ShmemSessionId() {
  ShmemStates* states = ShmemStatesSingleton::GetInstance();
  return states->status == ShmemStatesStatus::Initialized ? states->sessionId : 0;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Finalization Helpers                                     */
/* ---------------------------------------------------------------------------------------------- */

static void FinalizeGpuStates(ShmemStates* states) {
  // Shutdown all per-NIC proxy threads before freeing rings
  for (auto& t : proxyThreads) {
    if (t) t->Shutdown();
  }
  proxyThreads.clear();
  for (int n = 0; n < core::PROXY_MAX_NICS; n++) {
    if (proxyRingsHost[n]) {
      hipHostUnregister(proxyRingsHost[n]);
      free(proxyRingsHost[n]);
      proxyRingsHost[n] = nullptr;
      states->gpuStates.proxyRings[n] = nullptr;
    }
  }

  (void)hipDeviceSynchronize();
  (void)hipGetLastError();
  HIP_RUNTIME_CHECK(hipFree(states->gpuStates.transportTypes));
  HIP_RUNTIME_CHECK(hipFree(states->gpuStates.rdmaEndpoints));
  FinalizeRuntime(states);
  MORI_SHMEM_TRACE("GPU states finalized");
}

// Clean up VMM heap
static void FinalizeVMMHeap(ShmemStates* states) {
  MORI_SHMEM_TRACE("Finalizing VMM heap");
  states->memoryStates->symmMemMgr->FinalizeVMMHeap();
}

// Clean up static heap
static void FinalizeStaticHeap(ShmemStates* states) {
  MORI_SHMEM_TRACE("Finalizing static heap");

  // Releases what registration set up: the RDMA region, the peers' IPC mappings, the SDMA
  // resources and the metadata. Sub-regions still live are released after, with the manager.
  states->memoryStates->symmMemMgr->DeregisterHeapObj(states->memoryStates->staticHeapObj);
  states->memoryStates->staticHeapObj = application::SymmMemObjPtr{};

  // Free the actual heap memory
  HIP_RUNTIME_CHECK(hipFree(states->memoryStates->staticHeapBasePtr));
}

// Clean up heap based on mode
static void FinalizeHeap(ShmemStates* states) {
  if (states->mode == ShmemMode::Isolation) {
    MORI_SHMEM_TRACE("Isolation mode: no heap to finalize");
    return;
  }

  if (states->memoryStates->useVMMHeap && states->memoryStates->vmmHeapInitialized) {
    FinalizeVMMHeap(states);
  } else if (states->memoryStates->staticHeapObj.IsValid()) {
    FinalizeStaticHeap(states);
  }
}

// Clean up all shmem states
static void FinalizeAllStates(ShmemStates* states) {
  // Memory states
  delete states->memoryStates->symmMemMgr;
  delete states->memoryStates->mrMgr;
  delete states->memoryStates;

  // RDMA states
  delete states->rdmaStates->commContext;
  delete states->rdmaStates;

  // Bootstrap states
  states->bootStates->bootNet->Finalize();
  delete states->bootStates->bootNet;
  delete states->bootStates;

  MORI_SHMEM_TRACE("All states finalized");
}

// Everything after the internal sync buffer, also used to unwind a failed init.
static void TeardownStates(ShmemStates* states) {
  FinalizeGpuStates(states);

  // The static heap and the GPU-side RDMA rings freed below are uncached memory.
  int device = -1;
  HIP_RUNTIME_CHECK(hipGetDevice(&device));
  application::FlushL2BeforeFree(device);
  FinalizeHeap(states);
  FinalizeAllStates(states);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Main Finalization                                        */
/* ---------------------------------------------------------------------------------------------- */

int ShmemFinalize() {
  ShmemStates* states = ShmemStatesSingleton::GetInstance();
  states->CheckStatusValid();

  MORI_SHMEM_TRACE("Starting shmem finalization");

  // Clean up in reverse order of initialization.
  // FinalizeInternalSync MUST run before FinalizeGpuStates: the latter clears
  // states->gpuStates (incl. internalSyncPtr), which would make
  // FinalizeInternalSync early-return and leak the sync memory.
  FinalizeInternalSync(states);
  TeardownStates(states);
  UnloadShmemModule(states);

  // Reset to New so the slot can be reused (e.g. SPMT test suites that run
  // multiple init/finalize cycles in the same process on the same GPU).
  states->status = ShmemStatesStatus::New;
  MORI_SHMEM_INFO("Shmem finalization completed");
  return 0;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Other Initialization APIs                                */
/* ---------------------------------------------------------------------------------------------- */

#ifdef MORI_WITH_MPI
int ShmemMpiInit(MPI_Comm mpiComm) {
  return ShmemInit(new application::MpiBootstrapNetwork(mpiComm));
}

int ShmemInit() { return ShmemMpiInit(MPI_COMM_WORLD); }
#endif

// Query APIs, Module Init, Barriers are in runtime.cpp

/* ---------------------------------------------------------------------------------------------- */
/*                                      UniqueId-based Initialization                            */
/* ---------------------------------------------------------------------------------------------- */

// Generate a unique ID for socket-based bootstrap
int ShmemGetUniqueId(mori_shmem_uniqueid_t* uid) {
  if (uid == nullptr) {
    MORI_SHMEM_ERROR("ShmemGetUniqueId - invalid input argument");
    return -1;
  }

  try {
    const char* ifname = std::getenv("MORI_SOCKET_IFNAME");
    application::UniqueId socket_uid;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> port_dis(10000, 60000);

    constexpr int kMaxPortRetries = 20;
    bool port_found = false;

    for (int attempt = 0; attempt < kMaxPortRetries; attempt++) {
      int random_port = port_dis(gen);

      int probe_fd = socket(AF_INET, SOCK_STREAM, 0);
      if (probe_fd < 0) continue;

      int opt = 1;
      setsockopt(probe_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

      struct sockaddr_in probe_addr{};
      probe_addr.sin_family = AF_INET;
      probe_addr.sin_port = htons(random_port);
      probe_addr.sin_addr.s_addr = htonl(INADDR_ANY);

      if (bind(probe_fd, reinterpret_cast<struct sockaddr*>(&probe_addr), sizeof(probe_addr)) ==
          0) {
        close(probe_fd);

        if (ifname) {
          socket_uid = application::SocketBootstrapNetwork::GenerateUniqueIdWithInterface(
              ifname, random_port);
          MORI_SHMEM_TRACE("Generated UniqueId with specified interface: {} (port {})", ifname,
                           random_port);
        } else {
          socket_uid =
              application::SocketBootstrapNetwork::GenerateUniqueIdWithLocalAddr(random_port);
          std::string localAddr = application::SocketBootstrapNetwork::GetLocalNonLoopbackAddress();
          MORI_SHMEM_TRACE("Generated UniqueId with auto-detected interface: {} (port {})",
                           localAddr, random_port);
        }
        port_found = true;
        break;
      }

      close(probe_fd);
      MORI_SHMEM_TRACE("Port {} in use, retrying ({}/{})", random_port, attempt + 1,
                       kMaxPortRetries);
    }

    if (!port_found) {
      MORI_SHMEM_ERROR(
          "Failed to find available port after {} attempts. "
          "Try setting MORI_SOCKET_IFNAME=<interface> (e.g. eth0, eno1) "
          "to specify the network interface.",
          kMaxPortRetries);
      return -1;
    }

    static_assert(sizeof(socket_uid) == sizeof(mori_shmem_uniqueid_t),
                  "UniqueId size mismatch between Socket Bootstrap and mori SHMEM");

    std::memcpy(uid->data(), &socket_uid, sizeof(socket_uid));

    return 0;

  } catch (const std::exception& e) {
    MORI_SHMEM_ERROR(
        "ShmemGetUniqueId failed: {}. "
        "Try setting MORI_SOCKET_IFNAME=<interface> (e.g. eth0, eno1) "
        "to specify the network interface for bootstrap communication.",
        e.what());
    return -1;
  }
}

// Configure initialization attributes for UniqueId-based initialization
int ShmemSetAttrUniqueIdArgs(int rank, int nranks, mori_shmem_uniqueid_t* uid,
                             mori_shmem_init_attr_t* attr) {
  if (uid == nullptr || attr == nullptr) {
    MORI_SHMEM_ERROR("Invalid arguments: uid or attr is null");
    return -1;
  }

  if (rank < 0 || nranks <= 0 || rank >= nranks) {
    MORI_SHMEM_ERROR("Invalid rank={} or nranks={}", rank, nranks);
    return -1;
  }

  // Configure attributes
  attr->rank = rank;
  attr->nranks = nranks;
  attr->uid = *uid;
  attr->mpi_comm = nullptr;  // Not using MPI

  return 0;
}

// Initialize shmem with custom attributes (UniqueId or MPI)
int ShmemInitAttr(unsigned int flags, mori_shmem_init_attr_t* attr) {
  // Validate arguments
  if (attr == nullptr ||
      ((flags != MORI_SHMEM_INIT_WITH_UNIQUEID) && (flags != MORI_SHMEM_INIT_WITH_MPI_COMM))) {
    MORI_SHMEM_ERROR("Invalid arguments");
    return -1;
  }

#ifdef MORI_WITH_MPI
  // MPI-based initialization
  if (flags == MORI_SHMEM_INIT_WITH_MPI_COMM) {
    if (attr->mpi_comm == nullptr) {
      MORI_SHMEM_ERROR("MPI_Comm is null");
      return -1;
    }
    int result = ShmemMpiInit(*reinterpret_cast<MPI_Comm*>(attr->mpi_comm));
    return (result == 0) ? 0 : -1;
  }
#else
  if (flags == MORI_SHMEM_INIT_WITH_MPI_COMM) {
    MORI_SHMEM_ERROR("MPI support is not enabled. Rebuild with -DWITH_MPI=ON.");
    return -1;
  }
#endif

  // UniqueId-based initialization
  if (flags == MORI_SHMEM_INIT_WITH_UNIQUEID) {
    // Validate rank parameters
    if (attr->nranks <= 0 || attr->rank < 0 || attr->rank >= attr->nranks) {
      MORI_SHMEM_ERROR("Invalid rank={} or nranks={}", attr->rank, attr->nranks);
      return -1;
    }

    try {
      // Convert UniqueId and create bootstrap network
      application::UniqueId socket_uid;
      std::memcpy(&socket_uid, attr->uid.data(), sizeof(socket_uid));

      auto socket_bootstrap = std::make_unique<application::SocketBootstrapNetwork>(
          socket_uid, attr->rank, attr->nranks);

      MORI_SHMEM_TRACE("Socket Bootstrap created - rank={}, nranks={}", attr->rank, attr->nranks);

      // Initialize shmem
      int result = ShmemInit(socket_bootstrap.release());
      if (result != 0) {
        MORI_SHMEM_ERROR("ShmemInit failed with code {}", result);
        return -1;
      }

      MORI_SHMEM_TRACE("Successfully initialized with UniqueId");
      return 0;

    } catch (const std::exception& e) {
      MORI_SHMEM_ERROR(
          "UniqueId initialization failed: {}. "
          "Try setting MORI_SOCKET_IFNAME=<interface> (e.g. eth0, eno1) "
          "to specify the network interface for bootstrap communication.",
          e.what());
      return -1;
    }
  }

  return -1;
}

}  // namespace shmem
}  // namespace mori
