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
#pragma once

// VMMChunkKey, HeapType, SymmMemObj, SymmMemObjPtr, RdmaMemoryRegion are defined in
// application_device_types.hpp so that device (HIP/CUDA) compilation units can include
// them without pulling in STL or ibverbs headers.
#include <hip/hip_runtime_api.h>
#include <stdint.h>

#include <map>
#include <set>
#include <unordered_map>
#include <vector>

#include "mori/application/application_device_types.hpp"
#include "mori/application/bootstrap/bootstrap.hpp"
#include "mori/application/context/context.hpp"
#include "mori/application/memory/va_manager.hpp"
#include "mori/application/transport/sdma/anvil.hpp"
#include "mori/application/transport/transport.hpp"
#include "mori/hip_compat.hpp"

namespace mori {
namespace application {

class SymmMemManager {
 public:
  // Constructor and Destructor
  SymmMemManager(BootstrapNetwork& bootNet, Context& context);
  ~SymmMemManager();

  // Basic Memory Allocation (Isolation Mode)
  SymmMemObjPtr HostMalloc(size_t size, size_t alignment = sysconf(_SC_PAGE_SIZE));
  void HostFree(void* localPtr);
  SymmMemObjPtr Malloc(size_t size);
  SymmMemObjPtr ExtMallocWithFlags(size_t size, unsigned int flags);
  void Free(void* localPtr);
  // ``rdmaRegister=false`` skips the ibv_reg_mr step for buffers only ever
  // accessed intra-node via P2P/SDMA (XGMI) and never targeted by RDMA. Avoids
  // the ionic single-MR limit for large SDMA-only transits (the hierarchical
  // AllGather's node-block, up to _max_bytes/GiB). The collective rkey Allgather
  // still runs (rkey=0) so init stays in lockstep across PEs.
  SymmMemObjPtr RegisterSymmMemObj(void* localPtr, size_t size, bool heap_begin = false,
                                   bool rdmaRegister = true);
  // Registering a pointer already in the pool returns its object. The first DeregisterSymmMemObj
  // releases it, however many times it was registered. Heap allocations stay until their free.
  void DeregisterSymmMemObj(void* localPtr);
  // The static heap is registered outside the pool (heap_begin): release it like a pool object.
  void DeregisterHeapObj(SymmMemObjPtr heapObj);

  // Static Heap Operations
  SymmMemObjPtr RegisterStaticHeapSubRegion(void* localPtr, size_t size, SymmMemObjPtr* heapObj);
  void DeregisterStaticHeapSubRegion(void* localPtr);

  // VMM Heap Operations
  bool InitializeVMMHeap(size_t virtualSize, size_t chunkSize = 0,
                         HeapType heapType = HeapType::Uncached);
  void FinalizeVMMHeap();
  bool IsVMMSupported() const;
  SymmMemObjPtr VMMAllocChunk(size_t size, HeapType heapType = HeapType::Uncached);
  void VMMFreeChunk(void* localPtr);
  SymmMemObjPtr VMMRegisterSymmMemObj(void* localPtr, size_t size, size_t startChunk,
                                      size_t numChunks);
  void VMMDeregisterSymmMemObj(void* localPtr);
  SymmMemObjPtr GetVMMHeapObj() const { return vmmHeapObj; }
  size_t GetVMMChunkSize() const { return vmmChunkSize; }
  size_t GetVMMHeapSize() const { return vmmVirtualSize; }  // rounded up to whole chunks

  // Per-NIC keys for send-side routing (proxy mode).
  // perNicLkeys[nic] = lkey for MY buffer registered on nic's PD.
  // perNicPeerRkeys[nic][peer] = rkey for peer's buffer registered on nic's PD.
  std::vector<uint32_t> perNicLkeys;
  std::vector<std::vector<uint32_t>> perNicPeerRkeys;

  // Cached heap rkeys — sub-allocations reuse these instead of doing
  // redundant ibv_reg_mr + Allgather for each shmem_malloc.
  uint32_t heapLkey_{0};
  std::vector<uint32_t> heapRkeys_;
  uintptr_t heapAddr_{0};  // the registered static heap
  size_t heapBytes_{0};

  // Common Utilities
  SymmMemObjPtr Get(void* localPtr) const;
  HeapVAManager* GetHeapVAManager() const { return heapVAManager.get(); }
  void InitHeapVAManager(uintptr_t baseAddr, size_t size, size_t granularity = 0) {
    heapVAManager = std::make_unique<HeapVAManager>(baseAddr, size, granularity);
  }

 private:
  // Member Variables
  BootstrapNetwork& bootNet;
  Context& context;
  std::unordered_map<void*, SymmMemObjPtr> memObjPool;
  // How each pool object was registered; the destructor releases it the same way its free path
  // does. Registered: the caller's memory, released by the first deregistration. Malloc/HostMalloc:
  // memory this manager allocated. Heap sub-regions own no IPC mappings, RDMA registrations or SDMA
  // resources. Only the free path releases objects of these kinds.
  enum class ObjKind { Registered, Malloc, HostMalloc, StaticHeapSubRegion, VMM };
  struct ObjInfo {
    ObjKind kind;
    uint64_t key;  // Names the collective registration, the same on every PE
  };
  std::unordered_map<void*, ObjInfo> objInfos;
  SymmMemObjPtr AddToPool(void* localPtr, SymmMemObjPtr obj, ObjKind kind, uint64_t key);
  void DropPoolObj(void* localPtr);
  void ReleaseSymmMemObj(void* localPtr, SymmMemObjPtr memObjPtr);
  void SetupSdmaResources(SymmMemObj* cpuMemObj, SymmMemObj* gpuMemObj);
  void CloseSdmaPeerSignals(SymmMemObj* cpuMemObj);

  // VMM Heap State
  struct VMMChunkInfo {
    hipMemGenericAllocationHandle_t handle;
    int shareableHandle;  // File descriptor for POSIX systems (shared by P2P and RDMA/dmabuf)
    size_t size;          // Chunk size (always equals granularity/vmmChunkSize)
    bool isAllocated;
    int refCount;  // Reference count: how many allocations are using this chunk

    // RDMA registration info (per-chunk, for RDMA transport)
    uint32_t lkey;                    // Local key for RDMA access
    std::vector<uint32_t> peerRkeys;  // Remote keys from all PEs
    bool rdmaRegistered;              // Whether this chunk is RDMA registered

    // P2P mapping tracking: which peers have already mapped this chunk
    std::set<int> mappedPeers;  // Set of peer ranks that have imported and mapped this chunk

    // P2P imported handles tracking: handles imported from other PEs need to be released
    std::map<int, hipMemGenericAllocationHandle_t> importedHandles;  // pe -> imported handle

    VMMChunkInfo()
        : handle(0),
          shareableHandle(-1),
          size(0),
          isAllocated(false),
          refCount(0),
          lkey(0),
          rdmaRegistered(false) {}
  };

  bool vmmInitialized{false};
  void* vmmVirtualBasePtr{nullptr};
  size_t vmmVirtualSize{0};
  size_t vmmChunkSize{0};
  size_t vmmMinChunkSize{0};
  size_t vmmMaxChunks{0};
  std::vector<VMMChunkInfo> vmmChunks;
  std::mutex vmmLock;
  bool vmmRdmaRegistered{false};
  SymmMemObjPtr vmmHeapObj{nullptr, nullptr};
  std::vector<void*> vmmPeerBasePtrs;
  size_t vmmPerPeerSize{0};
  size_t vmmReservedSize{0};  // VA reserved for this PE and its same-node peers

  // VA Manager (used by both VMM and Static heap)
  std::unique_ptr<HeapVAManager> heapVAManager;

  // Helper Functions - InitializeVMMHeap
  size_t DetermineVMMChunkSize(size_t userChunkSize, HeapType heapType);
  size_t CalculateTotalVirtualSize(size_t perPeerSize, int worldSize);
  bool ReserveVirtualAddressSpace(size_t totalSize, size_t chunkSize);
  void SetupPeerBasePointers(int worldSize, int myPe);
  void InitializeChunkTracking();
  SymmMemObjPtr CreateVMMHeapObject(size_t virtualSize, int worldSize, int myPe);

  // Helper Functions - VMMAllocChunk
  uintptr_t AllocateVirtualAddress(size_t size);
  bool VerifyVAConsistency(uintptr_t allocAddr, size_t size, size_t offset, int rank,
                           int worldSize);
  void CleanupAllocatedChunks(size_t startChunk, size_t numToClean);
  void CloseExportedFd(VMMChunkInfo& chunk);
  hipMemAllocationProp ConfigureAllocationProp(HeapType heapType, int deviceId);
  bool AllocateSingleChunk(VMMChunkInfo& chunk, size_t chunkIdx, void* chunkPtr, size_t chunkSize,
                           const hipMemAllocationProp& allocProp, int rank, int currentDev);
  bool ImportPeerChunk(VMMChunkInfo& chunk, size_t chunkIdx, void* peerChunkPtr, size_t chunkSize,
                       int handleValue, int pe, int rank, int currentDev);
  bool RegisterP2PPeerMemory(const std::vector<int>& localShareableHandles, size_t startChunk,
                             size_t chunksNeeded, int rank, int worldSize, int currentDev);
  void RegisterRdmaChunks(size_t startChunk, size_t chunksNeeded, int rank, int worldSize);
};

}  // namespace application
}  // namespace mori
