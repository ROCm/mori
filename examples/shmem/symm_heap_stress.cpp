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

// Symmetric heap stress, every PE against every other PE: puts and gets across VMM chunk
// boundaries, frees while another allocation shares the chunk, registered non-heap buffers, P2P
// pointers, atomics, malloc/free churn, oversized and near-heap-sized allocations (under a 1024
// soft open-file limit) and a second init. Runs in any MORI_SHMEM_MODE and over any transport
// (MORI_DISABLE_P2P=1 for IBGDA, MORI_ENABLE_SDMA=1 for SDMA).
//
// Launch with mpirun, or without MPI (e.g. across nodes) with RANK, WORLD_SIZE, LOCAL_RANK,
// MASTER_ADDR and MASTER_PORT set for each process. Heap mode, size and chunk size are read from
// the library. Exit status is the failed-test count.
#include <mpi.h>
#include <strings.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mori/application/bootstrap/socket_bootstrap.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/shmem/shmem.hpp"

using namespace mori::application;
using namespace mori::shmem;

namespace {

enum Scope { kThread = 0, kWarp = 1, kBlock = 2 };
const char* kScopeName[] = {"thread", "warp", "block"};
constexpr int kBlockDim = 256;

int gMe = 0;
int gNpes = 0;
int gFailedTests = 0;
bool gUseMpi = false;
bool gSdma = false;
bool gP2pOff = false;
int gRank = 0;
int gWs = 1;
// Socket bootstraps for shmem, the test's host barriers and the second init. Even under mpirun:
// finalizing shmem over an MPI bootstrap finalizes MPI.
UniqueId gUids[3];
size_t gChunk = 64ull << 20;
bool gVmm = false;
size_t gHeapBytes = 0;  // 0: isolation mode, no heap
BootstrapNetwork* gBoot = nullptr;
std::vector<std::string> gHosts;

/* ---------------------------------------------------------------------------------------------- */
/*                                             Kernels                                            */
/* ---------------------------------------------------------------------------------------------- */
__host__ __device__ inline uint32_t Pattern(int pe, size_t word, uint32_t salt) {
  return ((static_cast<uint32_t>(pe) + 1) << 24) ^ static_cast<uint32_t>(word) ^
         (salt * 0x9E3779B1u);
}

__global__ void FillKernel(uint32_t* p, size_t words, int pe, size_t wordBase, uint32_t salt) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
    p[i] = Pattern(pe, wordBase + i, salt);
}

// SDMA completes per destination object; its per-PE quiet is a no-op.
__device__ void QuietPut(SymmMemObjPtr dst, int pe) {
  if (IsSdmaPeer(pe)) {
    ShmemQuietThread(pe, dst);
  } else {
    ShmemQuietThread(pe);
  }
}

// Block b puts to PE b: bytes from src+srcOff into dst+dstOff[me] on that PE.
__global__ void PutAllKernel(SymmMemObjPtr dst, const size_t* dstOff, SymmMemObjPtr src,
                             size_t srcOff, size_t bytes, int me, int scope) {
  int pe = blockIdx.x;
  if (pe == me) return;
  size_t d = dstOff[me];
  if (scope == kThread) {
    if (threadIdx.x == 0) ShmemPutMemNbiThread(dst, d, src, srcOff, bytes, pe);
  } else if (scope == kWarp) {
    if (threadIdx.x < warpSize) ShmemPutMemNbiWarp(dst, d, src, srcOff, bytes, pe);
  } else {
    ShmemPutMemNbiBlock(dst, d, src, srcOff, bytes, pe);
  }
  __syncthreads();
  if (threadIdx.x == 0) QuietPut(dst, pe);
}

// Block b gets from PE b: bytes at src+srcOff on that PE into local dst+dstOff[b].
__global__ void GetAllKernel(SymmMemObjPtr dst, const size_t* dstOff, SymmMemObjPtr src,
                             size_t srcOff, size_t bytes, int me, int scope) {
  int pe = blockIdx.x;
  if (pe == me) return;
  size_t d = dstOff[pe];
  if (scope == kThread) {
    if (threadIdx.x == 0) {
      ShmemGetMemNbiThread(dst, d, src, srcOff, bytes, pe);
      ShmemQuietThread(pe);
    }
  } else if (scope == kWarp) {
    if (threadIdx.x < warpSize) {
      ShmemGetMemNbiWarp(dst, d, src, srcOff, bytes, pe);
      if (threadIdx.x == 0) ShmemQuietThread(pe);
    }
  } else {
    ShmemGetMemNbiBlock(dst, d, src, srcOff, bytes, pe);
    __syncthreads();
    if (threadIdx.x == 0) ShmemQuietThread(pe);
  }
}

// Peers in group g add to the counters at off + 16 * g on PE b.
__global__ void AtomicAllKernel(SymmMemObjPtr obj, size_t off, const int* group, int me,
                                bool fetch) {
  int pe = blockIdx.x;
  if (pe == me || threadIdx.x != 0) return;
  size_t o = off + 16 * group[pe];
  ShmemUint64AtomicAddThread(obj, o, 1, pe);
  if (fetch) (void)ShmemUint64AtomicFetchAddThread(obj, o + sizeof(uint64_t), 1, pe);
  ShmemQuietThread(pe);
}

__global__ void PtrP2pKernel(SymmMemObjPtr obj, size_t off, uint64_t* byObj, uint64_t* byAddr,
                             int me, int npes) {
  for (int pe = threadIdx.x; pe < npes; pe += blockDim.x) {
    byObj[pe] = ShmemPtrP2p(obj, off, pe);
    byAddr[pe] = ShmemPtrP2p(reinterpret_cast<uint64_t>(obj->localPtr) + off, me, pe);
  }
}

// The heap the library set up: VMM chunk size (0 for a static heap) and heap bytes.
__global__ void HeapInfoKernel(uint64_t* out) {
  GpuStates* s = GetGlobalGpuStatesPtr();
  out[0] = s->vmmChunkSizeShift ? 1ull << s->vmmChunkSizeShift : 0;
  out[1] = s->heapEndAddr - s->heapBaseAddr;
}

// Writes this PE's pattern into slot `me` of every peer through the given P2P pointers.
__global__ void WriteThroughKernel(const uint64_t* ptrs, int me, int npes, size_t slotWords,
                                   uint32_t salt) {
  int pe = blockIdx.x;
  if (pe == me || pe >= npes || ptrs[pe] == 0) return;
  uint32_t* dst = reinterpret_cast<uint32_t*>(ptrs[pe]) + me * slotWords;
  for (size_t i = threadIdx.x; i < slotWords; i += blockDim.x) dst[i] = Pattern(me, i, salt);
  __threadfence_system();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                          Host helpers                                          */
/* ---------------------------------------------------------------------------------------------- */
void Barrier() { gBoot->Barrier(); }

int SumAll(int v) {
  std::vector<int> all(gNpes);
  gBoot->Allgather(&v, all.data(), sizeof(int));
  int s = 0;
  for (int x : all) s += x;
  return s;
}

void Report(const std::string& name, int localBad) {
  int bad = SumAll(localBad > 0 ? 1 : 0);
  if (gMe == 0)
    printf("%s %s%s\n", bad ? "FAIL" : "PASS", name.c_str(),
           bad ? (" (" + std::to_string(bad) + " PEs)").c_str() : "");
  fflush(stdout);
  if (bad) gFailedTests++;
}

bool SameHost(int pe) { return gHosts[pe] == gHosts[gMe]; }

void Fill(void* p, size_t bytes, int pe, size_t wordBase, uint32_t salt) {
  FillKernel<<<256, kBlockDim>>>(static_cast<uint32_t*>(p), bytes / 4, pe, wordBase, salt);
  HIP_RUNTIME_CHECK(hipGetLastError());
}

// Compares `bytes` at p with PE pe's pattern starting at word wordBase; prints the first mismatch.
int Check(const void* p, size_t bytes, int pe, size_t wordBase, uint32_t salt, const char* what) {
  std::vector<uint32_t> h(bytes / 4);
  HIP_RUNTIME_CHECK(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < h.size(); i++) {
    uint32_t want = Pattern(pe, wordBase + i, salt);
    if (h[i] != want) {
      printf("  PE %d %s from PE %d: word %zu/%zu = 0x%08x, want 0x%08x\n", gMe, what, pe, i,
             h.size(), h[i], want);
      return 1;
    }
  }
  return 0;
}

size_t* DeviceOffsets(const std::vector<size_t>& off) {
  size_t* d = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&d, off.size() * sizeof(size_t)));
  HIP_RUNTIME_CHECK(hipMemcpy(d, off.data(), off.size() * sizeof(size_t), hipMemcpyHostToDevice));
  return d;
}

// Puts or gets `bytes` between every pair of PEs. The source region starts at srcOff in src (so
// it straddles a chunk boundary when srcOff is just below one); slot s of dst starts at dstOff[s].
int Exchange(bool get, SymmMemObjPtr dst, const std::vector<size_t>& dstOff, SymmMemObjPtr src,
             size_t srcOff, size_t bytes, int scope, uint32_t salt) {
  char* dstBase = static_cast<char*>(dst.cpu->localPtr);
  char* srcBase = static_cast<char*>(src.cpu->localPtr);
  for (int s = 0; s < gNpes; s++) HIP_RUNTIME_CHECK(hipMemset(dstBase + dstOff[s], 0, bytes));
  Fill(srcBase + srcOff, bytes, gMe, srcOff / 4, salt);
  size_t* dOff = DeviceOffsets(dstOff);
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  Barrier();
  if (get) {
    GetAllKernel<<<gNpes, kBlockDim>>>(dst, dOff, src, srcOff, bytes, gMe, scope);
  } else {
    PutAllKernel<<<gNpes, kBlockDim>>>(dst, dOff, src, srcOff, bytes, gMe, scope);
  }
  HIP_RUNTIME_CHECK(hipGetLastError());
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  Barrier();
  HIP_RUNTIME_CHECK(hipFree(dOff));
  std::vector<size_t> srcOffAll(gNpes);  // a put lands the sender's words
  gBoot->Allgather(&srcOff, srcOffAll.data(), sizeof(size_t));
  int bad = 0;
  for (int s = 0; s < gNpes && !bad; s++) {
    if (s == gMe) continue;
    bad += Check(dstBase + dstOff[s], bytes, s, (get ? srcOff : srcOffAll[s]) / 4, salt,
                 get ? "get" : "put");
  }
  Barrier();
  return bad;
}

std::vector<int> Scopes(bool get) {
  // SDMA has no block-scope put (it is a no-op); gets fall back to P2P.
  if (gSdma && !get) return {kThread, kWarp};
  return {kThread, kWarp, kBlock};
}

/* ---------------------------------------------------------------------------------------------- */
/*                                              Tests                                             */
/* ---------------------------------------------------------------------------------------------- */
// Transfers that straddle chunk boundaries on both sides, at a different point for each PE.
void TestChunkCrossing() {
  const std::vector<size_t> sizes = {260, (1u << 20) + 12, gChunk + gChunk / 2 + 20};
  for (size_t bytes : sizes) {
    size_t stride = ((bytes + 2 * gChunk) / gChunk) * gChunk;
    void* dst = ShmemMalloc(stride * gNpes);
    void* src = ShmemMalloc(stride);
    if (dst == nullptr || src == nullptr) {
      Report("chunk_crossing alloc " + std::to_string(bytes), 1);
      if (dst) ShmemFree(dst);
      if (src) ShmemFree(src);
      continue;
    }
    std::vector<size_t> dstOff(gNpes);
    for (int s = 0; s < gNpes; s++) dstOff[s] = s * stride + gChunk - 4 * (s + 1) - 1024 * s;
    size_t srcOff = gChunk - 8 * (gMe + 1) - 4096 * (gMe % 3);
    std::vector<size_t> srcOffAll(gNpes);
    gBoot->Allgather(&srcOff, srcOffAll.data(), sizeof(size_t));
    for (bool get : {false, true}) {
      for (int scope : Scopes(get)) {
        int bad = 0;
        if (!get) {
          bad = Exchange(false, ShmemQueryMemObjPtr(dst), dstOff, ShmemQueryMemObjPtr(src), srcOff,
                         bytes, scope, 1);
        } else {
          // A get reads the peer's source at the peer's offset; use one shared offset instead.
          size_t common = srcOffAll[0];
          bad = Exchange(true, ShmemQueryMemObjPtr(dst), dstOff, ShmemQueryMemObjPtr(src), common,
                         bytes, scope, 2);
        }
        Report(std::string("chunk_crossing ") + (get ? "get " : "put ") + kScopeName[scope] + " " +
                   std::to_string(bytes) + "B",
               bad);
      }
    }
    ShmemFree(src);
    ShmemFree(dst);
  }
}

// Two small allocations share a chunk; freeing one must leave the other mapped and registered.
void TestSharedChunkFree(bool freeFirst) {
  const size_t sz = 1 << 20;
  const std::string name = std::string("shared_chunk_free ") + (freeFirst ? "first" : "second");
  void* a = ShmemMalloc(sz);
  void* b = ShmemMalloc(sz);
  if (a == nullptr || b == nullptr) {
    Report(name + " alloc", 1);
    if (a) ShmemFree(a);
    if (b) ShmemFree(b);
    return;
  }
  void* keep = freeFirst ? b : a;
  void* drop = freeFirst ? a : b;
  const size_t bytes = 4096 + 12;
  std::vector<size_t> dstOff(gNpes);
  for (int s = 0; s < gNpes; s++) dstOff[s] = sz / 2 + s * 8192;
  int bad = Exchange(false, ShmemQueryMemObjPtr(keep), dstOff, ShmemQueryMemObjPtr(keep), 0, bytes,
                     kThread, 3);
  ShmemFree(drop);
  Fill(keep, bytes, gMe, 0, 4);
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  bad += Check(keep, bytes, gMe, 0, 4, "local write after freeing the neighbour");
  for (bool get : {false, true})
    bad += Exchange(get, ShmemQueryMemObjPtr(keep), dstOff, ShmemQueryMemObjPtr(keep), 0, bytes,
                    kThread, get ? 6 : 5);
  ShmemFree(keep);
  // The chunk is gone now; a new allocation maps and registers it again.
  void* c = ShmemMalloc(sz);
  if (c == nullptr) {
    bad++;
  } else {
    for (bool get : {false, true})
      bad += Exchange(get, ShmemQueryMemObjPtr(c), dstOff, ShmemQueryMemObjPtr(c), 0, bytes,
                      gSdma && !get ? kWarp : kBlock, get ? 8 : 7);
    ShmemFree(c);
  }
  Report(name, bad);
}

// A hipMalloc'd buffer registered with ShmemSymmetricRegister as source and destination.
void TestRegisteredBuffer() {
  const size_t bytes = (256 << 10) + 4;
  // Slot s ends at (s + 1) * (bytes + 4096); both buffers take the destination side.
  const size_t regBytes = std::max<size_t>(8 << 20, gNpes * (bytes + 4096));
  void* reg = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&reg, regBytes));
  SymmMemObjPtr regObj = ShmemSymmetricRegister(reg, regBytes);
  void* heap = ShmemMalloc(regBytes);
  if (heap == nullptr || !regObj.IsValid()) {
    Report("registered_buffer setup", 1);
    if (heap) ShmemFree(heap);
    if (regObj.IsValid()) ShmemSymmetricDeregister(reg, regBytes);
    HIP_RUNTIME_CHECK(hipFree(reg));
    return;
  }
  SymmMemObjPtr heapObj = ShmemQueryMemObjPtr(heap);
  std::vector<size_t> dstOff(gNpes);
  for (int s = 0; s < gNpes; s++) dstOff[s] = 4096 + s * (bytes + 4096);
  for (bool get : {false, true}) {
    for (int scope : Scopes(get)) {
      int bad = Exchange(get, heapObj, dstOff, regObj, 64, bytes, scope, 10 + scope);
      bad += Exchange(get, regObj, dstOff, heapObj, 64, bytes, scope, 20 + scope);
      Report(std::string("registered_buffer ") + (get ? "get " : "put ") + kScopeName[scope], bad);
    }
  }
  ShmemFree(heap);
  ShmemSymmetricDeregister(reg, regBytes);
  HIP_RUNTIME_CHECK(hipFree(reg));
}

// Host and device P2P pointers: zero across hosts, usable within a host.
void TestPtrP2p() {
  const size_t slotWords = 1024;
  const size_t bytes = gNpes * slotWords * 4;
  void* small = ShmemMalloc(64);  // the next one starts mid-chunk
  void* buf = ShmemMalloc(bytes);
  if (small == nullptr || buf == nullptr) {
    Report("ptr_p2p alloc", 1);
    if (buf) ShmemFree(buf);
    if (small) ShmemFree(small);
    return;
  }
  SymmMemObjPtr obj = ShmemQueryMemObjPtr(buf);
  uint64_t* d = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&d, 2 * gNpes * sizeof(uint64_t)));
  PtrP2pKernel<<<1, 64>>>(obj, 0, d, d + gNpes, gMe, gNpes);
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  std::vector<uint64_t> byObj(gNpes), byAddr(gNpes), host(gNpes);
  HIP_RUNTIME_CHECK(hipMemcpy(byObj.data(), d, gNpes * 8, hipMemcpyDeviceToHost));
  HIP_RUNTIME_CHECK(hipMemcpy(byAddr.data(), d + gNpes, gNpes * 8, hipMemcpyDeviceToHost));
  int bad = 0;
  for (int pe = 0; pe < gNpes; pe++) {
    host[pe] = ShmemPtrP2p(reinterpret_cast<uint64_t>(buf), gMe, pe);
    if (pe == gMe) continue;
    // Host and device agree; only same-host peers off the NIC have a pointer (SDMA wins over
    // MORI_DISABLE_P2P).
    bool expect = SameHost(pe) && (gSdma || !gP2pOff);
    if ((host[pe] != 0) != expect || host[pe] != byObj[pe] || byObj[pe] != byAddr[pe]) {
      printf("  PE %d -> PE %d: P2P pointers host=0x%lx obj=0x%lx addr=0x%lx, want %s\n", gMe, pe,
             host[pe], byObj[pe], byAddr[pe], expect ? "equal non-zero" : "zero");
      bad++;
    }
  }
  Report("ptr_p2p values", bad);
  // Both the host and the device pointers write into the peer's buffer.
  for (int which = 0; which < 2; which++) {
    std::vector<uint64_t>& ptrs = which == 0 ? host : byObj;
    std::vector<uint64_t> use(ptrs);
    for (int pe = 0; pe < gNpes; pe++)
      if (pe == gMe || !SameHost(pe)) use[pe] = 0;
    HIP_RUNTIME_CHECK(hipMemset(buf, 0, bytes));
    HIP_RUNTIME_CHECK(hipMemcpy(d, use.data(), gNpes * 8, hipMemcpyHostToDevice));
    HIP_RUNTIME_CHECK(hipDeviceSynchronize());
    Barrier();
    WriteThroughKernel<<<gNpes, kBlockDim>>>(d, gMe, gNpes, slotWords, 30 + which);
    HIP_RUNTIME_CHECK(hipDeviceSynchronize());
    Barrier();
    // Peer s wrote here if its pointer to this PE was non-zero.
    std::vector<uint64_t> fromPeer(gNpes * gNpes);
    gBoot->Allgather(use.data(), fromPeer.data(), gNpes * sizeof(uint64_t));
    int wbad = 0;
    for (int s = 0; s < gNpes; s++) {
      if (s == gMe || fromPeer[s * gNpes + gMe] == 0) continue;
      wbad += Check(static_cast<char*>(buf) + s * slotWords * 4, slotWords * 4, s, 0, 30 + which,
                    which == 0 ? "host-ptr write" : "device-ptr write");
    }
    Report(std::string("ptr_p2p write through ") + (which == 0 ? "host" : "device") + " pointer",
           wbad);
  }
  HIP_RUNTIME_CHECK(hipFree(d));
  ShmemFree(buf);
  ShmemFree(small);
}

// Atomics on words past the first chunk of a multi-chunk allocation. Peers reached over P2P and
// over RDMA use separate counters: GPU atomics and NIC atomics are not atomic with each other.
void TestAtomics() {
  void* buf = ShmemMalloc(gChunk + 4096);
  if (buf == nullptr) {
    Report("atomics alloc", 1);
    return;
  }
  SymmMemObjPtr obj = ShmemQueryMemObjPtr(buf);
  const size_t off = gChunk + 64;
  std::vector<int> group(gNpes);
  uint64_t want[2] = {0, 0};
  for (int pe = 0; pe < gNpes; pe++) {
    group[pe] = SameHost(pe) && !gP2pOff ? 0 : 1;
    if (pe != gMe) want[group[pe]]++;
  }
  int* dGroup = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&dGroup, gNpes * sizeof(int)));
  HIP_RUNTIME_CHECK(hipMemcpy(dGroup, group.data(), gNpes * sizeof(int), hipMemcpyHostToDevice));
  HIP_RUNTIME_CHECK(hipMemset(static_cast<char*>(buf) + off, 0, 32));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  Barrier();
  bool fetch = !gSdma;  // fetching atomics have no SDMA dispatch
  AtomicAllKernel<<<gNpes, 64>>>(obj, off, dGroup, gMe, fetch);
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  Barrier();
  uint64_t h[4];
  HIP_RUNTIME_CHECK(hipMemcpy(h, static_cast<char*>(buf) + off, 32, hipMemcpyDeviceToHost));
  HIP_RUNTIME_CHECK(hipFree(dGroup));
  int bad = 0;
  for (int g = 0; g < 2; g++) {
    if (h[2 * g] != want[g] || (fetch && h[2 * g + 1] != want[g])) {
      printf("  PE %d atomics (%s peers): add=%lu fetch_add=%lu, want %lu\n", gMe,
             g == 0 ? "P2P" : "RDMA", h[2 * g], h[2 * g + 1], want[g]);
      bad = 1;
    }
  }
  Barrier();
  ShmemFree(buf);
  Report("atomics", bad);
}

// The same random malloc/free sequence on every PE, with transfers into a live buffer after each.
void TestChurn() {
  std::mt19937_64 rng(12345);
  std::vector<std::pair<void*, size_t>> live;
  const std::vector<size_t> sizes = {256,        4096,         100 << 10,     1 << 20,
                                     gChunk / 2, gChunk - 512, gChunk + 4096, 2 * gChunk + 12288};
  int bad = 0;
  for (int step = 0; step < 48; step++) {
    if (live.size() < 3 || (live.size() < 12 && rng() % 3 != 0)) {
      size_t sz = sizes[rng() % sizes.size()];
      void* p = ShmemMalloc(sz);
      // Every PE leaves at the same step; a pointer only some PEs got is left to finalize.
      if (SumAll(p == nullptr) > 0) {
        printf("  PE %d churn step %d: ShmemMalloc(%zu) %s\n", gMe, step, sz,
               p ? "failed on another PE" : "failed");
        bad++;
        break;
      }
      live.push_back({p, sz});
    } else {
      size_t i = rng() % live.size();
      ShmemFree(live[i].first);
      live.erase(live.begin() + i);
    }
    // Transfers into a random live buffer.
    auto& [p, sz] = live[rng() % live.size()];
    size_t bytes = std::min<size_t>(sz / gNpes / 2, 64 << 10) & ~size_t{3};
    if (bytes < 4) continue;
    std::vector<size_t> dstOff(gNpes);
    for (int s = 0; s < gNpes; s++) dstOff[s] = sz / 2 + s * bytes;
    for (bool get : {false, true})
      bad += Exchange(get, ShmemQueryMemObjPtr(p), dstOff, ShmemQueryMemObjPtr(p), 0, bytes,
                      step % 3 == 2 && gSdma && !get ? kWarp : step % 3, 40 + step);
    if (bad) printf("  PE %d churn: failed at step %d (%zu live)\n", gMe, step, live.size());
    if (SumAll(bad > 0) > 0) break;
  }
  for (auto& [p, sz] : live) ShmemFree(p);
  Report("malloc_free_churn", bad);
}

// An allocation larger than the heap fails on every PE without a hang; the heap stays usable.
void TestOversize() {
  void* p = ShmemMalloc(1ull << 50);
  int bad = p != nullptr;
  if (p) ShmemFree(p);
  void* q = ShmemMalloc(1 << 20);
  bad += q == nullptr;
  if (q) ShmemFree(q);
  Report("oversize_malloc", bad);
}

// Three quarters of the heap in one allocation, with transfers at its far end. On the VMM heap
// that maps hundreds of chunks from every P2P peer at once: more fds than a 1024 soft limit.
void TestLargeAlloc() {
  size_t size = (gHeapBytes ? gHeapBytes : (4ull << 30)) / 4 * 3;
  void* p = ShmemMalloc(size);
  int bad = p == nullptr;
  if (p != nullptr) {
    std::vector<size_t> dstOff(gNpes);
    for (int s = 0; s < gNpes; s++) dstOff[s] = size - (s + 1) * 8192;
    SymmMemObjPtr obj = ShmemQueryMemObjPtr(p);
    for (bool get : {false, true})
      bad += Exchange(get, obj, dstOff, obj, 0, 4096, kThread, 70 + get);
    ShmemFree(p);
  }
  Report("large_alloc", bad);
}

void TestSmallExchange(const std::string& name) {
  void* p = ShmemMalloc(1 << 20);
  if (p == nullptr) {
    Report(name + " alloc", 1);
    return;
  }
  std::vector<size_t> dstOff(gNpes);
  for (int s = 0; s < gNpes; s++) dstOff[s] = (512 << 10) + s * 8192;
  int bad = 0;
  for (bool get : {false, true})
    bad += Exchange(get, ShmemQueryMemObjPtr(p), dstOff, ShmemQueryMemObjPtr(p), 0, 4096, kThread,
                    get ? 61 : 60);
  ShmemFree(p);
  Report(name, bad);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                              Setup                                             */
/* ---------------------------------------------------------------------------------------------- */
void Init(const UniqueId& uid) {
  int status = ShmemInit(new SocketBootstrapNetwork(uid, gRank, gWs));
  if (status != 0) {
    fprintf(stderr, "ShmemInit failed: %d\n", status);
    exit(2);
  }
  gMe = ShmemMyPe();
  gNpes = ShmemNPes();
  uint64_t* d = nullptr;
  uint64_t h[2];
  HIP_RUNTIME_CHECK(hipMalloc(&d, sizeof(h)));
  HeapInfoKernel<<<1, 1>>>(d);
  HIP_RUNTIME_CHECK(hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost));
  HIP_RUNTIME_CHECK(hipFree(d));
  gVmm = h[0] != 0;
  if (gVmm) gChunk = h[0];
  gHeapBytes = h[1];
}

}  // namespace

int main(int argc, char* argv[]) {
  gUseMpi = getenv("RANK") == nullptr;
  int localRank = 0;
  if (gUseMpi) {
    MPI_Init(&argc, &argv);
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    MPI_Comm_rank(MPI_COMM_WORLD, &gRank);
    MPI_Comm_size(MPI_COMM_WORLD, &gWs);
    if (gRank == 0) {
      for (UniqueId& uid : gUids) {
        mori_shmem_uniqueid_t id;
        if (ShmemGetUniqueId(&id) != 0) MPI_Abort(MPI_COMM_WORLD, 2);
        memcpy(&uid, id.data(), sizeof(uid));
      }
    }
    MPI_Bcast(gUids, sizeof(gUids), MPI_BYTE, 0, MPI_COMM_WORLD);
  } else {
    localRank = atoi(getenv("LOCAL_RANK"));
    gRank = atoi(getenv("RANK"));
    gWs = atoi(getenv("WORLD_SIZE"));
    int port = atoi(getenv("MASTER_PORT"));
    for (int i = 0; i < 3; i++)
      gUids[i] = SocketBootstrapNetwork::GenerateUniqueId(getenv("MASTER_ADDR"), port + i);
  }
  int ndev = 0;
  HIP_RUNTIME_CHECK(hipGetDeviceCount(&ndev));
  HIP_RUNTIME_CHECK(hipSetDevice(localRank % ndev));
  const char* sdma = getenv("MORI_ENABLE_SDMA");
  auto enabled = [](const char* v) {
    return v && (atoi(v) != 0 || !strcasecmp(v, "on") || !strcasecmp(v, "true"));
  };
  gSdma = enabled(sdma);
  gP2pOff = enabled(getenv("MORI_DISABLE_P2P"));

  // Start from the soft open-file limit many containers have.
  rlimit lim{};
  if (getrlimit(RLIMIT_NOFILE, &lim) == 0 && lim.rlim_cur > 1024) {
    lim.rlim_cur = 1024;
    setrlimit(RLIMIT_NOFILE, &lim);
  }
  Init(gUids[0]);
  // ShmemInit owns its bootstrap; host barriers go through a second one.
  gBoot = new SocketBootstrapNetwork(gUids[1], gRank, gWs);
  gBoot->Initialize();
  char hostname[64] = {};
  gethostname(hostname, sizeof(hostname) - 1);
  std::vector<char> hosts(64 * gNpes);
  gBoot->Allgather(hostname, hosts.data(), 64);
  for (int pe = 0; pe < gNpes; pe++) gHosts.emplace_back(&hosts[64 * pe]);
  if (gMe == 0) {
    printf("symm_heap_stress: %d PEs, %s heap of %zu bytes, chunk=%zu, P2P %s, SDMA %s\n", gNpes,
           gVmm ? "VMM" : (gHeapBytes ? "static" : "no (isolation)"), gHeapBytes, gChunk,
           gP2pOff ? "disabled" : "enabled", gSdma ? "on" : "off");
    fflush(stdout);
  }

  const char* only = getenv("SYMM_STRESS_ONLY");
  auto want = [&](const char* t) { return only == nullptr || strstr(only, t) != nullptr; };
  if (want("crossing")) TestChunkCrossing();
  if (want("shared")) TestSharedChunkFree(true);
  if (want("shared")) TestSharedChunkFree(false);
  if (want("registered")) TestRegisteredBuffer();
  if (want("ptr") && gHeapBytes) TestPtrP2p();  // isolation: no heap to translate addresses in
  if (want("atomic")) TestAtomics();
  if (want("churn")) TestChurn();
  if (want("oversize") && gHeapBytes) TestOversize();  // isolation: hipMalloc aborts
  if (want("large")) TestLargeAlloc();
  if (want("reinit")) {
    Barrier();
    ShmemFinalize();
    Init(gUids[2]);
    TestSmallExchange("reinit_exchange");
  }

  int failed = gFailedTests;
  Barrier();
  ShmemFinalize();
  gBoot->Finalize();
  delete gBoot;
  if (gMe == 0) printf("symm_heap_stress: %d failed\n", failed);
  if (gUseMpi) MPI_Finalize();
  return failed;
}
