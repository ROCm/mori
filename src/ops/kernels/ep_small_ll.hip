// Small-token EP prototype (rail-only, no RDMA atomics, ionic): one-kernel dispatch and combine
// with receiver-pulled tokens, expert-major fixed slots and per-round flags (SmallLLDispatch,
// SmallLLCombine), a lean ionic put + signal (LeanPutSignal), and the ping-pong kernels used to
// measure one RDMA / XGMI hop. Driven by examples/ops/dispatch_combine/small_ll/.
//
// Ping-pong: one warp per PE; flags[0] carries the ping, flags[1] the pong; the value is the
// iteration number, so flags only need zeroing between runs. times[i - 1] is the initiator's wall
// clock when pong i arrived.
#include "src/ops/kernels/ep_common.hip"
MORI_DEFINE_GPU_STATES

namespace {

__device__ __forceinline__ void WaitAtLeast(uint64_t* flag, uint64_t v) {
  while (mori::core::AtomicLoadRelaxedSystem(flag) < v) {
  }
}

__device__ __forceinline__ void WarpCopy(uint8_t* dst, const uint8_t* src, int bytes, int lane) {
  const int vecs = bytes / 16;
  for (int v = lane; v < vecs; v += warpSize) {
    reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
  }
}

// Every lane's stores are released before lane 0 publishes the flag.
__device__ __forceinline__ void PublishFlag(uint64_t* flag, uint64_t v, int lane) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
  if (lane == 0) __hip_atomic_store(flag, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Lean ionic put + signal on QP 0, issued by one lane that owns the QP. It keeps MORI's ring
// bookkeeping (postIdx, dbTouchIdx, needConsIdx) so ShmemQuietThread still drains the CQ, but
// drops the per-WQE system-scope releases and the trailing fences.
//   prebuilt: the WQE bodies were written by SmallLLPrebuildRing, the signal is an RDMA write of
//             the local round word; only wqe_idx and flags change per post.
//   waitOnly: order the WQEs and payload before the doorbell with s_waitcnt (SQ and heap are
//             uncached) instead of __threadfence_system.
struct LeanPostArgs {
  uint8_t* dest;
  uint8_t* src;
  int bytes;
  uint64_t* sigDest;
  uint64_t* roundWord;
};

__device__ __forceinline__ uintptr_t RemoteAddr(mori::shmem::GpuStates* gs, const void* p, int pe) {
  return gs->heapObj->peerPtrs[pe] + (reinterpret_cast<uintptr_t>(p) - gs->heapBaseAddr);
}

__device__ __forceinline__ ionic_v1_wqe* SqSlot(mori::core::WorkQueueHandle* wq, uint32_t idx) {
  return reinterpret_cast<ionic_v1_wqe*>(reinterpret_cast<char*>(wq->sqAddr) +
                                         (idx & (wq->sqWqeNum - 1)) * sizeof(ionic_v1_wqe));
}

__device__ __forceinline__ uint16_t WqeFlags(mori::core::WorkQueueHandle* wq, uint32_t idx,
                                             bool sig, bool inl) {
  uint16_t f = 0;
  if ((wq->sqWqeNum & idx) == 0) f |= HTOBE16(IONIC_V1_FLAG_COLOR);
  if (sig) f |= HTOBE16(IONIC_V1_FLAG_SIG);
  if (inl) f |= HTOBE16(IONIC_V1_FLAG_INL);
  return f;
}

__device__ __forceinline__ void WriteWqeBody(ionic_v1_wqe* wqe, uintptr_t laddr, uint32_t lkey,
                                             uintptr_t raddr, uint32_t rkey, int size) {
  wqe->base.op = IONIC_V2_OP_RDMA_WRITE;
  wqe->base.num_sge_key = 1;
  wqe->base.imm_data_key = HTOBE32(0);
  wqe->common.rdma.remote_va_high = HTOBE32(uint64_t(raddr) >> 32);
  wqe->common.rdma.remote_va_low = HTOBE32(uint64_t(raddr));
  wqe->common.rdma.remote_rkey = HTOBE32(rkey);
  wqe->common.length = HTOBE32(size);
  wqe->common.pld.sgl[0].va = HTOBE64(uint64_t(laddr));
  wqe->common.pld.sgl[0].len = HTOBE32(size);
  wqe->common.pld.sgl[0].lkey = HTOBE32(lkey);
}

template <bool Prebuilt, bool WaitOnly>
__device__ void LeanPutSignal(const LeanPostArgs& a, uint64_t sigVal, int pe) {
  using namespace mori;
  shmem::GpuStates* gs = shmem::GetGlobalGpuStatesPtr();
  const int epIndex = pe * gs->numQpPerPe;
  core::WorkQueueHandle* wq = &gs->rdmaEndpoints[epIndex].wqHandle;
  core::CompletionQueueHandle* cq = &gs->rdmaEndpoints[epIndex].cqHandle;
  const uint32_t idx = wq->postIdx;
  while (idx + 2 - __hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >
         wq->sqWqeNum) {
    shmem::ShmemQuietThreadKernelImpl<core::ProviderType::PSD>(pe, 0);
  }
  wq->postIdx = idx + 2;

  ionic_v1_wqe* w0 = SqSlot(wq, idx);
  ionic_v1_wqe* w1 = SqSlot(wq, idx + 1);
  if constexpr (Prebuilt) {
    __hip_atomic_store(a.roundWord, sigVal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    w0->base.wqe_idx = idx;
    w0->base.flags = WqeFlags(wq, idx, false, false);
    w1->base.wqe_idx = idx + 1;
    w1->base.flags = WqeFlags(wq, idx + 1, true, false);
  } else {
    const uint32_t lkey = gs->heapObj->lkey;
    const uint32_t rkey = gs->heapObj->peerRkeys[pe];
    w0->base.wqe_idx = idx;
    WriteWqeBody(w0, uintptr_t(a.src), lkey, RemoteAddr(gs, a.dest, pe), rkey, a.bytes);
    w0->base.flags = WqeFlags(wq, idx, false, false);
    w1->base.wqe_idx = idx + 1;
    w1->base.op = IONIC_V2_OP_RDMA_WRITE;
    w1->base.num_sge_key = 0;
    w1->base.imm_data_key = HTOBE32(0);
    const uintptr_t sraddr = RemoteAddr(gs, a.sigDest, pe);
    w1->common.rdma.remote_va_high = HTOBE32(uint64_t(sraddr) >> 32);
    w1->common.rdma.remote_va_low = HTOBE32(uint64_t(sraddr));
    w1->common.rdma.remote_rkey = HTOBE32(rkey);
    w1->common.length = HTOBE32(int(sizeof(uint64_t)));
    *reinterpret_cast<uint64_t*>(w1->common.pld.data) = sigVal;
    w1->base.flags = WqeFlags(wq, idx + 1, true, true);
  }
  if constexpr (WaitOnly) {
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
  } else {
    __threadfence_system();
  }
  __hip_atomic_store(reinterpret_cast<uint64_t*>(wq->dbrAddr),
                     wq->sq_dbval | ((idx + 2) & (wq->sqWqeNum - 1)), __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_fetch_add(&cq->needConsIdx, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&wq->dbTouchIdx, idx + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Everything one put + signal to a peer needs, gathered once by SmallLLPostDescInit so a post
// costs one round of independent loads instead of MORI's pointer chase. MORI's own EP ops (the
// SmallLLEpOp fallback included) post on the same QP 0, so postIdx is read from the MORI
// WorkQueueHandle at every post, never cached; doneIdx is cached here (it only ever lags the
// handle's, which can only cost an extra reload). Each post is mirrored into the handle so
// ShmemQuietThread and later MORI posts keep working.
struct SmallPostDesc {
  ionic_v1_wqe* sq;
  uint64_t* dbrAddr;
  uint64_t sqDbval;
  mori::core::WorkQueueHandle* wq;
  mori::core::CompletionQueueHandle* cq;
  uintptr_t localHeapBase;
  uintptr_t peerHeapBase;
  uint32_t sqWqeNum;
  uint32_t lkey;
  uint32_t rkey;
  uint32_t doneIdx;
};

// Payload write + inline signal on the peer's QP `qp`, then one s_waitcnt (SQ and heap are
// uncached) and the doorbell. `d` is a register copy; the caller writes doneIdx back.
// Shared: other threads of this kernel may post on the same QP (more chunks than QPs), so slots
// are reserved with a fetch_add on postIdx and doorbells rung in reservation order through
// dbTouchIdx, as MORI's own posts do. Otherwise this thread is the QP's only poster and the
// plain read / write of postIdx saves the two round trips.
template <bool Shared = false>
__device__ __forceinline__ void SmallPostFire(SmallPostDesc& d, int pe, int qp, const uint8_t* src,
                                              uint8_t* dst, int bytes, uint64_t* sigDest,
                                              uint64_t sigVal) {
  using namespace mori;
  uint32_t idx;
  if constexpr (Shared) {
    idx = __hip_atomic_fetch_add(&d.wq->postIdx, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } else {
    idx = __hip_atomic_load(&d.wq->postIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (idx + 2 - d.doneIdx > d.sqWqeNum) {
    d.doneIdx = __hip_atomic_load(&d.wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (idx + 2 - d.doneIdx > d.sqWqeNum) {
      shmem::ShmemQuietThreadKernelImpl<core::ProviderType::PSD>(pe, qp);
      d.doneIdx = __hip_atomic_load(&d.wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  const uint32_t mask = d.sqWqeNum - 1;
  ionic_v1_wqe* w0 = d.sq + (idx & mask);
  ionic_v1_wqe* w1 = d.sq + ((idx + 1) & mask);
  w0->base.wqe_idx = idx;
  WriteWqeBody(w0, uintptr_t(src), d.lkey, d.peerHeapBase + (uintptr_t(dst) - d.localHeapBase),
               d.rkey, bytes);
  uint16_t f0 = (d.sqWqeNum & idx) == 0 ? HTOBE16(IONIC_V1_FLAG_COLOR) : 0;
  w0->base.flags = f0;
  const uintptr_t sraddr = d.peerHeapBase + (uintptr_t(sigDest) - d.localHeapBase);
  w1->base.wqe_idx = idx + 1;
  w1->base.op = IONIC_V2_OP_RDMA_WRITE;
  w1->base.num_sge_key = 0;
  w1->base.imm_data_key = HTOBE32(0);
  w1->common.rdma.remote_va_high = HTOBE32(uint64_t(sraddr) >> 32);
  w1->common.rdma.remote_va_low = HTOBE32(uint64_t(sraddr));
  w1->common.rdma.remote_rkey = HTOBE32(d.rkey);
  w1->common.length = HTOBE32(int(sizeof(uint64_t)));
  *reinterpret_cast<uint64_t*>(w1->common.pld.data) = sigVal;
  uint16_t f1 = HTOBE16(IONIC_V1_FLAG_SIG) | HTOBE16(IONIC_V1_FLAG_INL);
  if ((d.sqWqeNum & (idx + 1)) == 0) f1 |= HTOBE16(IONIC_V1_FLAG_COLOR);
  w1->base.flags = f1;
  __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if constexpr (Shared) {
    while (__hip_atomic_load(&d.wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) !=
           idx) {
    }
  }
  __hip_atomic_store(d.dbrAddr, d.sqDbval | ((idx + 2) & mask), __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  if constexpr (Shared) {
    // The next poster rings as soon as it sees dbTouchIdx: our doorbell must reach the NIC first.
    // Overtaken, the NIC sees the producer index step back and replays a ring's worth of stale
    // WQEs (as MORI's posts do, fence between the doorbell and the dbTouchIdx hand-off).
    __threadfence_system();
  } else {
    d.wq->postIdx = idx + 2;
  }
  __hip_atomic_fetch_add(&d.cq->needConsIdx, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&d.wq->dbTouchIdx, idx + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void SmallPost(bool shared, SmallPostDesc& d, int pe, int qp,
                                          const uint8_t* src, uint8_t* dst, int bytes,
                                          uint64_t* sigDest, uint64_t sigVal) {
  if (shared) {
    SmallPostFire<true>(d, pe, qp, src, dst, bytes, sigDest, sigVal);
  } else {
    SmallPostFire<false>(d, pe, qp, src, dst, bytes, sigDest, sigVal);
  }
}

// LL rows for the RDMA hops. A WRITE's payload is not guaranteed to be visible before a later
// WRITE on the same QP (on ionic, 64-byte pieces of the payload land after the signal, and the
// two halves of a 128-byte line can land in either order), so nothing waits on a separate flag:
// each 64-byte line carries 56 bytes of data (7 8-byte units) and, in its last 8 bytes, the tag
// (round << 32) | count, and a reader checks the tag of every line it uses.
constexpr int kLLLine = 64;
constexpr int kLLUnits = kLLLine / 8 - 1;
constexpr int kLLLanes = kLLLine / 16;  // lanes that read one line, 16 bytes each

__host__ __device__ constexpr size_t LLRowBytes(size_t bytes) {
  return (bytes / 8 + kLLUnits - 1) / kLLUnits * kLLLine;
}

__device__ __forceinline__ size_t LLUnitOff(int u) {
  return size_t(u / kLLUnits) * kLLLine + size_t(u % kLLUnits) * 8;
}

// Writes `rows` rows of `bytes` (a multiple of 8) from src (row stride srcStride) as LL rows at
// dst, with `tag` on every line; thread i0 of n.
__device__ __forceinline__ void LLPack(uint8_t* dst, const uint8_t* src, size_t srcStride,
                                       int rows, int bytes, uint64_t tag, int i0, int n) {
  const int units = bytes / 8, lines = (units + kLLUnits - 1) / kLLUnits;
  const size_t llRow = size_t(lines) * kLLLine;
  for (int i = i0; i < rows * units; i += n) {
    const int rr = i / units, u = i % units;
    *reinterpret_cast<uint64_t*>(dst + rr * llRow + LLUnitOff(u)) =
        *reinterpret_cast<const uint64_t*>(src + rr * srcStride + size_t(u) * 8);
  }
  for (int i = i0; i < rows * lines; i += n) {
    const int rr = i / lines, l = i % lines;
    *reinterpret_cast<uint64_t*>(dst + rr * llRow + size_t(l) * kLLLine + kLLLine - 8) = tag;
  }
}

// Readers first use plain loads; a line whose tag does not match yet (not landed, or a stale
// cached copy) is waited for with system-scope loads of its tag and then re-read after an acquire.
// Tag and data share the 64-byte line, so a matching tag vouches for the data loaded with it.
__device__ __noinline__ void LLWaitLine(const uint8_t* line, uint64_t tag) {
  const uint64_t* tp = reinterpret_cast<const uint64_t*>(line + kLLLine - 8);
  while (__hip_atomic_load(tp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != tag) {
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Unit u of an LL row, once its line carries `tag`.
__device__ __forceinline__ uint64_t LLRead(const uint8_t* llRow, int u, uint64_t tag) {
  const uint8_t* line = llRow + size_t(u / kLLUnits) * kLLLine;
  const uint64_t* up = reinterpret_cast<const uint64_t*>(line + (u % kLLUnits) * 8);
  const uint64_t* tp = reinterpret_cast<const uint64_t*>(line + kLLLine - 8);
  uint64_t v = *up;
  if (*tp != tag) {
    LLWaitLine(line, tag);
    v = __hip_atomic_load(up, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  return v;
}

// Units u and u + 1 (u even) of an LL row as 16 bytes.
__device__ __forceinline__ uint4 LLRead2(const uint8_t* llRow, int u, uint64_t tag) {
  if (u % kLLUnits == kLLUnits - 1) {  // the pair straddles two lines
    const uint64_t a = LLRead(llRow, u, tag), b = LLRead(llRow, u + 1, tag);
    return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
  }
  const uint8_t* line = llRow + size_t(u / kLLUnits) * kLLLine;
  const uint4* up = reinterpret_cast<const uint4*>(line + (u % kLLUnits) * 8);
  uint4 v = *up;
  if (*reinterpret_cast<const uint64_t*>(line + kLLLine - 8) != tag) {
    LLWaitLine(line, tag);
    const uint64_t* q = reinterpret_cast<const uint64_t*>(up);
    const uint64_t a = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t b = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    v = make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
  }
  return v;
}

// Warp copy of data bytes [0, bytes) of an LL row: each group of kLLLanes lanes takes one line
// per step (16 bytes each; the group's last lane gets the last 8 data bytes and the tag), checks
// the tag once per line, and stores bytes [0, split) at dstA, the rest at dstB.
__device__ __forceinline__ void LLCopyRowWarp(const uint8_t* llRow, int bytes, uint64_t tag,
                                              uint8_t* dstA, int split, uint8_t* dstB, int lane,
                                              int line0, int lineStep) {
  const int lines = (bytes / 8 + kLLUnits - 1) / kLLUnits;
  const int j = lane % kLLLanes;
  for (int base = line0; base < lines; base += lineStep) {
    const int l = base + lane / kLLLanes;
    const uint8_t* line = llRow + size_t(l) * kLLLine;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (l < lines) v = *reinterpret_cast<const uint4*>(line + j * 16);
    const int okLast = (l >= lines) || ((uint64_t(v.w) << 32 | v.z) == tag);
    const bool ok = __shfl(okLast, (lane / kLLLanes) * kLLLanes + kLLLanes - 1) != 0;
    if (!ok) {
      LLWaitLine(line, tag);
      const uint64_t* q = reinterpret_cast<const uint64_t*>(line + j * 16);
      const uint64_t a = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      const uint64_t b = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      v = make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
    }
    if (l >= lines) continue;
    const uint64_t half[2] = {uint64_t(v.y) << 32 | v.x, uint64_t(v.w) << 32 | v.z};
    for (int h = 0; h < (j == kLLLanes - 1 ? 1 : 2); h++) {
      const int d = l * (kLLUnits * 8) + j * 16 + h * 8;
      if (d >= bytes) break;
      uint8_t* dst = d < split ? dstA + d : dstB + (d - split);
      *reinterpret_cast<uint64_t*>(dst) = half[h];
    }
  }
}

}  // namespace

namespace {
// Fills descs[q * world + pe], q < min(maxQp, numQpPerPe), for every peer on this rank's rail (the
// only peers with RDMA QPs here). *numQp (if given) gets the number of QPs filled.
__device__ void PostDescInit(SmallPostDesc* descs, int rank, int world, int gpn, int maxQp,
                             int* numQp) {
  using namespace mori;
  shmem::GpuStates* gs = shmem::GetGlobalGpuStatesPtr();
  const int nq = min(maxQp, int(gs->numQpPerPe));
  if (numQp != nullptr && threadIdx.x == 0) *numQp = nq;
  for (int i = threadIdx.x; i < world * nq; i += blockDim.x) {
    const int pe = i % world, q = i / world;
    if (pe == rank || pe % gpn != rank % gpn) continue;
    shmem::ShmemRdmaEndpoint& ep = gs->rdmaEndpoints[pe * gs->numQpPerPe + q];
    SmallPostDesc d{};
    d.sq = reinterpret_cast<ionic_v1_wqe*>(ep.wqHandle.sqAddr);
    d.dbrAddr = reinterpret_cast<uint64_t*>(ep.wqHandle.dbrAddr);
    d.sqDbval = ep.wqHandle.sq_dbval;
    d.wq = &ep.wqHandle;
    d.cq = &ep.cqHandle;
    d.localHeapBase = gs->heapBaseAddr;
    d.peerHeapBase = gs->heapObj->peerPtrs[pe];
    d.sqWqeNum = ep.wqHandle.sqWqeNum;
    d.lkey = gs->heapObj->lkey;
    d.rkey = gs->heapObj->peerRkeys[pe];
    d.doneIdx = ep.wqHandle.doneIdx;
    descs[q * world + pe] = d;
  }
}
}  // namespace

// QP 0 only: descs[pe].
extern "C" __global__ __attribute__((visibility("default"))) void SmallLLPostDescInit(
    SmallPostDesc* descs, int rank, int world, int gpn) {
  PostDescInit(descs, rank, world, gpn, 1, nullptr);
}

extern "C" __global__ __attribute__((visibility("default"))) void SmallLLPostDescInitQp(
    SmallPostDesc* descs, int rank, int world, int gpn, int maxQp, int* numQp) {
  PostDescInit(descs, rank, world, gpn, maxQp, numQp);
}

// Writes the payload / round-word WQE bodies into every slot of QP 0's SQ toward `peer`, paired
// from the current postIdx (each put posts exactly two WQEs). Run before SmallLLRdmaPingPong with
// a prebuilt variant, so the kernel boundary publishes the bodies to the NIC.
extern "C" __global__ __attribute__((visibility("default"))) void SmallLLPrebuildRing(
    uint8_t* buf, uint64_t* flags, uint64_t* roundWord, int peer, int bytes, int initiator,
    int half) {
  using namespace mori;
  shmem::GpuStates* gs = shmem::GetGlobalGpuStatesPtr();
  core::WorkQueueHandle* wq = &gs->rdmaEndpoints[peer * gs->numQpPerPe].wqHandle;
  const uint32_t start = wq->postIdx;
  const uint32_t lkey = gs->heapObj->lkey;
  const uint32_t rkey = gs->heapObj->peerRkeys[peer];
  uint64_t* sigDest = flags + (initiator ? 0 : 1);
  for (uint32_t k = threadIdx.x; k < wq->sqWqeNum; k += blockDim.x) {
    ionic_v1_wqe* w = SqSlot(wq, start + k);
    if (k % 2 == 0) {
      WriteWqeBody(w, uintptr_t(buf), lkey, RemoteAddr(gs, buf + half, peer), rkey, bytes);
    } else {
      WriteWqeBody(w, uintptr_t(roundWord), lkey, RemoteAddr(gs, sigDest, peer), rkey,
                   int(sizeof(uint64_t)));
    }
  }
}

__device__ __forceinline__ uint32_t PatternWord(int iter, int j) {
  return (uint32_t(iter) * 0x9E3779B1u) ^ uint32_t(j);
}

__device__ __forceinline__ void FillPattern(uint8_t* p, int bytes, int iter, int lane) {
  uint32_t* w = reinterpret_cast<uint32_t*>(p);
  for (int j = lane; j < bytes / 4; j += warpSize) w[j] = PatternWord(iter, j);
}

// Counts words of the landed payload that do not match iteration `iter`.
__device__ __forceinline__ void CheckPattern(const uint8_t* p, int bytes, int iter, int lane,
                                             int* errors) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
  int bad = 0;
  for (int j = lane; j < bytes / 4; j += warpSize) {
    bad += (__hip_atomic_load(w + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
            PatternWord(iter, j));
  }
  if (bad) {
    atomicAdd(errors, bad);
    atomicMin(errors + 1, iter);
  }
}

// variant 0: MORI ShmemPutMemNbiSignalWarp. 1: lean + fence. 2: lean + s_waitcnt.
// 3: prebuilt + fence. 4: prebuilt + s_waitcnt.
// errors != nullptr: each side writes an iteration-specific pattern before posting and verifies
// the payload it received after seeing the flag; errors[0] counts bad words, errors[1] is the
// first bad iteration.
extern "C" __global__ __attribute__((visibility("default"))) void SmallLLRdmaPingPongV(
    uint8_t* buf, uint64_t* flags, uint64_t* times, int peer, int iters, int bytes, int initiator,
    int half, int quietEvery, int variant, uint64_t* roundWord, int* errors, int idleTicks,
    int iterBase) {
  const int lane = threadIdx.x % warpSize;
  LeanPostArgs a{buf + half, buf, bytes, flags + (initiator ? 0 : 1), roundWord};
  uint64_t tPost = 0;
  auto post = [&](uint64_t v) {
    if (variant == 0) {
      mori::shmem::ShmemPutMemNbiSignalWarp<true>(a.dest, a.src, a.bytes, a.sigDest, v,
                                                  mori::core::atomicType::AMO_SET, peer, 0);
      return;
    }
    if (lane != 0) return;
    switch (variant) {
      case 1: LeanPutSignal<false, false>(a, v, peer); break;
      case 2: LeanPutSignal<false, true>(a, v, peer); break;
      case 3: LeanPutSignal<true, false>(a, v, peer); break;
      default: LeanPutSignal<true, true>(a, v, peer); break;
    }
  };
  uint64_t* waitFlag = flags + (initiator ? 1 : 0);
  for (int i = iterBase + 1; i <= iterBase + iters; i++) {
    if (initiator) {
      if (errors) FillPattern(buf, bytes, i, lane);
      // idleTicks >= 0: both QPs sit idle that long before each ping, and times[] holds the
      // post-to-pong round trip instead of the arrival clock.
      if (idleTicks >= 0 && lane == 0) {
        const uint64_t until = wall_clock64() + idleTicks;
        while (wall_clock64() < until) {
        }
        tPost = wall_clock64();
      }
      post(i);
      if (lane == 0) {
        WaitAtLeast(waitFlag, i);
        times[i - 1] = idleTicks >= 0 ? wall_clock64() - tPost : wall_clock64();
      }
      if (errors) CheckPattern(buf + half, bytes, i, lane, errors);
    } else {
      if (lane == 0) WaitAtLeast(waitFlag, i);
      if (errors) {
        CheckPattern(buf + half, bytes, i, lane, errors);
        FillPattern(buf, bytes, i, lane);
      }
      post(i);
    }
    if (quietEvery > 0 && i % quietEvery == 0 && lane == 0) mori::shmem::ShmemQuietThread(peer);
  }
  if (iters > 1 && lane == 0) mori::shmem::ShmemQuietThread(peer);
}

// ------------------------------------------------------------------------------------------------
// Small-token dispatch prototype: one kernel, receiver pulls, expert-major fixed slots.
//
// Row layout in every token table: [hidden bf16][topk int32 expert ids][topk float weights].
// Symmetric buffers, double-buffered by round parity p:
//   sendTab [2][T][row]           this rank's tokens (the caller writes them in: zero-copy)
//   railRecv[2][nNodes][T][row]   the same-rail source on each remote node lands here
//   sendFlag[2], railFlag[2][nNodes]: (round << 32) | token count, written after the data
// Output (local memory): recvX[LE][world][T][hidden], recvCount[LE][world],
//   recvSrc[LE][world][T] = token | k << 16, recvW[LE][world][T].
// roundCtr[0] is the last finished round, roundCtr[1] counts finished blocks.
//
// Block s pulls source rank s: local sources from their own sendTab, remote ones from the
// railRecv of the local GPU on their rail. Rounds alternate buffers, so a round can start as soon
// as the previous one finished on this GPU: a source only reuses a buffer two rounds later, by
// which time every reader has finished the round in between.
constexpr int kSmallMaxItems = 256;
constexpr int kSmallMaxTopk = 8;

// Optional per-round timeline for the breakdown: dbgTs[((round % 64) * 64 + block) * 8 + event].
#define SMALL_LL_TS(ev)                                                                   \
  do {                                                                                    \
    if (dbgTs != nullptr)                                                                 \
      dbgTs[((size_t(r) % 64) * 1024 + blockIdx.x) * 8 + (ev)] = wall_clock64();          \
  } while (0)

extern "C" __global__ __launch_bounds__(1024) __attribute__((visibility("default"))) void
SmallLLDispatch(uint8_t* sendTab, uint8_t* railRecv, uint64_t* sendFlag, uint64_t* railFlag,
                uint8_t* recvX, int* recvCount, int* recvSrc, float* recvW, uint32_t* roundCtr,
                int nTok, int rank, int world, int gpn, int T, int hidden, int topk, int LE,
                uint64_t* dbgTs, SmallPostDesc* descs) {
  __shared__ int sIds[kSmallMaxItems];
  __shared__ int sItems[kSmallMaxItems];
  __shared__ int sNumItems;
  __shared__ int sNumTok;
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int nWarps = blockDim.x / warpSize;
  const int nNodes = world / gpn, myNode = rank / gpn, myLocal = rank % gpn;
  const size_t hb = size_t(hidden) * sizeof(__hip_bfloat16);
  const size_t row = hb + size_t(topk) * 8;
  const size_t tabBytes = size_t(T) * row;
  const uint32_t r = roundCtr[0] + 1;
  const int p = r & 1;
  if (threadIdx.x == 0) SMALL_LL_TS(0);

  if (blockIdx.x == 0 && warp == 0 && lane == 0) {
    const uint64_t v = (uint64_t(r) << 32) | uint32_t(nTok);
    __hip_atomic_store(sendFlag + p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    SMALL_LL_TS(1);
    for (int m = 0; m < nNodes; m++) {
      if (m == myNode) continue;
      const int pe = m * gpn + myLocal;
      SmallPostDesc d = descs[pe];
      SmallPostFire(d, pe, 0, sendTab + p * tabBytes,
                    railRecv + (size_t(p) * nNodes + myNode) * tabBytes,
                    int((nTok > 0 ? nTok : 1) * row), railFlag + p * nNodes + myNode, v);
      descs[pe].doneIdx = d.doneIdx;
    }
    SMALL_LL_TS(2);
  }

  const int s = blockIdx.x;
  uint64_t tabAddr, flagAddr;
  int holder;
  if (s / gpn == myNode) {
    holder = s;
    tabAddr = uint64_t(sendTab + p * tabBytes);
    flagAddr = uint64_t(sendFlag + p);
  } else {
    holder = myNode * gpn + s % gpn;
    tabAddr = uint64_t(railRecv + (size_t(p) * nNodes + s / gpn) * tabBytes);
    flagAddr = uint64_t(railFlag + p * nNodes + s / gpn);
  }
  const uint8_t* tab = reinterpret_cast<const uint8_t*>(mori::shmem::ShmemPtrP2p(tabAddr, holder));
  uint64_t* flag = reinterpret_cast<uint64_t*>(mori::shmem::ShmemPtrP2p(flagAddr, holder));

  if (warp == 0) {
    uint64_t v = 0;
    if (lane == 0) {
      do {
        v = mori::core::AtomicLoadRelaxedSystem(flag);
      } while (uint32_t(v >> 32) != r);
      SMALL_LL_TS(3);
    }
    v = __shfl(v, 0);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    const int n = int(uint32_t(v));
    const int nIds = n * topk;
    for (int i = lane; i < nIds; i += warpSize) {
      sIds[i] = reinterpret_cast<const int*>(tab + size_t(i / topk) * row + hb)[i % topk];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    // Item (t, k) goes to slot j of (local expert le, source s): j counts the earlier rows of s
    // routed to le. Items stay ordered by (t, k).
    int numItems = 0;
    for (int base = 0; base < nIds; base += warpSize) {
      const int i = base + lane;
      int item = -1;
      if (i < nIds && sIds[i] / LE == rank) {
        const int le = sIds[i] % LE, t = i / topk;
        int j = 0;
        for (int i2 = 0; i2 < t * topk; i2++) j += (sIds[i2] == sIds[i]);
        item = (le << 20) | (t << 12) | ((i % topk) << 8) | j;
      }
      const uint64_t mask = __ballot(item >= 0);
      if (item >= 0) sItems[numItems + __popcll(mask & ((1ull << lane) - 1))] = item;
      numItems += __popcll(mask);
    }
    for (int le = lane; le < LE; le += warpSize) {
      int c = 0;
      for (int i = 0; i < nIds; i++) c += (sIds[i] / LE == rank && sIds[i] % LE == le);
      recvCount[le * world + s] = c;
    }
    if (lane == 0) {
      sNumItems = numItems;
      sNumTok = n;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) SMALL_LL_TS(4);

  // Each item's hidden row is split into nWarps chunks; unit u = (item, chunk).
  const int numItems = sNumItems;
  const size_t chunk = hb / nWarps;
  for (int u = warp; u < numItems * nWarps; u += nWarps) {
    const int item = sItems[u / nWarps], c = u % nWarps;
    const int le = item >> 20, t = (item >> 12) & 0xff, k = (item >> 8) & 0xf, j = item & 0xff;
    const size_t slot = (size_t(le) * world + s) * T + j;
    const uint4* src = reinterpret_cast<const uint4*>(tab + size_t(t) * row + c * chunk);
    uint4* dst = reinterpret_cast<uint4*>(recvX + slot * hb + c * chunk);
    for (size_t v = lane; v < chunk / 16; v += warpSize) dst[v] = src[v];
    if (c == 0 && lane == 0) {
      recvSrc[slot] = t | (k << 16);
      recvW[slot] = reinterpret_cast<const float*>(tab + size_t(t) * row + hb + topk * 4)[k];
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) SMALL_LL_TS(5);
  if (threadIdx.x == 0 && atomicAdd(roundCtr + 1, 1u) == gridDim.x - 1) {
    roundCtr[1] = 0;
    roundCtr[0] = r;
  }
}

// ------------------------------------------------------------------------------------------------
// Small-token combine prototype, the mirror of SmallLLDispatch.
//
// combIn[LE][world][T][hidden] (symmetric, zero-copy) holds the expert outputs in the dispatch
// output layout. Block (m, t) reduces token t of source s = (node m, this rank's rail):
//   - its topk ids and weights are still in this rank's dispatch buffers of the same round: the
//     own sendTab for m == myNode, railRecv[p][m] otherwise (this rank is the rail holder);
//   - the expert rows on this node are pulled over XGMI from the owners' combIn, at the slot the
//     dispatch rule gives (j = earlier rows of s routed to the same expert), after the owner's
//     readyFlag shows this round; the weighted sum is accumulated in fp32.
//   m != myNode: the partial goes to combSend[p][m]; the last block of m sends all n partial rows
//                to s with one RDMA put + combFlag[p][myNode] = (round << 32) | n.
//   m == myNode: the block adds the other nodes' partials from combRecv[p][*] once their flags
//                show this round, and writes out[t].
// No buffer needs a reset: flags carry the round, and combIn is only rewritten after every source
// has finished this combine (it starts the next dispatch only then).
extern "C" __global__ __launch_bounds__(1024) __attribute__((visibility("default"))) void
SmallLLCombine(uint8_t* sendTab, uint8_t* railRecv, uint64_t* sendFlag, uint64_t* railFlag,
               __hip_bfloat16* combIn, uint64_t* readyFlag, float* combSend, float* combRecv,
               uint64_t* combFlag, __hip_bfloat16* out, uint32_t* sendCnt, uint32_t* roundCtr,
               int rank, int world, int gpn, int T, int hidden, int topk, int LE,
               uint64_t* dbgTs, SmallPostDesc* descs) {
  __shared__ int sIds[kSmallMaxItems];
  __shared__ const __hip_bfloat16* sSrc[16];
  __shared__ float sW[16];
  __shared__ int sNumSrc;
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int nWarps = blockDim.x / warpSize;
  const int nNodes = world / gpn, myNode = rank / gpn, myLocal = rank % gpn;
  const size_t hb = size_t(hidden) * sizeof(__hip_bfloat16);
  const size_t row = hb + size_t(topk) * 8;
  const size_t tabBytes = size_t(T) * row;
  const uint32_t r = roundCtr[0] + 1;
  const int p = r & 1;
  if (threadIdx.x == 0) SMALL_LL_TS(0);
  // The dispatch of this round already moved its own round counter, so the parities agree.
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    __hip_atomic_store(readyFlag + p, uint64_t(r), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }

  const int m = blockIdx.x / T, t = blockIdx.x % T;
  const int s = m * gpn + myLocal;
  const uint8_t* tab = (m == myNode) ? sendTab + p * tabBytes
                                     : railRecv + (size_t(p) * nNodes + m) * tabBytes;
  const int n = int(uint32_t(m == myNode ? sendFlag[p] : railFlag[p * nNodes + m]));
  if (t < n) {
  // A remote-source block may end up posting the partials; load the post state while waiting.
  SmallPostDesc pd{};
  if (m != myNode && threadIdx.x == 0) pd = descs[s];
  if (warp == 0) {
    for (int i = lane; i < (t + 1) * topk; i += warpSize) {
      sIds[i] = reinterpret_cast<const int*>(tab + size_t(i / topk) * row + hb)[i % topk];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    const __hip_bfloat16* src = nullptr;
    float w = 0.f;
    int owner = -1;
    if (lane < topk) {
      const int e = sIds[t * topk + lane];
      owner = e / LE;
      if (owner / gpn == myNode) {
        const int le = e % LE;
        int j = 0;
        for (int i2 = 0; i2 < t * topk; i2++) j += (sIds[i2] == e);
        const size_t off = ((size_t(le) * world + s) * T + j) * hidden;
        src = reinterpret_cast<const __hip_bfloat16*>(
            mori::shmem::ShmemPtrP2p(uint64_t(combIn + off), owner));
        w = reinterpret_cast<const float*>(tab + size_t(t) * row + hb + topk * 4)[lane];
        uint64_t* rf =
            reinterpret_cast<uint64_t*>(mori::shmem::ShmemPtrP2p(uint64_t(readyFlag + p), owner));
        while (mori::core::AtomicLoadRelaxedSystem(rf) != r) {
        }
      }
    }
    const uint64_t mask = __ballot(src != nullptr);
    if (src) {
      const int pos = __popcll(mask & ((1ull << lane) - 1));
      sSrc[pos] = src;
      sW[pos] = w;
    }
    if (lane == 0) sNumSrc = __popcll(mask);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  if (threadIdx.x == 0) SMALL_LL_TS(1);

  // Each warp owns hidden/nWarps elements; each lane 8 of them (one 16-byte load per row).
  const int per = hidden / nWarps;
  const int e0 = warp * per + lane * 8;
  const bool active = lane * 8 < per;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (active) {
    // All rows' XGMI loads are issued before any is consumed (topk <= kSmallMaxTopk).
    const int numSrc = sNumSrc;
    uint4 v[kSmallMaxTopk];
#pragma unroll
    for (int q = 0; q < kSmallMaxTopk; q++) {
      if (q < numSrc) v[q] = *reinterpret_cast<const uint4*>(sSrc[q] + e0);
    }
#pragma unroll
    for (int q = 0; q < kSmallMaxTopk; q++) {
      if (q < numSrc) {
        const __hip_bfloat16* b = reinterpret_cast<const __hip_bfloat16*>(&v[q]);
        for (int i = 0; i < 8; i++) acc[i] += sW[q] * float(b[i]);
      }
    }
  }
  if (threadIdx.x == 0) SMALL_LL_TS(2);

  if (m != myNode) {
    if (active) {
      float4* dst = reinterpret_cast<float4*>(combSend + ((size_t(p) * nNodes + m) * T + t) * hidden + e0);
      dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    // combSend is uncached: completed stores are visible to the NIC, no cache writeback needed.
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) SMALL_LL_TS(3);
    if (threadIdx.x == 0 && atomicAdd(sendCnt + p * nNodes + m, 1u) == uint32_t(n - 1)) {
      sendCnt[p * nNodes + m] = 0;
      const size_t rowBytes = size_t(hidden) * sizeof(float);
      SmallPostFire(pd, s, 0,
                    reinterpret_cast<uint8_t*>(combSend + (size_t(p) * nNodes + m) * T * hidden),
                    reinterpret_cast<uint8_t*>(combRecv + (size_t(p) * nNodes + myNode) * T * hidden),
                    int(n * rowBytes), combFlag + p * nNodes + myNode,
                    (uint64_t(r) << 32) | uint32_t(n));
      descs[s].doneIdx = pd.doneIdx;
      SMALL_LL_TS(4);
    }
  } else {
    for (int m2 = 0; m2 < nNodes; m2++) {
      if (m2 == myNode) continue;
      if (lane == 0) {
        while (uint32_t(mori::core::AtomicLoadRelaxedSystem(combFlag + p * nNodes + m2) >> 32) != r) {
        }
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      if (active) {
        const float4* src =
            reinterpret_cast<const float4*>(combRecv + ((size_t(p) * nNodes + m2) * T + t) * hidden + e0);
        const float4 a0 = src[0], a1 = src[1];
        acc[0] += a0.x; acc[1] += a0.y; acc[2] += a0.z; acc[3] += a0.w;
        acc[4] += a1.x; acc[5] += a1.y; acc[6] += a1.z; acc[7] += a1.w;
      }
    }
    if (threadIdx.x == 0) SMALL_LL_TS(3);
    if (active) {
      for (int i = 0; i < 8; i++) out[size_t(t) * hidden + e0 + i] = __float2bfloat16(acc[i]);
    }
  }
  }

  __syncthreads();
  if (threadIdx.x == 0) SMALL_LL_TS(5);
  if (threadIdx.x == 0 && atomicAdd(roundCtr + 1, 1u) == uint32_t(nNodes * T) - 1) {
    roundCtr[1] = 0;
    roundCtr[0] = r;
  }
}

// ------------------------------------------------------------------------------------------------
// Flat layout (MORI InterNodeV1LL contract, what aiter fused_moe consumes): one row per
// (source token, destination GPU) with the token's full topk ids and weights, rows compacted per
// round. Transport, flags and buffer reuse are those of SmallLLDispatch / SmallLLCombine.
//
// Dispatch output: outX[maxRecv][hidden], outIds[maxRecv][topk] (global expert ids),
// outW[maxRecv][topk], outSrc[maxRecv] = source rank * T + token, totalOut[0] = row count.
// posPush[gpn][world][T] (symmetric), on the reducer of each (source, token): the row an owner GPU
// of this node gave it, written by that owner during dispatch.
// rowCnt[2]: the round's row counter, parity-buffered; a round zeroes the other parity, which the
// previous round's consumers are done with by then.
// Block (s, b) of the grid (world * blocksPerSrc) pulls source rank s. Block b == 0 parses the
// routing, reserves the rows and, when blocksPerSrc > 1, publishes the row list in rowList[s] with
// rowReady[s] = (round << 32) | rows; the other blocks of s wait for it and share the copies.
constexpr int kSmallMaxTok = 256;

// MultiNode = false compiles out the rail table RDMA path (LL pack, posts, LL reads): one node
// never takes it, and the smaller kernel starts measurably faster (~1.5 us at 1 token).
template <bool MultiNode>
__device__ __forceinline__ void DispatchFlatImpl(uint8_t* sendTab, uint8_t* railRecvLL,
                                                 uint64_t* sendFlag, uint64_t* railSig,
                                                 uint8_t* outX, uint8_t* outScales, int* outIds,
                                                 float* outW, int* outSrc, int* posPush,
                                                 uint32_t* rowCnt, int* totalOut,
                                                 uint32_t* roundCtr, int nTok, int rank, int world,
                                                 int gpn, int T, int tokBytes, int scaleBytes,
                                                 int topk, int LE, uint64_t* dbgTs,
                                                 SmallPostDesc* descs, int blocksPerSrc,
                                                 int* rowList, uint64_t* rowReady,
                                                 const uint8_t* inX, const uint8_t* inScales,
                                                 const int* inIds, const float* inW, int chunk,
                                                 int numQp, uint32_t* packCnt,
                                                 uint8_t* railSendLL) {
  __shared__ int sRows[kSmallMaxTok];
  __shared__ int sNumRows;
  __shared__ uint64_t sTag;
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int nWarps = blockDim.x / warpSize;
  const int nNodes = world / gpn, myNode = rank / gpn, myLocal = rank % gpn;
  const size_t hb = size_t(tokBytes);
  const size_t meta = hb + size_t(scaleBytes);  // ids and weights follow the scales
  const size_t row = meta + size_t(topk) * 8;
  const size_t tabBytes = size_t(T) * row;
  const size_t llRow = LLRowBytes(row);  // a table row as LL lines, for the RDMA hop
  const uint32_t r = roundCtr[0] + 1;
  const int p = r & 1;
  if (threadIdx.x == 0) SMALL_LL_TS(0);

  // The send table goes out in chunks of `chunk` tokens: block c % gridDim packs chunk c (rows
  // [tokens][scales][ids][weights]; skipped when inX == nullptr, i.e. the caller packed it), then
  // the same rows as LL lines tagged sendV into railSendLL, and posts those to every other node's
  // GPU on this rail on QP c % numQp. The signal WRITE (railSig) only keeps the QP's completion
  // accounting going; the receiver polls the line tags. The last block to finish packing raises
  // sendFlag[p] for this node's readers.
  const int nChunks = nTok > 0 ? (nTok + chunk - 1) / chunk : 1;
  const uint64_t sendV = (uint64_t(r) << 32) | uint32_t(nTok);
  if (blockIdx.x == 0 && threadIdx.x == 0) rowCnt[p ^ 1] = 0;
  for (int c = blockIdx.x; c < nChunks; c += gridDim.x) {
    const int t0 = c * chunk, nt = min(chunk, nTok - t0);
    uint8_t* tabOut = sendTab + p * tabBytes + size_t(t0) * row;
    if (inX != nullptr) {
      const int tokVecs = int(hb / 16);
      for (int i = threadIdx.x; i < nt * tokVecs; i += blockDim.x) {
        const int tt = i / tokVecs, q = i % tokVecs;
        reinterpret_cast<uint4*>(tabOut + size_t(tt) * row)[q] =
            reinterpret_cast<const uint4*>(inX + size_t(t0 + tt) * hb)[q];
      }
      const int metaWords = int(scaleBytes / 4) + 2 * topk;
      for (int i = threadIdx.x; i < nt * metaWords; i += blockDim.x) {
        const int tt = t0 + i / metaWords, q = i % metaWords;
        uint32_t w;
        if (q < scaleBytes / 4) {
          w = reinterpret_cast<const uint32_t*>(inScales + size_t(tt) * scaleBytes)[q];
        } else if (q < scaleBytes / 4 + topk) {
          w = uint32_t(inIds[tt * topk + (q - scaleBytes / 4)]);
        } else {
          w = __float_as_uint(inW[tt * topk + (q - scaleBytes / 4 - topk)]);
        }
        reinterpret_cast<uint32_t*>(tabOut + size_t(tt - t0) * row + hb)[q] = w;
      }
      // sendTab is uncached: completed stores are visible to peers and the NIC.
      __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
    }
    // nTok == 0 still sends one (tagged) row: the receiver learns the count from the tag. One
    // node sends nothing, so it skips the LL copy.
    uint8_t* llOut = railSendLL + (size_t(p) * T + t0) * llRow;
    if (MultiNode && nNodes > 1) {
      LLPack(llOut, tabOut, row, max(nt, 1), int(row), sendV, threadIdx.x, blockDim.x);
      __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      SMALL_LL_TS(1);
      if (nChunks == 1) {
        // One chunk, packed by this block: no counting.
        __hip_atomic_store(sendFlag + p, sendV, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      } else {
        // This node's readers need the table packed, not posted: with several chunks the posts
        // queue on the QPs and would hold them back by tens of us.
        __threadfence();
        if (atomicAdd(packCnt + p, 1u) == uint32_t(nChunks - 1)) {
          packCnt[p] = 0;
          __threadfence();
          __hip_atomic_store(sendFlag + p, sendV, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
      }
      for (int m = 0; MultiNode && m < nNodes; m++) {
        if (m == myNode) continue;
        const int pe = m * gpn + myLocal, q = c % numQp;
        SmallPostDesc d = descs[q * world + pe];
        SmallPost(nChunks > numQp, d, pe, q, llOut,
                  railRecvLL + ((size_t(p) * nNodes + myNode) * T + t0) * llRow,
                  int(max(nt, 1) * llRow), railSig + (size_t(p) * nNodes + myNode) * T + c, sendV);
        descs[q * world + pe].doneIdx = d.doneIdx;
      }
      SMALL_LL_TS(2);
    }
  }

  const int s = blockIdx.x / blocksPerSrc, bs = blockIdx.x % blocksPerSrc;
  // A source on this node is read from its own sendTab (plain rows, sendFlag); a source on
  // another node from the LL rows that landed on the GPU on its rail here (railRecvLL), whose line
  // tags (round << 32) | count say when each line is there.
  const bool remote = MultiNode && s / gpn != myNode;
  const int holder = remote ? myNode * gpn + s % gpn : s;
  const uint8_t* tab = reinterpret_cast<const uint8_t*>(mori::shmem::ShmemPtrP2p(
      remote ? uint64_t(railRecvLL + (size_t(p) * nNodes + s / gpn) * T * llRow)
             : uint64_t(sendTab + p * tabBytes),
      holder));
  uint64_t* flag = remote ? reinterpret_cast<uint64_t*>(const_cast<uint8_t*>(tab) + kLLLine - 8)
                          : reinterpret_cast<uint64_t*>(
                                mori::shmem::ShmemPtrP2p(uint64_t(sendFlag + p), holder));
  // The reducer of every token of s on this node is the GPU on s's rail; resolve its slice of
  // posPush once, before waiting for the data.
  int* reducerPos = reinterpret_cast<int*>(mori::shmem::ShmemPtrP2p(
      uint64_t(posPush + (size_t(myLocal) * world + s) * T), myNode * gpn + s % gpn));

  if (bs == 0) {
    if (warp == 0) {
      uint64_t v = 0;
      if (lane == 0) {
        do {
          v = mori::core::AtomicLoadRelaxedSystem(flag);
        } while (uint32_t(v >> 32) != r);
        SMALL_LL_TS(3);
      }
      v = __shfl(v, 0);
      const int n = int(uint32_t(v));
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      // Word k (4 bytes) after the token and scales of row t: topk ids, then topk weights.
      auto metaWord = [&](int t, int k) -> uint32_t {
        const int off = int(meta) + 4 * k;
        if (!remote) return *reinterpret_cast<const uint32_t*>(tab + size_t(t) * row + off);
        return uint32_t(LLRead(tab + size_t(t) * llRow, off / 8, v) >> (32 * ((off % 8) / 4)));
      };
      int numRows = 0;
      // Tokens go 64 at a time, one per lane: does any of its experts live on this rank?
      for (int base = 0; base < n; base += warpSize) {
        const int t = base + lane;
        bool mine = false;
        if (t < n) {
          for (int k = 0; k < topk; k++) mine |= (int(metaWord(t, k)) / LE == rank);
        }
        const uint64_t mask = __ballot(mine);
        const int c = __popcll(mask);
        int first = 0;
        if (lane == 0 && c > 0) first = int(atomicAdd(rowCnt + p, uint32_t(c)));
        first = __shfl(first, 0);
        if (mine) {
          const int k0 = __popcll(mask & ((1ull << lane) - 1));
          const int dst = first + k0;
          sRows[numRows + k0] = (dst << 8) | t;
          if (blocksPerSrc > 1) rowList[s * T + numRows + k0] = (dst << 8) | t;
          // Hand the reducer the row now, so its combine reads the position locally.
          reducerPos[t] = dst;
          outSrc[dst] = s * T + t;
          for (int k = 0; k < topk; k++) {
            outIds[size_t(dst) * topk + k] = int(metaWord(t, k));
            outW[size_t(dst) * topk + k] = __uint_as_float(metaWord(t, topk + k));
          }
        }
        numRows += c;
      }
      if (lane == 0) {
        sNumRows = numRows;
        sTag = v;
        if (blocksPerSrc > 1) {
          __threadfence();
          __hip_atomic_store(rowReady + s, (uint64_t(r) << 32) | uint32_t(numRows),
                             __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  } else if (threadIdx.x == 0) {
    uint64_t v;
    do {
      v = __hip_atomic_load(rowReady + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    } while (uint32_t(v >> 32) != r);
    sNumRows = int(uint32_t(v));
    // Row 0's first line has landed (block 0 of s read it): its tag is this round's.
    sTag = remote ? __hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
  }
  __syncthreads();
  if (bs != 0) {
    for (int i = threadIdx.x; i < sNumRows; i += blockDim.x) sRows[i] = rowList[s * T + i];
    __syncthreads();
  }
  if (threadIdx.x == 0) SMALL_LL_TS(4);

  const int numRows = sNumRows;
  if (remote) {
    // Unit u = (row, step of warpSize / kLLLanes lines); a warp copies a step's lines, checking
    // each line's tag.
    const uint64_t tag = sTag;
    const int perStep = warpSize / kLLLanes;
    const int steps = int((meta / 8 + kLLUnits - 1) / kLLUnits + perStep - 1) / perStep;
    for (int u = bs * nWarps + warp; u < numRows * steps; u += blocksPerSrc * nWarps) {
      const int item = sRows[u / steps], k = u % steps;
      const int dst = item >> 8, t = item & 0xff;
      LLCopyRowWarp(tab + size_t(t) * llRow, int(meta), tag, outX + size_t(dst) * hb, int(hb),
                    outScales + size_t(dst) * scaleBytes, lane, k * perStep, 1 << 30);
    }
  } else {
    // Unit u = (row, slice); the blocks of this source split the units.
    const size_t slice = hb / nWarps;
    const int stride = blocksPerSrc * nWarps;
    for (int u = bs * nWarps + warp; u < numRows * nWarps; u += stride) {
      const int item = sRows[u / nWarps], c = u % nWarps;
      const int dst = item >> 8, t = item & 0xff;
      const uint4* src = reinterpret_cast<const uint4*>(tab + size_t(t) * row + c * slice);
      uint4* out = reinterpret_cast<uint4*>(outX + size_t(dst) * hb + c * slice);
      for (size_t q = lane; q < slice / 16; q += warpSize) out[q] = src[q];
      if (c == 0 && scaleBytes > 0) {
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(tab + size_t(t) * row + hb);
        uint32_t* so = reinterpret_cast<uint32_t*>(outScales + size_t(dst) * scaleBytes);
        for (int q = lane; q < scaleBytes / 4; q += warpSize) so[q] = ss[q];
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) SMALL_LL_TS(5);
  if (threadIdx.x == 0 && atomicAdd(roundCtr + 1, 1u) == gridDim.x - 1) {
    roundCtr[1] = 0;
    roundCtr[0] = r;
    totalOut[0] = int(rowCnt[p]);
  }
}

extern "C" __global__ __launch_bounds__(1024) __attribute__((visibility("default"))) void
SmallLLDispatchFlat(uint8_t* sendTab, uint8_t* railRecvLL, uint64_t* sendFlag, uint64_t* railSig,
                    uint8_t* outX, uint8_t* outScales, int* outIds, float* outW, int* outSrc,
                    int* posPush,
                    uint32_t* rowCnt, int* totalOut, uint32_t* roundCtr, int nTok, int rank,
                    int world, int gpn, int T, int tokBytes, int scaleBytes, int topk, int LE,
                    uint64_t* dbgTs,
                    SmallPostDesc* descs, int blocksPerSrc, int* rowList, uint64_t* rowReady,
                    const uint8_t* inX, const uint8_t* inScales, const int* inIds,
                    const float* inW, int chunk, int numQp, uint32_t* packCnt,
                    uint8_t* railSendLL) {
  DispatchFlatImpl<true>(sendTab, railRecvLL, sendFlag, railSig, outX, outScales, outIds, outW,
                         outSrc, posPush, rowCnt, totalOut, roundCtr, nTok, rank, world, gpn, T,
                         tokBytes, scaleBytes, topk, LE, dbgTs, descs, blocksPerSrc, rowList,
                         rowReady, inX, inScales, inIds, inW, chunk, numQp, packCnt, railSendLL);
}

extern "C" __global__ __launch_bounds__(1024) __attribute__((visibility("default"))) void
SmallLLDispatchFlat1N(uint8_t* sendTab, uint8_t* railRecvLL, uint64_t* sendFlag, uint64_t* railSig,
                      uint8_t* outX, uint8_t* outScales, int* outIds, float* outW, int* outSrc,
                      int* posPush,
                      uint32_t* rowCnt, int* totalOut, uint32_t* roundCtr, int nTok, int rank,
                      int world, int gpn, int T, int tokBytes, int scaleBytes, int topk, int LE,
                      uint64_t* dbgTs,
                      SmallPostDesc* descs, int blocksPerSrc, int* rowList, uint64_t* rowReady,
                      const uint8_t* inX, const uint8_t* inScales, const int* inIds,
                      const float* inW, int chunk, int numQp, uint32_t* packCnt,
                      uint8_t* railSendLL) {
  DispatchFlatImpl<false>(sendTab, railRecvLL, sendFlag, railSig, outX, outScales, outIds, outW,
                          outSrc, posPush, rowCnt, totalOut, roundCtr, nTok, rank, world, gpn, T,
                          tokBytes, scaleBytes, topk, LE, dbgTs, descs, blocksPerSrc, rowList,
                          rowReady, inX, inScales, inIds, inW, chunk, numQp, packCnt, railSendLL);
}

// Combine for the flat layout. combIn[maxRecv][hidden] (symmetric, zero-copy) holds one row per
// received token, already summed over this GPU's experts with the topk weights (what fused_moe
// returns). Block (m, t) reduces token t of source s = (node m, this rank's rail): for every
// distinct GPU of this node among the token's experts, it waits for that GPU's readyFlag, reads the
// row the GPU pushed into posPush during dispatch, pulls the row over XGMI and adds it. Partials
// then travel exactly as in SmallLLCombine.
extern "C" __global__ __launch_bounds__(1024) __attribute__((visibility("default"))) void
SmallLLCombineFlat(uint8_t* sendTab, uint8_t* railRecvLL, uint64_t* sendFlag, int* posPush,
                   __hip_bfloat16* combIn, uint64_t* readyFlag, uint8_t* combSend,
                   uint8_t* combRecv, uint64_t* combFlag, __hip_bfloat16* out, uint32_t* sendCnt,
                   uint32_t* roundCtr, int rank, int world, int gpn, int T, int hidden, int topk,
                   int LE, uint64_t* dbgTs, SmallPostDesc* descs, int tokBytes, int scaleBytes,
                   const __hip_bfloat16* inComb, const int* recvRows, uint32_t* stageCnt,
                   int chunk, int numQp) {
  // One source row per owner GPU of this node: at most gpn (<= kSmallMaxTopk) rows, any topk.
  __shared__ const __hip_bfloat16* sSrc[kSmallMaxTopk];
  __shared__ int sNumSrc;
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int nWarps = blockDim.x / warpSize;
  const int nNodes = world / gpn, myNode = rank / gpn, myLocal = rank % gpn;
  // Dispatch rows: [tokBytes token][scaleBytes scales][topk ids][topk weights].
  const size_t meta = size_t(tokBytes) + size_t(scaleBytes);
  const size_t row = meta + size_t(topk) * 8;
  const size_t tabBytes = size_t(T) * row;
  const uint32_t r = roundCtr[0] + 1;
  const int p = r & 1;
  if (threadIdx.x == 0) SMALL_LL_TS(0);
  if (inComb == nullptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      // Publishes this round's dispatch writes, including the positions pushed to the reducers.
      __threadfence_system();
      __hip_atomic_store(readyFlag + p, uint64_t(r), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  } else {
    // Stage this rank's expert outputs (recvRows[0] rows) into combIn, every block a share; the
    // last block to finish publishes them and raises the ready flag.
    const int rows = recvRows[0];
    const int vecsPerRow = hidden * int(sizeof(__hip_bfloat16)) / 16;
    const int total = rows * vecsPerRow;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
      reinterpret_cast<uint4*>(combIn)[i] = reinterpret_cast<const uint4*>(inComb)[i];
    }
    // combIn is uncached; one system fence below, in the last block, publishes everything.
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(stageCnt + p, 1u) == gridDim.x - 1) {
      stageCnt[p] = 0;
      __threadfence_system();
      __hip_atomic_store(readyFlag + p, uint64_t(r), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      SMALL_LL_TS(7);
    }
  }

  if (threadIdx.x == 0) SMALL_LL_TS(6);
  // Items (node m, token t) of this rank's rail, spread over the grid: the tokens whose partial
  // goes to another node come first, so no block waits on a reduce that only a later item of its
  // own would unblock, and the grid need not be co-resident beyond the staging above.
  for (int item = blockIdx.x; item < nNodes * T; item += gridDim.x) {
    const int m = (myNode + 1 + item / T) % nNodes, t = item % T;
    const int s = m * gpn + myLocal;
    // Tokens of a source on another node: the LL rows its dispatch left here (landed by now).
    const size_t llTabRow = LLRowBytes(row);
    const uint8_t* tab = (m == myNode) ? sendTab + p * tabBytes
                                       : railRecvLL + (size_t(p) * nNodes + m) * T * llTabRow;
    const uint64_t tabTag =
        m == myNode ? sendFlag[p]
                    : __hip_atomic_load(reinterpret_cast<const uint64_t*>(tab + kLLLine - 8),
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const int n = int(uint32_t(tabTag));
    // Partials travel as LL rows (tag (round << 32) | n on every line) in chunks of `chunk` tokens,
    // chunk c on QP c % numQp; a reducer polls the tags of its own row. The signal WRITE (combFlag)
    // only keeps the QP's completion accounting going.
    const int c = t / chunk, qp = c % numQp;
    const size_t llRow = LLRowBytes(size_t(hidden) * sizeof(__hip_bfloat16));
    const uint64_t tag = (uint64_t(r) << 32) | uint32_t(n);
    if (t < n) {
    SmallPostDesc pd{};
    if (m != myNode && threadIdx.x == 0) pd = descs[qp * world + s];
    if (warp == 0) {
      int owner = -1;
      if (lane < topk) {
        const int off = int(meta) + 4 * lane;
        const int id = m == myNode
                           ? reinterpret_cast<const int*>(tab + size_t(t) * row + meta)[lane]
                           : int(LLRead(tab + size_t(t) * llTabRow, off / 8, tabTag) >>
                                 (32 * ((off % 8) / 4)));
        owner = id / LE;
        if (owner / gpn != myNode) owner = -1;
      }
      // One row per distinct owner GPU: keep the lowest lane of each owner.
      bool first = owner >= 0;
      for (int k = 0; k < topk; k++) {
        const int o = __shfl(owner, k);
        if (k < lane && o == owner) first = false;
      }
      const __hip_bfloat16* src = nullptr;
      if (first) {
        uint64_t* rf =
            reinterpret_cast<uint64_t*>(mori::shmem::ShmemPtrP2p(uint64_t(readyFlag + p), owner));
        while (mori::core::AtomicLoadRelaxedSystem(rf) != r) {
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        const int dst = __hip_atomic_load(posPush + (size_t(owner % gpn) * world + s) * T + t,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        src = reinterpret_cast<const __hip_bfloat16*>(
            mori::shmem::ShmemPtrP2p(uint64_t(combIn + size_t(dst) * hidden), owner));
      }
      const uint64_t mask = __ballot(src != nullptr);
      if (src) sSrc[__popcll(mask & ((1ull << lane) - 1))] = src;
      if (lane == 0) sNumSrc = __popcll(mask);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    if (threadIdx.x == 0) SMALL_LL_TS(1);

    const int per = hidden / nWarps;
    const int e0 = warp * per + lane * 8;
    const bool active = lane * 8 < per;
    const int u0 = e0 / 4;  // this lane's 8 bf16 are LL units u0 and u0 + 1
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
      const int numSrc = sNumSrc;
      uint4 v[kSmallMaxTopk];
  #pragma unroll
      for (int q = 0; q < kSmallMaxTopk; q++) {
        if (q < numSrc) v[q] = *reinterpret_cast<const uint4*>(sSrc[q] + e0);
      }
  #pragma unroll
      for (int q = 0; q < kSmallMaxTopk; q++) {
        if (q < numSrc) {
          const __hip_bfloat16* b = reinterpret_cast<const __hip_bfloat16*>(&v[q]);
          for (int i = 0; i < 8; i++) acc[i] += float(b[i]);
        }
      }
      // InterNodeV1LL rounds each node's partial to bf16 (its staging is bf16); match it bit for bit.
      for (int i = 0; i < 8; i++) acc[i] = float(__float2bfloat16(acc[i]));
    }
    if (threadIdx.x == 0) SMALL_LL_TS(2);

    if (m != myNode) {
      uint8_t* llOut = combSend + ((size_t(p) * nNodes + m) * T + t) * llRow;
      if (active) {
        // acc is already bf16-exact, so the bf16 partial loses nothing and halves the RDMA bytes.
        uint4 packed;
        __hip_bfloat16* b = reinterpret_cast<__hip_bfloat16*>(&packed);
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(acc[i]);
        *reinterpret_cast<uint64_t*>(llOut + LLUnitOff(u0)) = packed.x | (uint64_t(packed.y) << 32);
        *reinterpret_cast<uint64_t*>(llOut + LLUnitOff(u0 + 1)) =
            packed.z | (uint64_t(packed.w) << 32);
      }
      for (int l = threadIdx.x; l < int(llRow / kLLLine); l += blockDim.x) {
        *reinterpret_cast<uint64_t*>(llOut + size_t(l) * kLLLine + kLLLine - 8) = tag;
      }
      __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if (threadIdx.x == 0) SMALL_LL_TS(3);
      const int t0 = c * chunk, nt = min(chunk, n - t0);
      uint32_t* cnt = sendCnt + (size_t(p) * nNodes + m) * T + c;
      if (threadIdx.x == 0 && atomicAdd(cnt, 1u) == uint32_t(nt - 1)) {
        *cnt = 0;
        SmallPost((n + chunk - 1) / chunk > numQp, pd, s, qp,
                  combSend + ((size_t(p) * nNodes + m) * T + t0) * llRow,
                  combRecv + ((size_t(p) * nNodes + myNode) * T + t0) * llRow, int(nt * llRow),
                  combFlag + (size_t(p) * nNodes + myNode) * T + c, tag);
        descs[qp * world + s].doneIdx = pd.doneIdx;
        SMALL_LL_TS(4);
      }
    } else {
      // Node partials are added in node order, as InterNodeV1LL's EpCombineAll does.
      float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int m2 = 0; m2 < nNodes; m2++) {
        if (m2 == myNode) {
          for (int i = 0; i < 8; i++) sum[i] += acc[i];
          continue;
        }
        if (active) {
          const uint8_t* llIn = combRecv + ((size_t(p) * nNodes + m2) * T + t) * llRow;
          const uint4 w = LLRead2(llIn, u0, tag);
          const __hip_bfloat16* b = reinterpret_cast<const __hip_bfloat16*>(&w);
          for (int i = 0; i < 8; i++) sum[i] += float(b[i]);
        }
      }
      if (threadIdx.x == 0) SMALL_LL_TS(3);
      if (active) {
        uint4 packed;
        __hip_bfloat16* b = reinterpret_cast<__hip_bfloat16*>(&packed);
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(sum[i]);
        *reinterpret_cast<uint4*>(out + size_t(t) * hidden + e0) = packed;
      }
    }
    }
    __syncthreads();  // sSrc / sNumSrc are reused by the next item
  }

  __syncthreads();
  if (threadIdx.x == 0) SMALL_LL_TS(5);
  if (threadIdx.x == 0 && atomicAdd(roundCtr + 1, 1u) == gridDim.x - 1) {
    roundCtr[1] = 0;
    roundCtr[0] = r;
  }
}

// buf holds the source at offset 0 and the landing zone at offset half, on both PEs.
extern "C" __global__ __attribute__((visibility("default"))) void SmallLLRdmaPingPong(
    uint8_t* buf, uint64_t* flags, uint64_t* times, int peer, int iters, int bytes, int initiator,
    int half, int quietEvery) {
  const int lane = threadIdx.x % warpSize;
  for (int i = 1; i <= iters; i++) {
    if (initiator) {
      mori::shmem::ShmemPutMemNbiSignalWarp<true>(buf + half, buf, bytes, flags + 0, uint64_t(i),
                                                  mori::core::atomicType::AMO_SET, peer, 0);
      if (lane == 0) {
        WaitAtLeast(flags + 1, i);
        times[i - 1] = wall_clock64();
      }
    } else {
      if (lane == 0) WaitAtLeast(flags + 0, i);
      mori::shmem::ShmemPutMemNbiSignalWarp<true>(buf + half, buf, bytes, flags + 1, uint64_t(i),
                                                  mori::core::atomicType::AMO_SET, peer, 0);
    }
    if (quietEvery > 0 && i % quietEvery == 0 && lane == 0) mori::shmem::ShmemQuietThread(peer);
  }
  if (lane == 0) mori::shmem::ShmemQuietThread(peer);
}

// pull == 0: each side pushes `bytes` into the peer's landing zone, then flags it.
// pull == 1: the initiator only flags; the responder pulls `bytes` from the initiator's source
// into its own landing zone, then flags back (the receive path of the new dispatch).
extern "C" __global__ __attribute__((visibility("default"))) void SmallLLXgmiPingPong(
    uint8_t* buf, uint64_t* flags, uint64_t* times, int peer, int iters, int bytes, int initiator,
    int half, int pull) {
  const int lane = threadIdx.x % warpSize;
  uint8_t* peerBuf = reinterpret_cast<uint8_t*>(mori::shmem::ShmemPtrP2p(uint64_t(buf), peer));
  uint64_t* peerFlags =
      reinterpret_cast<uint64_t*>(mori::shmem::ShmemPtrP2p(uint64_t(flags), peer));
  for (int i = 1; i <= iters; i++) {
    if (initiator) {
      if (!pull) WarpCopy(peerBuf + half, buf, bytes, lane);
      PublishFlag(peerFlags + 0, i, lane);
      if (lane == 0) {
        WaitAtLeast(flags + 1, i);
        times[i - 1] = wall_clock64();
      }
    } else {
      if (lane == 0) WaitAtLeast(flags + 0, i);
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      if (pull) {
        WarpCopy(buf + half, peerBuf, bytes, lane);
      } else {
        WarpCopy(peerBuf + half, buf, bytes, lane);
      }
      PublishFlag(peerFlags + 1, i, lane);
    }
  }
}
