// SPDX-License-Identifier: MIT
// RC6-B v9 notification protocol and eight-way io_uring. No host callback
// in a captured graph and no HIP calls on the storage threads.
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <liburing.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <fstream>
#include <memory>
#include <string>

#include "uring_pool.hpp"

namespace mori::prefetch {
namespace {
constexpr int kFault = 16384;
constexpr int kSlots = 2;

struct Ring {
  io_uring ring{};
  int fd = -1;
  // Fixed normal memory, separate from HIP-registered host allocations.
  alignas(4096) char bounce[kDepth * kBytes];

  bool open(int file) {
    if (io_uring_queue_init(kDepth, &ring, 0) < 0) return false;
    fd = file;
    iovec vec{bounce, sizeof(bounce)};
    return io_uring_register_buffers(&ring, &vec, 1) == 0;
  }
  char* buffer(int slot) { return bounce + slot * kBytes; }
  bool prepare(int slot, int64_t offset, bool write) {
    auto* sqe = io_uring_get_sqe(&ring);
    if (!sqe) return false;
    if (write)
      io_uring_prep_write_fixed(sqe, fd, buffer(slot), kBytes, offset, 0);
    else
      io_uring_prep_read_fixed(sqe, fd, buffer(slot), kBytes, offset, 0);
    sqe->user_data = slot;
    return true;
  }
  bool submit(int batch) {
    while (batch) {
      int n = io_uring_submit(&ring);
      if (n == -EINTR) continue;
      if (n <= 0 || n > batch) return false;
      batch -= n;
    }
    return true;
  }
  bool complete(uint64_t& slot, int& bytes) {
    io_uring_cqe* cqe = nullptr;
    int rc;
    do {
      __kernel_timespec ts{0, 500000000};
      rc = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
    } while (rc == -EINTR);
    if (rc || !cqe) return false;
    slot = cqe->user_data;
    bytes = cqe->res;
    io_uring_cqe_seen(&ring, cqe);
    return true;
  }
  ~Ring() {
    if (fd >= 0) io_uring_queue_exit(&ring);
  }
};

// FIEMAP only decides which ring receives an operation. All reads and writes
// still use private-file offsets. No assumption about an md name or chunk size.
bool stripes(int fd, dev_t dev, size_t blocks, std::vector<uint8_t>& placement) {
  const auto md = std::string("/sys/dev/block/") + std::to_string(major(dev)) + ":" +
                  std::to_string(minor(dev)) + "/md/";
  int disks = 0;
  uint64_t chunk = 0;
  std::string level;
  if (!(std::ifstream(md + "level") >> level) || level != "raid0" ||
      !(std::ifstream(md + "raid_disks") >> disks) || disks != kLanes ||
      !(std::ifstream(md + "chunk_size") >> chunk) || !chunk || chunk % kBytes)
    return false;
  // Only rely on the first, full-width zone. A different RAID0 layout
  // beyond the smallest member cannot be inferred from chunk size alone.
  uint64_t zone = UINT64_MAX;
  for (int i = 0; i < kLanes; ++i) {
    uint64_t kib;
    if (!(std::ifstream(md + "rd" + std::to_string(i) + "/size") >> kib) || kib == 0 ||
        kib > UINT64_MAX / (1024 * kLanes))
      return false;
    zone = std::min(zone, kib * 1024 / chunk * chunk * kLanes);
  }
  constexpr unsigned batch = 512;
  std::vector<uint64_t> buf((sizeof(fiemap) + batch * sizeof(fiemap_extent) + 7) / 8);
  auto* fm = reinterpret_cast<fiemap*>(buf.data());
  uint64_t pos = 0, size = blocks * kBytes;
  std::vector<uint8_t> result(blocks);
  while (pos < size) {
    fm->fm_start = pos;
    fm->fm_length = size - pos;
    fm->fm_flags = FIEMAP_FLAG_SYNC;
    fm->fm_extent_count = batch;
    if (ioctl(fd, FS_IOC_FIEMAP, fm) || !fm->fm_mapped_extents || fm->fm_mapped_extents > batch)
      return false;
    for (unsigned j = 0; j < fm->fm_mapped_extents && pos < size; ++j) {
      auto& e = fm->fm_extents[j];
      if (e.fe_logical != pos || e.fe_length == 0 || e.fe_physical % kBytes ||
          e.fe_length % kBytes || e.fe_physical >= zone || e.fe_length > zone - e.fe_physical ||
          (e.fe_flags & ~(FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_UNWRITTEN)))
        return false;
      const uint64_t length = std::min<uint64_t>(size - pos, e.fe_length);
      for (uint64_t off = 0; off < length; off += kBytes)
        result[(pos + off) / kBytes] = ((e.fe_physical + off) / chunk) % kLanes;
      pos += length;
    }
  }
  placement.swap(result);
  return true;
}

struct alignas(128) Bell {
  unsigned req;
  int layer;
  int nr, nw;
  alignas(64) unsigned ack;
  int status;
};

struct Slot {
  Bell* host = nullptr;
  Bell* gpu = nullptr;
  unsigned* seq = nullptr;
  char* data = nullptr;
  unsigned last = 0;

  bool init(char* ptr, int limit) {
    data = ptr;
    const size_t bytes = sizeof(Bell) + size_t(2) * limit * sizeof(int);
    if (hipHostMalloc(reinterpret_cast<void**>(&host), bytes,
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
      return false;
    std::memset(host, 0, sizeof(Bell));
    return hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu), host, 0) == hipSuccess &&
           hipMalloc(reinterpret_cast<void**>(&seq), sizeof(unsigned)) == hipSuccess &&
           hipMemset(seq, 0, sizeof(unsigned)) == hipSuccess;
  }
  ~Slot() {
    if (seq) hipFree(seq);
    if (host) hipHostFree(host);
  }
};

struct Engine {
  Pool<Ring> pool;
  Slot slots[kSlots];
  int limit = 0, khz = 0;
  std::atomic<bool> stop{false};
  std::thread owner;

  void poll() {
    int turn = 0;
    bool failed = false;
    while (!stop.load(std::memory_order_acquire)) {
      // The two streams may publish out of order and mixed layers may skip
      // slots. Do not require a fixed layer count, parity or step sequence.
      bool idle = true;
      for (int i = 0; i < kSlots; ++i) {
        auto& slot = slots[turn];
        turn ^= 1;
        auto* b = slot.host;
        // Pairs with publish's system-scope release. This slot cannot be
        // overwritten until after our ack and the GPU's successful acquire.
        const unsigned req = __atomic_load_n(&b->req, __ATOMIC_ACQUIRE);
        if (req == slot.last) continue;
        idle = false;
        const int* reads = reinterpret_cast<int*>(b + 1);
        if (req != slot.last + 1 || !req ||
            (!failed && !pool.run(b->layer, b->nr, b->nw, reads, reads + limit, slot.data)))
          failed = true;
        b->status = failed ? kFault : 0;
        slot.last = req;
        __atomic_store_n(&b->ack, req, __ATOMIC_RELEASE);
        break;
      }
      if (idle) std::this_thread::yield();
    }
  }
  ~Engine() {
    stop.store(true, std::memory_order_release);
    if (owner.joinable()) owner.join();
  }
};

// The stage must not be overwritten following a timeout, including a replay
// with a different fault tensor. Only a successful acquire advances seq.
__global__ void check_free(Bell* b, unsigned* seq, int* fault) {
  const auto k = *seq;
  if (k == UINT32_MAX ||
      __hip_atomic_load(&b->ack, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != k ||
      __hip_atomic_load(&b->req, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != k)
    atomicOr(fault, kFault);
}

__global__ void pack(Bell* b, int limit, int row, const int* counts, const int* reads,
                     const int* writes, int* fault) {
  if (*fault) return;
  const int nr = counts[0], nw = counts[1];
  if (nr < 0 || nr > limit || nw < 0 || nw > limit) {
    atomicOr(fault, kFault);
    return;
  }
  int* items = reinterpret_cast<int*>(b + 1);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (!tid) {
    b->layer = row;
    b->nr = nr;
    b->nw = nw;
  }
  for (int i = tid; i < nr || i < nw; i += gridDim.x * blockDim.x) {
    if (i < nr) items[i] = reads[i];
    if (i < nw) items[limit + i] = writes[i];
  }
}

__global__ void publish(Bell* b, unsigned* seq, const int* fault) {
  if (*fault) return;
  __threadfence_system();
  __hip_atomic_store(&b->req, *seq + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void acquire(Bell* b, unsigned* seq, int row, int* fault, uint64_t timeout) {
  const auto want = *seq + 1u;
  const auto start = wall_clock64();
  while (!*fault) {
    const unsigned done = __hip_atomic_load(&b->ack, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (done == want && b->layer == row && !b->status) {
      *seq = done;
      return;
    }
    if (done >= want || wall_clock64() - start > timeout) break;
    __builtin_amdgcn_s_sleep(4);
  }
  atomicOr(fault, kFault);
}
}  // namespace

extern "C" int mori_prefetch_abi() { return 1; }

extern "C" Engine* mori_prefetch_create(int fd, int span, int layers, int limit, int route, char* a,
                                        char* b) {
  struct stat st{};
  // Linux TemporaryFile uses O_TMPFILE or unlink-on-open. Reject named files.
  const int flags = fcntl(fd, F_GETFL);
  if (fd < 0 || span < 1 || layers < 1 || int64_t(span) * layers >= INT32_MAX || limit < 1 ||
      limit >= (1 << 27) || route < 0 || route > 2 || !a || !b || a == b || fstat(fd, &st) ||
      !S_ISREG(st.st_mode) || st.st_nlink || st.st_uid != geteuid() || (st.st_mode & 0077) ||
      st.st_size != int64_t(span) * layers * kBytes || flags < 0 || !(flags & O_DIRECT) ||
      (flags & O_ACCMODE) != O_RDWR)
    return nullptr;
  try {
    auto e = std::make_unique<Engine>();
    e->limit = limit;
    int device;
    if (route != 2 && !stripes(fd, st.st_dev, size_t(span) * layers, e->pool.placement) &&
        route == 1)
      return nullptr;
    if (!e->pool.init(fd, span, layers, limit) || !e->slots[0].init(a, limit) ||
        !e->slots[1].init(b, limit) || hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&e->khz, hipDeviceAttributeWallClockRate, device) != hipSuccess ||
        e->khz <= 0 || hipDeviceSynchronize() != hipSuccess)
      return nullptr;
    e->owner = std::thread([ptr = e.get()] { ptr->poll(); });
    return e.release();
  } catch (...) {
    return nullptr;
  }
}
extern "C" int mori_prefetch_routed(Engine* e) { return !e->pool.placement.empty(); }
// Sample after construction, before any submission. The caller accounts for
// Torch-owned staging. Includes inline bounce buffers and the placement vector.
// Excludes allocator padding, thread stacks, and OS-managed ring mappings.
extern "C" int mori_prefetch_storage(const Engine* e, uint64_t* host, uint64_t* device) {
  if (!e || !host || !device) return -1;
  *host = sizeof(Engine) + e->pool.placement.capacity() * sizeof(uint8_t);
  *host += kSlots * (sizeof(Bell) + 2ULL * e->limit * sizeof(int));
  for (const auto& lane : e->pool.lanes) *host += lane.jobs.capacity() * sizeof(Request);
  *device = kSlots * sizeof(unsigned);
  return 0;
}
extern "C" void mori_prefetch_destroy(Engine* e) { delete e; }

extern "C" int mori_prefetch_prepare(Engine* e, hipStream_t stream, int i, int* fault) {
  if (!e || unsigned(i) >= kSlots || !fault) return EINVAL;
  auto& s = e->slots[i];
  check_free<<<1, 1, 0, stream>>>(s.gpu, s.seq, fault);
  return int(hipGetLastError());
}
extern "C" int mori_prefetch_post(Engine* e, hipStream_t stream, int i, int row, const int* counts,
                                  const int* r, const int* w, int* fault) {
  if (!e || unsigned(i) >= kSlots || !counts || !r || !w || !fault) return EINVAL;
  auto& s = e->slots[i];
  pack<<<32, 128, 0, stream>>>(s.gpu, e->limit, row, counts, r, w, fault);
  if (hipGetLastError() != hipSuccess) return EIO;
  publish<<<1, 1, 0, stream>>>(s.gpu, s.seq, fault);
  return int(hipGetLastError());
}
extern "C" int mori_prefetch_join(Engine* e, hipStream_t stream, int i, int row, int* fault) {
  if (!e || unsigned(i) >= kSlots || !fault) return EINVAL;
  auto& s = e->slots[i];
  acquire<<<1, 1, 0, stream>>>(s.gpu, s.seq, row, fault, 500ull * e->khz);
  return int(hipGetLastError());
}
}  // namespace mori::prefetch
