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
#include "umbp/local/host_mem_allocator.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/syscall.h>

// Newer than some build images' headers; the kernel rejects what it lacks.
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
#ifndef PR_SET_VMA
#define PR_SET_VMA 0x53564d41
#endif
#ifndef PR_SET_VMA_ANON_NAME
#define PR_SET_VMA_ANON_NAME 0
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/env_time.h"
#include "umbp/common/parallel_for.h"

namespace mori::umbp {
namespace {

constexpr size_t kDefaultPageSize = 4096;

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif

struct ShmAllocRecord {
  int fd = -1;
  size_t size = 0;
  size_t active_registrations = 0;
  bool pending_free = false;
};

std::mutex& ShmRegistryMutex() {
  static std::mutex mu;
  return mu;
}

std::map<void*, ShmAllocRecord>& ShmRegistry() {
  static std::map<void*, ShmAllocRecord> registry;
  return registry;
}

#ifdef __linux__
int MemfdCreate(const char* name, unsigned int flags) {
#if defined(__NR_memfd_create)
  return static_cast<int>(syscall(__NR_memfd_create, name, flags));
#else
  (void)name;
  (void)flags;
  errno = ENOSYS;
  return -1;
#endif
}
#else
int MemfdCreate(const char* name, unsigned int flags) {
  (void)name;
  (void)flags;
  errno = ENOSYS;
  return -1;
}
#endif

size_t GetPageSize() {
  const long page = sysconf(_SC_PAGESIZE);
  return page > 0 ? static_cast<size_t>(page) : kDefaultPageSize;
}

bool IsPowerOfTwo(size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::optional<size_t> AlignUpChecked(size_t size, size_t alignment) {
  if (!IsPowerOfTwo(alignment)) return std::nullopt;
  if (size > std::numeric_limits<size_t>::max() - (alignment - 1)) {
    return std::nullopt;
  }
  return (size + (alignment - 1)) & ~(alignment - 1);
}

std::string ReadHugepageMeminfoSummary() {
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo.is_open()) return "HugePages_Total=? HugePages_Free=? Hugepagesize=?";

  std::string line;
  std::string total = "HugePages_Total=?";
  std::string free = "HugePages_Free=?";
  std::string size = "Hugepagesize=?";
  while (std::getline(meminfo, line)) {
    if (line.rfind("HugePages_Total:", 0) == 0) {
      total = line;
    } else if (line.rfind("HugePages_Free:", 0) == 0) {
      free = line;
    } else if (line.rfind("Hugepagesize:", 0) == 0) {
      size = line;
    }
  }
  return total + " " + free + " " + size;
}

// `fallback` names what the buffer gets instead.
void LogHugepageFallbackOnce(size_t size, size_t hugepage_size, int err, const char* fallback) {
  static std::once_flag once;
  std::call_once(once, [size, hugepage_size, err, fallback] {
    const std::string meminfo = ReadHugepageMeminfoSummary();
    MORI_UMBP_ERROR(
        "HostMemAllocator: MAP_HUGETLB allocation failed for size={} "
        "hugepage_size={} ({} pages; {}: {}); falling back to {}. "
        "If this buffer is registered with a GPU, kernel compaction can migrate those "
        "pages, and every migration stops this process's GPU queues until the driver "
        "re-validates the registration. Reserve enough hugepages (vm.nr_hugepages) "
        "before starting. {}",
        size, hugepage_size, hugepage_size ? (size + hugepage_size - 1) / hugepage_size : 0, err,
        std::strerror(err), fallback, meminfo);
  });
}

void LogNumaUnavailableOnce() {
  static std::once_flag once;
  std::call_once(once, [] {
    MORI_UMBP_WARN("HostMemAllocator: NUMA binding unavailable; continuing without binding");
  });
}

void TouchPages(void* ptr, size_t mapped_size, size_t stride) {
  volatile char* bytes = static_cast<volatile char*>(ptr);
  for (size_t offset = 0; offset < mapped_size; offset += stride) {
    bytes[offset] = bytes[offset];
  }
}

void PrefaultRange(void* ptr, size_t mapped_size, size_t stride) {
  if (ptr == nullptr || mapped_size == 0) return;

#ifdef MADV_POPULATE_WRITE
  if (madvise(ptr, mapped_size, MADV_POPULATE_WRITE) == 0) return;
  const int err = errno;
  MORI_UMBP_WARN(
      "HostMemAllocator: madvise(MADV_POPULATE_WRITE) failed ({}: {}); falling back "
      "to manual page touching",
      err, std::strerror(err));
#endif

  TouchPages(ptr, mapped_size, stride);
}

// ParallelFor also uses the calling thread. Restore its affinity after each
// chunk; a pool allocation must never leave a gRPC/startup thread pinned.
class ScopedNumaAffinity {
 public:
  explicit ScopedNumaAffinity(int node) {
#ifdef __linux__
    if (node < 0 || sched_getaffinity(0, sizeof(saved_), &saved_) != 0) return;
    std::ifstream input("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string token;
    cpu_set_t local;
    CPU_ZERO(&local);
    while (std::getline(input, token, ',')) {
      std::istringstream part(token);
      int first = -1, last = -1;
      if (!(part >> first)) continue;
      last = first;
      if (part.peek() == '-') {
        part.get();
        part >> last;
      }
      for (int cpu = std::max(0, first); cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &saved_)) CPU_SET(cpu, &local);
      }
    }
    if (CPU_COUNT(&local) > 0) changed_ = sched_setaffinity(0, sizeof(local), &local) == 0;
#endif
  }
  ~ScopedNumaAffinity() {
#ifdef __linux__
    if (changed_) (void)sched_setaffinity(0, sizeof(saved_), &saved_);
#endif
  }

 private:
#ifdef __linux__
  cpu_set_t saved_{};
  bool changed_ = false;
#endif
};

// Nodes that have CPUs to run a prefault worker on (memory-only nodes have an
// empty cpulist).
const std::vector<int>& NodesWithCpus() {
  static const std::vector<int> nodes = [] {
    std::vector<int> found;
    for (int node = 0; node < 256; ++node) {
      std::ifstream input("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
      std::string cpus;
      if (input && std::getline(input, cpus) && !cpus.empty()) found.push_back(node);
    }
    return found;
  }();
  return nodes;
}

// Workers split the mapping on `chunk` boundaries (the hugepage size for a
// hugetlb or THP mapping, so no two fault into one hugepage) and touch it
// every `stride` bytes if MADV_POPULATE_WRITE is unavailable.
void PrefaultPages(void* ptr, size_t mapped_size, size_t stride, size_t chunk,
                   const HostBufferOptions& opts) {
  // Avoid creating threads for small pools.
  const size_t pages = mapped_size / chunk;
  size_t workers = std::min<size_t>(std::clamp(opts.prefault_threads, 1, 16),
                                    std::max<size_t>(1, mapped_size / (64ULL << 20)));
  const auto& nodes = NodesWithCpus();
  const bool spread = opts.numa_node < 0 && opts.spread_prefault_across_nodes && nodes.size() > 1;
  // Whole rounds over the nodes, so first touch splits the mapping evenly.
  if (spread && workers >= nodes.size()) workers -= workers % nodes.size();
  if (workers == 1) {
    PrefaultRange(ptr, mapped_size, stride);
    return;
  }
  ParallelFor(workers, workers, [&](size_t i) {
    ScopedNumaAffinity affinity(spread ? nodes[i % nodes.size()] : opts.numa_node);
    const size_t begin = (pages / workers * i + std::min(i, pages % workers)) * chunk;
    const size_t count = (pages / workers + (i < pages % workers)) * chunk;
    PrefaultRange(static_cast<char*>(ptr) + begin, count, stride);
  });
}

#ifdef __linux__
int MbindMemory(void* ptr, size_t mapped_size, int numa_node, NumaBindMode mode) {
#if defined(__NR_mbind)
  if (ptr == nullptr || mapped_size == 0 || numa_node < 0) return 0;

  constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8;
  const size_t word_count = static_cast<size_t>(numa_node) / kBitsPerWord + 1;
  std::vector<unsigned long> nodemask(word_count, 0);
  nodemask[static_cast<size_t>(numa_node) / kBitsPerWord] =
      1UL << (static_cast<size_t>(numa_node) % kBitsPerWord);

  const long rc = syscall(
      __NR_mbind, ptr, mapped_size, mode == NumaBindMode::kPreferred ? MPOL_PREFERRED : MPOL_BIND,
      nodemask.data(), static_cast<unsigned long>(word_count * kBitsPerWord), 0UL);
  if (rc == 0) return 0;
  return -errno;
#else
  (void)ptr;
  (void)mapped_size;
  (void)numa_node;
  return -ENOSYS;
#endif
}
#else
int MbindMemory(void* ptr, size_t mapped_size, int numa_node, NumaBindMode mode) {
  (void)ptr;
  (void)mapped_size;
  (void)numa_node;
  return -ENOSYS;
}
#endif

void ApplyPostMappingPolicies(HostBufferHandle& handle, const HostBufferOptions& opts) {
  if (!handle.valid()) return;

  // A process that crashes stays until its core is written, with its connections
  // open and nobody to answer. That takes minutes for a pool, and a core has no use
  // for cached data.
  (void)madvise(handle.ptr, handle.mapped_size, MADV_DONTDUMP);

  if (opts.numa_node >= 0) {
    const int rc = MbindMemory(handle.ptr, handle.mapped_size, opts.numa_node, opts.numa_bind_mode);
    if (rc != 0 && opts.require_numa_binding) {
      MORI_UMBP_ERROR("HostMemAllocator: required mbind(node={}) failed ({}: {})", opts.numa_node,
                      -rc, std::strerror(-rc));
      HostMemAllocator{}.Free(handle);
      return;
    } else if (rc == -ENOSYS) {
      LogNumaUnavailableOnce();
    } else if (rc != 0 && opts.numa_bind_mode == NumaBindMode::kPreferred) {
      MORI_UMBP_ERROR(
          "HostMemAllocator: preferred mbind(node={}) failed ({}: {}); placement degraded",
          opts.numa_node, -rc, std::strerror(-rc));
    } else if (rc != 0) {
      MORI_UMBP_WARN("HostMemAllocator: mbind(node={}) failed ({}: {})", opts.numa_node, -rc,
                     std::strerror(-rc));
    }
  }

  if (opts.prefault) {
    const bool is_hugetlb = handle.actual_backing == HostBufferBacking::kAnonymousHugetlb ||
                            handle.actual_backing == HostBufferBacking::kAnonymousShmHugetlb;
    const size_t stride = is_hugetlb ? handle.actual_alignment : GetPageSize();
    PrefaultPages(handle.ptr, handle.mapped_size, stride, stride, opts);
  }
}

bool TryBuildHugepageFlags(size_t hugepage_size, int* out_flags) {
  if (!out_flags || !IsPowerOfTwo(hugepage_size)) return false;
#ifdef MAP_HUGE_SHIFT
  *out_flags = __builtin_ctzll(hugepage_size) << MAP_HUGE_SHIFT;
#else
  *out_flags = 0;
#endif
  return true;
}

// UMBP_HOST_USE_THP=1: back plain anonymous buffers with transparent
// hugepages (madvise(MADV_HUGEPAGE) on a 2 MiB-aligned mapping), so
// registration sees 2 MiB pages without a vm.nr_hugepages reservation.
// Opt-in: THP by default regressed fill speed on hosts with fragmented
// memory (#679 reverted in #687).
constexpr size_t kThpSize = 2ULL * 1024 * 1024;

// Only a buffer of at least one hugepage that is prefaulted here: coverage is
// verified and MADV_NOHUGEPAGE applied before anything registers it, and a
// lazy buffer (e.g. the per-Get re-cache copy) would otherwise compact on its
// hot path for no registration benefit.
bool ThpWanted(size_t size, const HostBufferOptions& opts) {
  return size >= kThpSize && opts.prefault && GetEnvBool("UMBP_HOST_USE_THP", false);
}

// What a hugetlb request that fell back to kAnonymous gets.
const char* AnonymousFallbackName(size_t size, const HostBufferOptions& opts) {
  return ThpWanted(size, opts)
             ? "anonymous pages with transparent hugepages (UMBP_HOST_USE_THP; coverage is logged "
               "per buffer)"
             : "anonymous 4 KiB pages";
}

// Why this process cannot get THP, or empty when it can.
std::string ThpUnavailableReason() {
  static const std::string mode = [] {
    std::ifstream input("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string line;
    std::getline(input, line);
    return line;
  }();
  if (mode.empty()) return "this kernel has no transparent hugepages";
  if (mode.find("[never]") != std::string::npos) {
    return "/sys/kernel/mm/transparent_hugepage/enabled is never";
  }
#if defined(__linux__) && defined(PR_GET_THP_DISABLE)
  if (prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) == 1) {
    return "THP is disabled for this process (PR_SET_THP_DISABLE)";
  }
#endif
  return {};
}

void LogThpUnavailableOnce(const std::string& reason) {
  static std::once_flag once;
  std::call_once(once, [&reason] {
    MORI_UMBP_WARN("HostMemAllocator: UMBP_HOST_USE_THP is set but {}; using 4 KiB pages", reason);
  });
}

#ifdef __linux__
// PAGEMAP_SCAN (Linux 6.7), declared here for older kernel headers.
struct PageRegion {
  uint64_t start, end, categories;
};
struct PmScanArg {
  uint64_t size, flags, start, end, walk_end, vec, vec_len, max_pages;
  uint64_t category_inverted, category_mask, category_anyof_mask, return_mask;
};
constexpr unsigned long kPagemapScan = _IOWR('f', 16, PmScanArg);
constexpr uint64_t kPageIsHuge = 1ULL << 6;  // PMD-mapped THP or hugetlb

// Huge-mapped bytes of [begin, end), from this range's page tables only.
// nullopt on a kernel without PAGEMAP_SCAN.
std::optional<size_t> PagemapScanHugeBytes(uintptr_t begin, uintptr_t end) {
  const int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return std::nullopt;
  PageRegion regions[64];
  size_t huge = 0;
  // PAGEMAP_SCAN requires a page-aligned start and rounds the end up.
  // Count only the requested bytes of the first and last pages.
  for (uintptr_t cursor = begin - begin % GetPageSize(); cursor < end;) {
    PmScanArg arg{};
    arg.size = sizeof(arg);
    arg.start = cursor;
    arg.end = end;
    arg.vec = reinterpret_cast<uintptr_t>(regions);
    arg.vec_len = std::size(regions);
    arg.category_mask = kPageIsHuge;
    arg.return_mask = kPageIsHuge;
    const long found = ioctl(fd, kPagemapScan, &arg);
    if (found < 0 || arg.walk_end <= cursor) {
      close(fd);
      return std::nullopt;
    }
    for (long i = 0; i < found; ++i) {
      const auto lo = std::max<uint64_t>(begin, regions[i].start);
      const auto hi = std::min<uint64_t>(end, regions[i].end);
      if (hi > lo) huge += hi - lo;
    }
    cursor = arg.walk_end;
  }
  close(fd);
  return huge;
}
#endif

std::optional<size_t> HugeBackedBytesImpl(const void* ptr, size_t size) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
  if (size > std::numeric_limits<uintptr_t>::max() - begin) return std::nullopt;
  const uintptr_t end = begin + size;
#ifdef __linux__
  if (auto huge = PagemapScanHugeBytes(begin, end)) return huge;
#endif
  std::ifstream smaps("/proc/self/smaps");
  if (!smaps.is_open()) return std::nullopt;
  return detail::SmapsHugeBytes(smaps, begin, end);
}

// One hugepage-sized chunk per prefault worker unit, so two workers never
// fault into the same PMD.
void PrefaultThp(HostBufferHandle& handle, const HostBufferOptions& opts) {
  HostBufferOptions no_prefault = opts;
  no_prefault.prefault = false;
  ApplyPostMappingPolicies(handle, no_prefault);
  if (!handle.valid()) return;
  PrefaultPages(handle.ptr, handle.mapped_size, GetPageSize(), kThpSize, opts);
}

HostBufferHandle AllocAnonymousBasePages(size_t size, const HostBufferOptions& opts) {
  HostBufferHandle handle;
  const size_t page_size = GetPageSize();
  const std::optional<size_t> mapped_size = AlignUpChecked(size, page_size);
  if (!mapped_size.has_value()) return handle;

  void* ptr =
      mmap(nullptr, *mapped_size, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
  if (ptr == MAP_FAILED) return handle;

  handle.ptr = ptr;
  handle.requested_size = size;
  handle.mapped_size = *mapped_size;
  handle.actual_backing = HostBufferBacking::kAnonymous;
  handle.actual_alignment = page_size;
  ApplyPostMappingPolicies(handle, opts);
  return handle;
}

HostBufferHandle AllocAnonymousThp(size_t size, const HostBufferOptions& opts) {
  HostBufferHandle handle;
  const std::optional<size_t> mapped_size = AlignUpChecked(size, kThpSize);
  if (!mapped_size.has_value() || *mapped_size > std::numeric_limits<size_t>::max() - kThpSize) {
    return handle;
  }

  // mmap only guarantees base-page alignment: over-map by one hugepage and
  // trim, so every 2 MiB of the buffer can be a single PMD mapping.
  const size_t reserve = *mapped_size + kThpSize;
  void* raw = mmap(nullptr, reserve, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
  if (raw == MAP_FAILED) return handle;
  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned = (raw_addr + kThpSize - 1) & ~(kThpSize - 1);
  const size_t head = aligned - raw_addr;
  const size_t tail = reserve - head - *mapped_size;
  if (head > 0) munmap(raw, head);
  if (tail > 0) munmap(reinterpret_cast<void*>(aligned + *mapped_size), tail);
  void* ptr = reinterpret_cast<void*>(aligned);

#if defined(__linux__) && defined(PR_SET_VMA_ANON_NAME)
  // A name of its own keeps the kernel from merging this mapping with a
  // neighbour (another buffer mid-prefault, or a foreign MADV_HUGEPAGE
  // mapping), which would blur its smaps coverage.  Best effort: needs
  // CONFIG_ANON_VMA_NAME, and PAGEMAP_SCAN does not depend on it.
  static std::atomic<uint64_t> next_name{0};
  const std::string name = "umbp_thp_" + std::to_string(next_name.fetch_add(1));
  (void)prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, ptr, *mapped_size, name.c_str());
#endif

  // Must precede the first fault (mbind does not fault; prefault does).
  if (madvise(ptr, *mapped_size, MADV_HUGEPAGE) != 0) {
    const int err = errno;
    munmap(ptr, *mapped_size);
    LogThpUnavailableOnce(std::string("madvise(MADV_HUGEPAGE) failed (") + std::to_string(err) +
                          ": " + std::strerror(err) + ")");
    return AllocAnonymousBasePages(size, opts);
  }

  handle.ptr = ptr;
  handle.requested_size = size;
  handle.mapped_size = *mapped_size;
  handle.actual_backing = HostBufferBacking::kAnonymous;
  handle.actual_alignment = GetPageSize();
  PrefaultThp(handle, opts);
  if (!handle.valid()) return handle;

  std::optional<size_t> backed = HugeBackedBytesImpl(handle.ptr, handle.mapped_size);
  if (backed.has_value() && *backed < handle.mapped_size) {
    // Fill the shortfall synchronously before giving up on 2 MiB pages
    // (Linux 6.1+; older kernels reject it and keep the shortfall).
    if (madvise(handle.ptr, handle.mapped_size, MADV_COLLAPSE) == 0 || errno != EINVAL) {
      const size_t before = *backed;
      backed = HugeBackedBytesImpl(handle.ptr, handle.mapped_size);
      MORI_UMBP_INFO("HostMemAllocator: MADV_COLLAPSE raised THP coverage of size={} from {} to {}",
                     handle.mapped_size, before, backed.value_or(0));
    }
  }
  if (backed.has_value() && *backed >= handle.mapped_size) {
    // Every PMD is huge: registration may treat the buffer as 2 MiB pages.
    handle.actual_alignment = kThpSize;
    MORI_UMBP_INFO("HostMemAllocator: THP buffer size={} fully backed by 2 MiB pages",
                   handle.mapped_size);
  } else {
    MORI_UMBP_WARN(
        "HostMemAllocator: THP buffer size={} only {} bytes ({:.1f}%) backed by 2 MiB pages; "
        "reporting 4 KiB pages. Free memory is fragmented (page cache or long uptime): drop "
        "caches / compact memory before starting, or reserve hugetlb pages "
        "(UMBP_DRAM_USE_HUGEPAGES=1)",
        handle.mapped_size, backed.value_or(0),
        backed.has_value() ? 100.0 * static_cast<double>(*backed) / handle.mapped_size : 0.0);
  }
  // Everything is faulted in; stop khugepaged from collapsing the 4 KiB
  // remainder later.  Coverage is not re-checked after registration: mori-io
  // pins lazily, on the first transfer, and a long-term pin migrates only
  // ZONE_MOVABLE/CMA pages, which ordinary anonymous memory is not.
  (void)madvise(handle.ptr, handle.mapped_size, MADV_NOHUGEPAGE);
  return handle;
}

HostBufferHandle AllocAnonymous(size_t size, const HostBufferOptions& opts) {
  if (size == 0) return {};
  // A buffer under one hugepage cannot hold one; keep it at base pages
  // rather than round it up to 2 MiB.
  if (ThpWanted(size, opts)) {
    const std::string reason = ThpUnavailableReason();
    if (reason.empty()) return AllocAnonymousThp(size, opts);
    LogThpUnavailableOnce(reason);
  }
  return AllocAnonymousBasePages(size, opts);
}

HostBufferHandle AllocAnonymousShm(size_t size, const HostBufferOptions& opts) {
  HostBufferHandle handle;
  if (size == 0) return handle;

  const size_t page_size = GetPageSize();
  const std::optional<size_t> mapped_size = AlignUpChecked(size, page_size);
  if (!mapped_size.has_value()) return handle;

  const int fd = MemfdCreate("umbp_host_buffer", MFD_CLOEXEC);
  if (fd < 0) {
    const int err = errno;
    MORI_UMBP_WARN("HostMemAllocator: memfd_create failed ({}: {})", err, std::strerror(err));
    return handle;
  }

  if (ftruncate(fd, static_cast<off_t>(*mapped_size)) != 0) {
    const int err = errno;
    MORI_UMBP_WARN("HostMemAllocator: ftruncate(memfd, {}) failed ({}: {})", *mapped_size, err,
                   std::strerror(err));
    close(fd);
    return handle;
  }

  void* ptr = mmap(nullptr, *mapped_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    const int err = errno;
    MORI_UMBP_WARN("HostMemAllocator: mmap(memfd, {}) failed ({}: {})", *mapped_size, err,
                   std::strerror(err));
    close(fd);
    return handle;
  }

  handle.ptr = ptr;
  handle.requested_size = size;
  handle.mapped_size = *mapped_size;
  handle.actual_backing = HostBufferBacking::kAnonymousShm;
  handle.actual_alignment = page_size;

  {
    std::lock_guard<std::mutex> lock(ShmRegistryMutex());
    ShmAllocRecord record;
    record.fd = fd;
    record.size = *mapped_size;
    record.active_registrations = 0;
    ShmRegistry()[ptr] = record;
  }

  ApplyPostMappingPolicies(handle, opts);
  return handle;
}

// MFD_HUGE_*/MAP_HUGE_* share the same bit-shift encoding, so
// TryBuildHugepageFlags() covers both calls below. Falls back to
// AllocAnonymousShm, not AllocAnonymousHugetlb's AllocAnonymous, so
// fd-handoff still works if hugepages are unavailable.
HostBufferHandle AllocAnonymousShmHugetlb(size_t size, const HostBufferOptions& opts) {
  HostBufferHandle handle;
  if (size == 0) return handle;
  if (!IsPowerOfTwo(opts.hugepage_size)) {
    MORI_UMBP_WARN(
        "HostMemAllocator: invalid hugepage_size={}; falling back to AnonymousShm (4 KiB pages)",
        opts.hugepage_size);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymousShm;
    return AllocAnonymousShm(size, fallback);
  }

  const std::optional<size_t> mapped_size = AlignUpChecked(size, opts.hugepage_size);
  if (!mapped_size.has_value()) return handle;

#if !defined(MFD_HUGETLB) || !defined(MAP_HUGETLB)
  LogHugepageFallbackOnce(size, opts.hugepage_size, ENOTSUP, "anonymous shared 4 KiB pages");
  HostBufferOptions fallback = opts;
  fallback.backing = HostBufferBacking::kAnonymousShm;
  return AllocAnonymousShm(size, fallback);
#else
  int hugepage_flags = 0;
  if (!TryBuildHugepageFlags(opts.hugepage_size, &hugepage_flags)) {
    MORI_UMBP_WARN(
        "HostMemAllocator: cannot encode hugepage_size={} with this libc/kernel header set; "
        "falling back to AnonymousShm (4 KiB pages)",
        opts.hugepage_size);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymousShm;
    return AllocAnonymousShm(size, fallback);
  }

  const int fd =
      MemfdCreate("umbp_host_buffer_hugetlb", MFD_CLOEXEC | MFD_HUGETLB | hugepage_flags);
  if (fd < 0) {
    LogHugepageFallbackOnce(size, opts.hugepage_size, errno, "anonymous shared 4 KiB pages");
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymousShm;
    return AllocAnonymousShm(size, fallback);
  }

  if (ftruncate(fd, static_cast<off_t>(*mapped_size)) != 0) {
    const int err = errno;
    MORI_UMBP_WARN("HostMemAllocator: ftruncate(hugetlb memfd, {}) failed ({}: {})", *mapped_size,
                   err, std::strerror(err));
    close(fd);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymousShm;
    return AllocAnonymousShm(size, fallback);
  }

  void* ptr = mmap(nullptr, *mapped_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_HUGETLB, fd, 0);
  if (ptr == MAP_FAILED) {
    LogHugepageFallbackOnce(size, opts.hugepage_size, errno, "anonymous shared 4 KiB pages");
    close(fd);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymousShm;
    return AllocAnonymousShm(size, fallback);
  }

  handle.ptr = ptr;
  handle.requested_size = size;
  handle.mapped_size = *mapped_size;
  handle.actual_backing = HostBufferBacking::kAnonymousShmHugetlb;
  handle.actual_alignment = opts.hugepage_size;

  {
    std::lock_guard<std::mutex> lock(ShmRegistryMutex());
    ShmAllocRecord record;
    record.fd = fd;
    record.size = *mapped_size;
    record.active_registrations = 0;
    ShmRegistry()[ptr] = record;
  }

  ApplyPostMappingPolicies(handle, opts);
  return handle;
#endif
}

HostBufferHandle AllocAnonymousHugetlb(size_t size, const HostBufferOptions& opts) {
  HostBufferHandle handle;
  if (size == 0) return handle;
  if (!IsPowerOfTwo(opts.hugepage_size)) {
    MORI_UMBP_WARN("HostMemAllocator: invalid hugepage_size={}; falling back to anonymous pages",
                   opts.hugepage_size);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymous;
    return AllocAnonymous(size, fallback);
  }

  const std::optional<size_t> mapped_size = AlignUpChecked(size, opts.hugepage_size);
  if (!mapped_size.has_value()) return handle;

#ifndef MAP_HUGETLB
  LogHugepageFallbackOnce(size, opts.hugepage_size, ENOTSUP, AnonymousFallbackName(size, opts));
  HostBufferOptions fallback = opts;
  fallback.backing = HostBufferBacking::kAnonymous;
  return AllocAnonymous(size, fallback);
#else
  int hugepage_flags = 0;
  if (!TryBuildHugepageFlags(opts.hugepage_size, &hugepage_flags)) {
    MORI_UMBP_WARN(
        "HostMemAllocator: cannot encode hugepage_size={} with this libc/kernel header set; "
        "falling back to anonymous pages",
        opts.hugepage_size);
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymous;
    return AllocAnonymous(size, fallback);
  }

  const int flags = MAP_ANONYMOUS | MAP_PRIVATE | MAP_HUGETLB | hugepage_flags;
  void* ptr = mmap(nullptr, *mapped_size, PROT_READ | PROT_WRITE, flags, -1, 0);
  if (ptr == MAP_FAILED) {
    const int err = errno;  // before AnonymousFallbackName, which may log
    LogHugepageFallbackOnce(size, opts.hugepage_size, err, AnonymousFallbackName(size, opts));
    HostBufferOptions fallback = opts;
    fallback.backing = HostBufferBacking::kAnonymous;
    return AllocAnonymous(size, fallback);
  }

  handle.ptr = ptr;
  handle.requested_size = size;
  handle.mapped_size = *mapped_size;
  handle.actual_backing = HostBufferBacking::kAnonymousHugetlb;
  handle.actual_alignment = opts.hugepage_size;
  ApplyPostMappingPolicies(handle, opts);
  return handle;
#endif
}

}  // namespace

namespace detail {
// VMAs come in ascending address order, so the scan stops past `end`.  A VMA
// can be wider than the range (adjacent anonymous mappings merge), so it is
// credited only with the huge bytes that cannot lie outside the range, a
// lower bound; under-reporting falls back to 4 KiB pages.
std::optional<size_t> SmapsHugeBytes(std::istream& smaps, uintptr_t begin, uintptr_t end) {
  size_t backed = 0;
  size_t vma_huge = 0;
  bool in_range = false;
  uintptr_t vma_begin = 0, vma_end = 0;
  auto credit = [&] {
    if (!in_range) return;
    const size_t overlap =
        std::min<uintptr_t>(end, vma_end) - std::max<uintptr_t>(begin, vma_begin);
    const size_t outside = (vma_end - vma_begin) - overlap;
    if (vma_huge > outside) backed += std::min<size_t>(vma_huge - outside, overlap);
  };
  std::string line;
  while (std::getline(smaps, line)) {
    // VMA headers ("lo-hi perms ...") are the only lines whose first token
    // does not end in ':'.
    const std::string first = line.substr(0, line.find(' '));
    if (!first.empty() && first.back() != ':') {
      const size_t dash = first.find('-');
      if (dash == std::string::npos) continue;
      credit();
      // strtoull, not stoull: the allocator must not throw.
      vma_begin = std::strtoull(first.c_str(), nullptr, 16);
      vma_end = std::strtoull(first.c_str() + dash + 1, nullptr, 16);
      if (vma_begin >= end) return backed;
      in_range = vma_end > begin && vma_end > vma_begin;
      vma_huge = 0;
      continue;
    }
    if (!in_range) continue;
    for (const char* key : {"AnonHugePages:", "Shared_Hugetlb:", "Private_Hugetlb:"}) {
      const size_t key_len = std::strlen(key);
      if (line.compare(0, key_len, key) == 0) {
        vma_huge += std::strtoull(line.c_str() + key_len, nullptr, 10) * 1024;
        break;
      }
    }
  }
  credit();
  return backed;
}
}  // namespace detail

std::optional<size_t> HostMemAllocator::HugeBackedBytes(const void* ptr, size_t size) {
  if (ptr == nullptr || size == 0) return std::nullopt;
  return HugeBackedBytesImpl(ptr, size);
}

HostBufferHandle HostMemAllocator::Alloc(size_t size, const HostBufferOptions& opts) {
  switch (opts.backing) {
    case HostBufferBacking::kAnonymous:
      return AllocAnonymous(size, opts);
    case HostBufferBacking::kAnonymousHugetlb:
      return AllocAnonymousHugetlb(size, opts);
    case HostBufferBacking::kAnonymousShm:
      return AllocAnonymousShm(size, opts);
    case HostBufferBacking::kAnonymousShmHugetlb:
      return AllocAnonymousShmHugetlb(size, opts);
    default:
      return {};
  }
}

void HostMemAllocator::Free(HostBufferHandle& handle) {
  if (!handle.valid()) return;

  void* ptr_to_unmap = handle.ptr;
  size_t size_to_unmap = handle.mapped_size;
  bool defer_unmap = false;
  int fd_to_close = -1;
  if (handle.actual_backing == HostBufferBacking::kAnonymousShm ||
      handle.actual_backing == HostBufferBacking::kAnonymousShmHugetlb) {
    std::lock_guard<std::mutex> lock(ShmRegistryMutex());
    auto it = ShmRegistry().find(handle.ptr);
    if (it != ShmRegistry().end()) {
      if (it->second.active_registrations > 0) {
        MORI_UMBP_WARN(
            "HostMemAllocator: freeing AnonymousShm buffer ptr={} while {} active registration(s) "
            "still reference it; deferring munmap/close until deregistration",
            handle.ptr, it->second.active_registrations);
        it->second.pending_free = true;
        defer_unmap = true;
      } else {
        fd_to_close = it->second.fd;
        ShmRegistry().erase(it);
      }
    }
  }

  handle.ptr = nullptr;
  handle.requested_size = 0;
  handle.mapped_size = 0;

  if (defer_unmap) return;

  if (munmap(ptr_to_unmap, size_to_unmap) != 0) {
    const int err = errno;
    MORI_UMBP_WARN(
        "HostMemAllocator: munmap failed ({}: {}); invalidating handle anyway "
        "to prevent a possible double-free of a reused VA range",
        err, std::strerror(err));
  }

  if (fd_to_close >= 0) close(fd_to_close);
}

std::optional<HostMemAllocator::ShmAllocation> HostMemAllocator::LookupShmAllocation(uintptr_t ptr,
                                                                                     size_t size) {
  if (ptr == 0 || size == 0) return std::nullopt;
  if (ptr > std::numeric_limits<uintptr_t>::max() - (size - 1)) return std::nullopt;

  std::lock_guard<std::mutex> lock(ShmRegistryMutex());
  auto& registry = ShmRegistry();
  auto it = registry.upper_bound(reinterpret_cast<void*>(ptr));
  if (it == registry.begin()) return std::nullopt;
  --it;

  uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  uintptr_t end = base + it->second.size;
  uintptr_t req_end = ptr + size;
  if (ptr < base || req_end > end || it->second.fd < 0 || it->second.pending_free) {
    return std::nullopt;
  }

  ShmAllocation allocation;
  allocation.base = it->first;
  allocation.mapped_size = it->second.size;
  allocation.fd = it->second.fd;
  return allocation;
}

std::optional<HostMemAllocator::ShmAllocation> HostMemAllocator::AcquireShmAllocation(uintptr_t ptr,
                                                                                      size_t size) {
  if (ptr == 0 || size == 0) return std::nullopt;
  if (ptr > std::numeric_limits<uintptr_t>::max() - (size - 1)) return std::nullopt;

  std::lock_guard<std::mutex> lock(ShmRegistryMutex());
  auto& registry = ShmRegistry();
  auto it = registry.upper_bound(reinterpret_cast<void*>(ptr));
  if (it == registry.begin()) return std::nullopt;
  --it;

  uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  uintptr_t end = base + it->second.size;
  uintptr_t req_end = ptr + size;
  if (ptr < base || req_end > end || it->second.fd < 0 || it->second.pending_free) {
    return std::nullopt;
  }

  ++it->second.active_registrations;
  ShmAllocation allocation;
  allocation.base = it->first;
  allocation.mapped_size = it->second.size;
  allocation.fd = it->second.fd;
  return allocation;
}

void HostMemAllocator::ReleaseShmAllocation(uintptr_t base_ptr) {
  void* ptr_to_unmap = nullptr;
  size_t size_to_unmap = 0;
  int fd_to_close = -1;
  {
    std::lock_guard<std::mutex> lock(ShmRegistryMutex());
    auto it = ShmRegistry().find(reinterpret_cast<void*>(base_ptr));
    if (it == ShmRegistry().end()) return;
    if (it->second.active_registrations > 0) --it->second.active_registrations;
    if (it->second.active_registrations == 0 && it->second.pending_free) {
      ptr_to_unmap = it->first;
      size_to_unmap = it->second.size;
      fd_to_close = it->second.fd;
      ShmRegistry().erase(it);
    }
  }

  if (ptr_to_unmap) {
    if (munmap(ptr_to_unmap, size_to_unmap) != 0) {
      const int err = errno;
      MORI_UMBP_WARN("HostMemAllocator: deferred munmap failed ({}: {})", err, std::strerror(err));
    }
    if (fd_to_close >= 0) close(fd_to_close);
  }
}

}  // namespace mori::umbp
