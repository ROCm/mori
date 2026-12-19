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

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>

namespace mori::umbp {

enum class HostBufferBacking : int {
  kAnonymous = 0,
  kAnonymousHugetlb = 1,
  kAnonymousShm = 2,
  // Like kAnonymousShm (fd-shareable via memfd+SCM_RIGHTS) but hugetlbfs-
  // backed (MFD_HUGETLB+MAP_HUGETLB): some RDMA NICs have a small MTT table
  // and cannot register a large 4 KiB-paged region.
  kAnonymousShmHugetlb = 3,
};

enum class NumaBindMode { kBind, kPreferred };

struct HostBufferOptions {
  HostBufferBacking backing = HostBufferBacking::kAnonymous;
  size_t hugepage_size = 2ULL * 1024 * 1024;
  int numa_node = -1;
  bool prefault = true;
  NumaBindMode numa_bind_mode = NumaBindMode::kBind;
  bool require_numa_binding = false;  // Preserve best-effort binding for existing callers.
  int prefault_threads = 1;
  // Unbound mappings only: run prefault worker i on NUMA node i % N, so first
  // touch spreads the chunks evenly instead of filling one node first.
  bool spread_prefault_across_nodes = false;
};

struct HostBufferHandle {
  void* ptr = nullptr;
  size_t requested_size = 0;
  size_t mapped_size = 0;
  HostBufferBacking actual_backing = HostBufferBacking::kAnonymous;
  size_t actual_alignment = 0;

  bool valid() const { return ptr != nullptr; }
};

class HostMemAllocator {
 public:
  struct ShmAllocation {
    void* base = nullptr;
    size_t mapped_size = 0;
    int fd = -1;
  };

  HostMemAllocator() = default;
  ~HostMemAllocator() = default;

  // Allocates a host buffer per `opts`. Returns an invalid handle
  // (`!handle.valid()`) on failure; never throws. On `kAnonymousHugetlb`
  // failure (e.g. nr_hugepages == 0), retries with `kAnonymous` and
  // returns a valid handle whose `actual_backing == kAnonymous`.
  HostBufferHandle Alloc(size_t size, const HostBufferOptions& opts);

  // Releases the mapping described by `handle` and invalidates the handle in
  // place: on return, `handle.ptr == nullptr` and `mapped_size == 0`.
  // Idempotent — calling Free with an already-invalid handle is a no-op.
  // Crucially, the handle is invalidated even when the underlying munmap
  // fails (a WARN is logged), to prevent a subsequent Free from munmap'ing
  // an address the kernel may have reused for a later mmap().
  void Free(HostBufferHandle& handle);

  // Look up a live kAnonymousShm allocation containing [ptr, ptr + size).
  // The returned fd is owned by the allocator registry; callers may pass it
  // through SCM_RIGHTS but must not close it.
  static std::optional<ShmAllocation> LookupShmAllocation(uintptr_t ptr, size_t size);

  // Acquire/Release a live shm allocation while its fd is being handed to, or
  // remains registered with, another process.  Acquire increments the registry's
  // active reference count before returning the fd, closing the lookup/use
  // race with Free().
  static std::optional<ShmAllocation> AcquireShmAllocation(uintptr_t ptr, size_t size);
  static void ReleaseShmAllocation(uintptr_t base);

  // Bytes of [ptr, ptr + size) mapped by hugepages (PMD-mapped THP or
  // hugetlb), a lower bound; nullopt when it cannot be read.  Exact via
  // PAGEMAP_SCAN (Linux 6.7+), otherwise from /proc/self/smaps.
  static std::optional<size_t> HugeBackedBytes(const void* ptr, size_t size);
};

// "hugetlb", "THP" (anonymous, reported as hugepages) or "anonymous".
inline const char* HostBackingName(const HostBufferHandle& handle) {
  if (handle.actual_backing == HostBufferBacking::kAnonymousHugetlb ||
      handle.actual_backing == HostBufferBacking::kAnonymousShmHugetlb) {
    return "hugetlb";
  }
  // Plain anonymous memory reports a hugepage size only when THP backs it all.
  return handle.actual_backing == HostBufferBacking::kAnonymous &&
                 handle.actual_alignment >= 2ULL * 1024 * 1024
             ? "THP"
             : "anonymous";
}

namespace detail {
// Lower bound on the hugepage bytes of [begin, end) from /proc/self/smaps
// text.  Exposed for tests.
std::optional<size_t> SmapsHugeBytes(std::istream& smaps, uintptr_t begin, uintptr_t end);
}  // namespace detail

}  // namespace mori::umbp
