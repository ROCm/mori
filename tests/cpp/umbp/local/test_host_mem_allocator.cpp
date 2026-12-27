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

#include "umbp/local/host_mem_allocator.h"

#ifdef __linux__
#include <dirent.h>
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#endif

// The checks below are plain asserts; keep them live in Release test builds.
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace mori::umbp;

namespace {

constexpr size_t kHugepage2Mb = 2ULL * 1024 * 1024;

struct HugepageInfo {
  size_t total = 0;
  size_t free = 0;
  size_t size_bytes = 0;
};

size_t GetPageSize() {
  const long page = sysconf(_SC_PAGESIZE);
  return page > 0 ? static_cast<size_t>(page) : 4096ULL;
}

size_t AlignUp(size_t size, size_t alignment) { return (size + alignment - 1) & ~(alignment - 1); }

HugepageInfo ReadHugepageInfo() {
  HugepageInfo info;
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo.is_open()) return info;

  std::string line;
  while (std::getline(meminfo, line)) {
    if (line.rfind("HugePages_Total:", 0) == 0) {
      std::istringstream iss(line.substr(std::strlen("HugePages_Total:")));
      iss >> info.total;
    } else if (line.rfind("HugePages_Free:", 0) == 0) {
      std::istringstream iss(line.substr(std::strlen("HugePages_Free:")));
      iss >> info.free;
    } else if (line.rfind("Hugepagesize:", 0) == 0) {
      std::istringstream iss(line.substr(std::strlen("Hugepagesize:")));
      size_t value = 0;
      std::string unit;
      if (iss >> value) {
        info.size_bytes = (iss >> unit) && unit == "kB" ? value * 1024ULL : value;
      }
    }
  }
  return info;
}

bool CanAttemptHugepageAlloc(size_t bytes, size_t hugepage_size) {
  const HugepageInfo info = ReadHugepageInfo();
  if (info.total == 0 || info.free == 0 || info.size_bytes == 0) return false;
  if (info.size_bytes != hugepage_size) return false;
  return info.free * info.size_bytes >= AlignUp(bytes, hugepage_size);
}

void TouchRange(const HostBufferHandle& handle) {
  assert(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  bytes[0] = 0x1A;
  bytes[handle.requested_size - 1] = 0xC3;
  assert(bytes[0] == 0x1A);
  assert(bytes[handle.requested_size - 1] == 0xC3);
}

void TestAnonymousAllocFreeRoundTrip() {
  std::printf("  AnonymousAllocFreeRoundTrip...\n");
  HostMemAllocator allocator;

  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymous;
  auto handle = allocator.Alloc(12345, opts);
  assert(handle.valid());
  assert(handle.requested_size == 12345);
  assert(handle.actual_backing == HostBufferBacking::kAnonymous);
  assert(handle.actual_alignment == GetPageSize());
  assert(handle.mapped_size >= handle.requested_size);
  assert(handle.mapped_size % GetPageSize() == 0);
  assert(reinterpret_cast<uintptr_t>(handle.ptr) % handle.actual_alignment == 0);
  assert(!HostMemAllocator::HugeBackedBytes(handle.ptr, std::numeric_limits<size_t>::max()));
  TouchRange(handle);

  allocator.Free(handle);
  assert(!handle.valid());
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);
  assert(handle.actual_backing == HostBufferBacking::kAnonymous);
  assert(handle.actual_alignment == GetPageSize());
  std::printf("    PASS\n");
}

bool ThpEnabledForProcess() {
#if defined(__linux__) && defined(PR_GET_THP_DISABLE)
  // A launcher can disable THP for its children even when sysfs says madvise.
  if (prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) == 1) return false;
#endif
  std::ifstream enabled("/sys/kernel/mm/transparent_hugepage/enabled");
  std::string mode;
  return enabled.is_open() && std::getline(enabled, mode) &&
         mode.find("[never]") == std::string::npos;
}

// A THP request either takes the THP path (2 MiB-aligned, 2 MiB-rounded) and
// reports 2 MiB exactly when every PMD is huge, or, with THP unavailable,
// takes the plain path.  Returns whether the buffer is fully THP-backed.
bool CheckThpHandle(const HostBufferHandle& handle, size_t bytes) {
  assert(handle.valid());
  assert(handle.requested_size == bytes);
  assert(handle.actual_backing == HostBufferBacking::kAnonymous);
  if (!ThpEnabledForProcess()) {
    assert(handle.mapped_size == AlignUp(bytes, GetPageSize()));
    assert(handle.actual_alignment == GetPageSize());
    return false;
  }
  assert(handle.mapped_size == AlignUp(bytes, kHugepage2Mb));
  assert(reinterpret_cast<uintptr_t>(handle.ptr) % kHugepage2Mb == 0);
  const auto backed = HostMemAllocator::HugeBackedBytes(handle.ptr, handle.mapped_size);
  const bool full = backed.has_value() && *backed >= handle.mapped_size;
  assert(handle.actual_alignment == (full ? kHugepage2Mb : GetPageSize()));
  return full;
}

void TestAnonymousThpWhenEnabled() {
  std::printf("  AnonymousThpWhenEnabled...\n");
  setenv("UMBP_HOST_USE_THP", "1", 1);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymous;

  // Not a hugepage multiple: the mapping still rounds to whole 2 MiB pages.
  constexpr size_t bytes = (64ULL << 20) + 12345;
  auto handle = allocator.Alloc(bytes, opts);
  const bool full = CheckThpHandle(handle, bytes);
  if (full) {
    // PAGEMAP_SCAN returns whole base pages, even for a one-byte query.
    const auto* base = static_cast<const char*>(handle.ptr);
    const size_t page = GetPageSize();
    assert(HostMemAllocator::HugeBackedBytes(base, 1) == 1);
    assert(HostMemAllocator::HugeBackedBytes(base, page + 1) == page + 1);
    assert(HostMemAllocator::HugeBackedBytes(base + page - 1, 2) == 2);
    assert(HostMemAllocator::HugeBackedBytes(base + handle.mapped_size - 1, 1) == 1);
  }
  TouchRange(handle);
  allocator.Free(handle);
  assert(!handle.valid());

  // A lazy buffer (e.g. the per-Get re-cache copy) stays on base pages.
  opts.prefault = false;
  constexpr size_t lazy_bytes = 4 * kHugepage2Mb + 12345;
  auto lazy = allocator.Alloc(lazy_bytes, opts);
  assert(lazy.valid());
  assert(lazy.mapped_size == AlignUp(lazy_bytes, GetPageSize()));
  assert(lazy.actual_alignment == GetPageSize());
  TouchRange(lazy);
  allocator.Free(lazy);
  opts.prefault = true;

  // Accepted spellings match GetEnvBool: case-insensitive, whitespace-trimmed.
  setenv("UMBP_HOST_USE_THP", " True ", 1);
  auto spelled = allocator.Alloc(bytes, opts);
  CheckThpHandle(spelled, bytes);
  allocator.Free(spelled);

  for (const char* off : {"0", "off", "garbage"}) {
    setenv("UMBP_HOST_USE_THP", off, 1);
    auto plain = allocator.Alloc(bytes, opts);
    assert(plain.valid());
    assert(plain.actual_alignment == GetPageSize());
    assert(plain.mapped_size == AlignUp(bytes, GetPageSize()));
    allocator.Free(plain);
  }
  unsetenv("UMBP_HOST_USE_THP");
  auto plain = allocator.Alloc(bytes, opts);
  assert(plain.valid());
  assert(plain.actual_alignment == GetPageSize());
  assert(plain.mapped_size == AlignUp(bytes, GetPageSize()));
  allocator.Free(plain);
  std::printf("    PASS (%s)\n", full ? "fully THP-backed" : "base-page alignment reported");
}

void TestThpSplitIsDetected() {
  std::printf("  ThpSplitIsDetected...\n");
  setenv("UMBP_HOST_USE_THP", "1", 1);
  HostMemAllocator allocator;
  constexpr size_t bytes = 8 * kHugepage2Mb;
  auto handle = allocator.Alloc(bytes, HostBufferOptions{});
  unsetenv("UMBP_HOST_USE_THP");
  if (!CheckThpHandle(handle, bytes)) {
    allocator.Free(handle);
    std::printf("    SKIPPED (buffer not fully THP-backed on this host)\n");
    return;
  }
  // Changing the protection of one base page splits the PMD around it:
  // that 2 MiB is now 4 KiB-mapped, and coverage must drop by exactly it.
  auto* split = static_cast<char*>(handle.ptr) + 3 * kHugepage2Mb + GetPageSize();
  assert(mprotect(split, GetPageSize(), PROT_READ) == 0);
  const auto backed = HostMemAllocator::HugeBackedBytes(handle.ptr, handle.mapped_size);
  assert(backed.has_value());
  assert(*backed == handle.mapped_size - kHugepage2Mb);
  // The split hugepage alone has no hugepage coverage (both measurements).
  const auto split_backed = HostMemAllocator::HugeBackedBytes(
      static_cast<char*>(handle.ptr) + 3 * kHugepage2Mb, kHugepage2Mb);
  assert(split_backed.has_value() && *split_backed == 0);
  allocator.Free(handle);
  std::printf("    PASS\n");
}

void TestConcurrentThpAllocsReportConsistently() {
  std::printf("  ConcurrentThpAllocsReportConsistently...\n");
  setenv("UMBP_HOST_USE_THP", "1", 1);
  // Unbound buffers prefaulted side by side used to merge into one VMA, so
  // per-VMA smaps coverage of one counted the other's hugepages.
  constexpr int kThreads = 4;
  constexpr size_t bytes = 32 * kHugepage2Mb;
  HostMemAllocator allocator;
  std::vector<HostBufferHandle> handles(kThreads);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i] {
      HostBufferOptions opts;
      opts.prefault_threads = 2;
      handles[i] = allocator.Alloc(bytes, opts);
    });
  }
  for (auto& t : threads) t.join();
  unsetenv("UMBP_HOST_USE_THP");
  int full = 0;
  for (auto& handle : handles) {
    full += CheckThpHandle(handle, bytes) ? 1 : 0;
    allocator.Free(handle);
  }
  std::printf("    PASS (%d/%d fully THP-backed)\n", full, kThreads);
}

void TestThpDisabledUsesBasePages() {
  std::printf("  ThpDisabledUsesBasePages...\n");
#if defined(__linux__) && defined(PR_SET_THP_DISABLE)
  // With THP off for the process, madvise(MADV_HUGEPAGE) would still succeed
  // yet never yield a hugepage: skip the 2 MiB over-map and use the plain path.
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    if (prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0) _exit(77);
    setenv("UMBP_HOST_USE_THP", "1", 1);
    HostMemAllocator allocator;
    constexpr size_t bytes = 8 * kHugepage2Mb + 12345;
    auto handle = allocator.Alloc(bytes, HostBufferOptions{});
    // Exercise the same assertions as a test launched with THP disabled.
    assert(!ThpEnabledForProcess());
    assert(!CheckThpHandle(handle, bytes));
    TouchRange(handle);
    allocator.Free(handle);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status));
  if (WEXITSTATUS(status) == 77) {
    std::printf("    SKIPPED (PR_SET_THP_DISABLE unavailable)\n");
    return;
  }
  assert(WEXITSTATUS(status) == 0);
  std::printf("    PASS\n");
#else
  std::printf("    SKIPPED (no PR_SET_THP_DISABLE)\n");
#endif
}

std::string SmapsVma(uintptr_t begin, uintptr_t end, size_t anon_huge_kb, size_t shared_hugetlb_kb,
                     size_t private_hugetlb_kb) {
  char header[128];
  std::snprintf(header, sizeof(header), "%lx-%lx rw-p 00000000 00:00 0 [anon:umbp_thp_0]\n",
                static_cast<unsigned long>(begin), static_cast<unsigned long>(end));
  std::ostringstream vma;
  vma << header << "Size:           " << (end - begin) / 1024 << " kB\n"
      << "Rss:            " << (end - begin) / 1024 << " kB\n"
      << "AnonHugePages:  " << anon_huge_kb << " kB\n"
      << "Shared_Hugetlb: " << shared_hugetlb_kb << " kB\n"
      << "Private_Hugetlb: " << private_hugetlb_kb << " kB\n"
      << "VmFlags: rd wr mr mw me ac hg\n";
  return vma.str();
}

void TestSmapsHugeBytesIsALowerBound() {
  std::printf("  SmapsHugeBytesIsALowerBound...\n");
  using mori::umbp::detail::SmapsHugeBytes;
  constexpr uintptr_t kBase = 0x7f0000000000ULL;
  constexpr size_t kMiB = 1ULL << 20;
  constexpr size_t kKiBPerMiB = 1024;
  auto scan = [](const std::string& text, uintptr_t begin, uintptr_t end) {
    std::istringstream in(text);
    const auto bytes = SmapsHugeBytes(in, begin, end);
    assert(bytes.has_value());
    return *bytes;
  };

  // Exactly the buffer's VMA.
  const std::string exact = SmapsVma(kBase, kBase + 32 * kMiB, 30 * kKiBPerMiB, 0, 0);
  assert(scan(exact, kBase, kBase + 32 * kMiB) == 30 * kMiB);

  // Merged with a 32 MiB neighbour: 40 MiB huge in a 64 MiB VMA proves only
  // 40 - 32 = 8 MiB of it lies in the buffer.
  const std::string merged = SmapsVma(kBase, kBase + 64 * kMiB, 40 * kKiBPerMiB, 0, 0);
  assert(scan(merged, kBase, kBase + 32 * kMiB) == 8 * kMiB);
  assert(scan(merged, kBase + 32 * kMiB, kBase + 64 * kMiB) == 8 * kMiB);
  // A neighbour huge enough to cover itself proves nothing about the buffer.
  const std::string mostly = SmapsVma(kBase, kBase + 64 * kMiB, 32 * kKiBPerMiB, 0, 0);
  assert(scan(mostly, kBase, kBase + 32 * kMiB) == 0);
  // A fully huge merged VMA fully covers the buffer.
  const std::string all = SmapsVma(kBase, kBase + 64 * kMiB, 64 * kKiBPerMiB, 0, 0);
  assert(scan(all, kBase, kBase + 32 * kMiB) == 32 * kMiB);
  assert(scan(all, kBase + 1, kBase + 4098) == 4097);

  // A buffer spanning two VMAs (e.g. split by mprotect), plus VMAs before
  // and after it that must not count.
  const std::string spanning =
      SmapsVma(kBase - 4 * kMiB, kBase, 4 * kKiBPerMiB, 0, 0) +
      SmapsVma(kBase, kBase + 16 * kMiB, 16 * kKiBPerMiB, 0, 0) +
      SmapsVma(kBase + 16 * kMiB, kBase + 32 * kMiB, 14 * kKiBPerMiB, 0, 0) +
      SmapsVma(kBase + 32 * kMiB, kBase + 64 * kMiB, 32 * kKiBPerMiB, 0, 0);
  assert(scan(spanning, kBase, kBase + 32 * kMiB) == 30 * kMiB);

  // hugetlb mappings report under the Hugetlb fields, not AnonHugePages.
  const std::string hugetlb =
      SmapsVma(kBase, kBase + 32 * kMiB, 0, 8 * kKiBPerMiB, 24 * kKiBPerMiB);
  assert(scan(hugetlb, kBase, kBase + 32 * kMiB) == 32 * kMiB);

  // No VMA overlaps the range.
  assert(scan(exact, kBase + 64 * kMiB, kBase + 96 * kMiB) == 0);
  assert(scan("", kBase, kBase + 32 * kMiB) == 0);
  std::printf("    PASS\n");
}

void TestAnonymousHugetlbWhenAvailable() {
  std::printf("  AnonymousHugetlbWhenAvailable...\n");
  if (!CanAttemptHugepageAlloc(kHugepage2Mb, kHugepage2Mb)) {
    std::printf("    SKIPPED (no free 2 MiB hugepages)\n");
    return;
  }

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousHugetlb;
  opts.hugepage_size = kHugepage2Mb;
  auto handle = allocator.Alloc(kHugepage2Mb, opts);
  if (!handle.valid() || handle.actual_backing != HostBufferBacking::kAnonymousHugetlb) {
    std::printf("    SKIPPED (hugetlb request fell back on this host)\n");
    return;
  }

  assert(handle.actual_alignment == kHugepage2Mb);
  assert(handle.mapped_size == kHugepage2Mb);
  assert(reinterpret_cast<uintptr_t>(handle.ptr) % handle.actual_alignment == 0);
  TouchRange(handle);
  allocator.Free(handle);
  assert(!handle.valid());
  std::printf("    PASS\n");
}

void TestHugetlbFallsBackToAnonymous() {
  std::printf("  HugetlbFallsBackToAnonymous...\n");
  if (CanAttemptHugepageAlloc(kHugepage2Mb, kHugepage2Mb)) {
    std::printf("    SKIPPED (host has free 2 MiB hugepages)\n");
    return;
  }

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousHugetlb;
  opts.hugepage_size = kHugepage2Mb;
  auto handle = allocator.Alloc(64 * 1024, opts);
  assert(handle.valid());
  assert(handle.actual_backing == HostBufferBacking::kAnonymous);
  assert(handle.actual_alignment == GetPageSize());
  TouchRange(handle);
  allocator.Free(handle);
  std::printf("    PASS\n");
}

#ifdef __linux__
int CountOnlineNumaNodes() {
  DIR* dir = opendir("/sys/devices/system/node");
  if (!dir) return 0;

  int count = 0;
  while (dirent* entry = readdir(dir)) {
    if (std::strncmp(entry->d_name, "node", 4) != 0) continue;
    bool all_digits = true;
    for (const char* p = entry->d_name + 4; *p != '\0'; ++p) {
      if (*p < '0' || *p > '9') {
        all_digits = false;
        break;
      }
    }
    if (all_digits) ++count;
  }
  closedir(dir);
  return count;
}

std::optional<std::vector<int>> QueryNodesForPages(const std::vector<void*>& pages) {
#if defined(__NR_move_pages)
  std::vector<int> status(pages.size(), -1);
  const long rc = syscall(__NR_move_pages, 0, pages.size(), const_cast<void**>(pages.data()),
                          nullptr, status.data(), 0);
  if (rc != 0) return std::nullopt;
  return status;
#else
  (void)pages;
  return std::nullopt;
#endif
}
#else
int CountOnlineNumaNodes() { return 0; }

std::optional<std::vector<int>> QueryNodesForPages(const std::vector<void*>& pages) {
  (void)pages;
  return std::nullopt;
}
#endif

void TestNumaBindingActuallyBinds() {
  std::printf("  NumaBindingActuallyBinds...\n");
  if (CountOnlineNumaNodes() <= 1) {
    std::printf("    SKIPPED (single-node or NUMA sysfs unavailable)\n");
    return;
  }

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymous;
  opts.numa_node = 0;
  opts.prefault = true;
  auto handle = allocator.Alloc(GetPageSize() * 4, opts);
  assert(handle.valid());

  std::vector<void*> pages;
  for (size_t offset = 0; offset < handle.mapped_size; offset += GetPageSize()) {
    pages.push_back(static_cast<char*>(handle.ptr) + offset);
  }

  const auto nodes = QueryNodesForPages(pages);
  if (!nodes.has_value()) {
    allocator.Free(handle);
    std::printf("    SKIPPED (move_pages query unavailable on this host)\n");
    return;
  }

  for (int node : *nodes) {
    if (node < 0) {
      allocator.Free(handle);
      std::printf("    SKIPPED (move_pages returned per-page error)\n");
      return;
    }
    assert(node == 0);
  }

  allocator.Free(handle);
  std::printf("    PASS\n");
}

// Nodes on which this process may run (a container cpuset can exclude some).
int CountNodesWithAllowedCpus() {
#ifdef __linux__
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 0;
  int count = 0;
  for (int node = 0; node < 256; ++node) {
    std::ifstream input("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string token;
    bool usable = false;
    while (input && std::getline(input, token, ',') && !usable) {
      std::istringstream part(token);
      int first = -1, last = -1;
      char dash = 0;
      if (!(part >> first)) continue;
      last = first;
      if (part >> dash) part >> last;
      for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu)
        usable |= CPU_ISSET(cpu, &allowed);
    }
    count += usable;
  }
  return count;
#else
  return 0;
#endif
}

double NodeMemFreeGiB(int node) {
  std::ifstream input("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
  std::string line;
  while (std::getline(input, line)) {
    const auto at = line.find("MemFree:");
    if (at != std::string::npos) return std::stod(line.substr(at + 8)) / (1024.0 * 1024.0);
  }
  return 0;
}

// Worker i of a spread prefault runs on node i % N, so on a two-node host the
// four 80 MiB chunks of this mapping alternate between the nodes.  First
// touch falls back to the other node when the local one is near its watermark
// (zone_reclaim_mode=0), so a host full of page cache cannot judge placement.
void TestSpreadPrefaultSplitsUnboundPagesEvenly() {
  std::printf("  SpreadPrefaultSplitsUnboundPagesEvenly...\n");
  if (CountNodesWithAllowedCpus() != 2) {
    std::printf("    SKIPPED (needs exactly two NUMA nodes this process may run on)\n");
    return;
  }
  if (NodeMemFreeGiB(0) < 32 || NodeMemFreeGiB(1) < 32) {
    std::printf("    SKIPPED (a node has under 32 GiB free; first touch would spill)\n");
    return;
  }
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.prefault = true;
  // An odd budget: alternating five workers would put three chunks on one node.
  opts.prefault_threads = 5;
  opts.spread_prefault_across_nodes = true;
  constexpr size_t kBytes = 320ULL << 20;
  constexpr size_t kSamples = 256;
  auto handle = allocator.Alloc(kBytes, opts);
  assert(handle.valid());
  std::vector<void*> probes;
  for (size_t i = 0; i < kSamples; ++i) {
    probes.push_back(static_cast<char*>(handle.ptr) + kBytes / kSamples * i);
  }
  const auto nodes = QueryNodesForPages(probes);
  allocator.Free(handle);
  if (!nodes.has_value() ||
      std::any_of(nodes->begin(), nodes->end(), [](int n) { return n < 0; })) {
    std::printf("    SKIPPED (move_pages query unavailable on this host)\n");
    return;
  }
  const auto on_first = std::count(nodes->begin(), nodes->end(), (*nodes)[0]);
  assert(on_first >= 120 && on_first <= 136);
  std::printf("    PASS (%td/%zu samples on node %d)\n", on_first, kSamples, (*nodes)[0]);
}

void TestNullHandleAfterAllocFailure() {
  std::printf("  NullHandleAfterAllocFailure...\n");
  HostMemAllocator allocator;
  HostBufferOptions opts;
  auto handle = allocator.Alloc(std::numeric_limits<size_t>::max(), opts);
  assert(!handle.valid());
  assert(handle.ptr == nullptr);
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);
  allocator.Free(handle);
  assert(!handle.valid());
  std::printf("    PASS\n");
}

void TestMappedSizeRoundsUp() {
  std::printf("  MappedSizeRoundsUp...\n");
  if (!CanAttemptHugepageAlloc(kHugepage2Mb * 2, kHugepage2Mb)) {
    std::printf("    SKIPPED (no free 2 MiB hugepages)\n");
    return;
  }

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousHugetlb;
  opts.hugepage_size = kHugepage2Mb;
  auto handle = allocator.Alloc(kHugepage2Mb + 1, opts);
  if (!handle.valid() || handle.actual_backing != HostBufferBacking::kAnonymousHugetlb) {
    std::printf("    SKIPPED (hugetlb request fell back on this host)\n");
    return;
  }

  assert(handle.requested_size == kHugepage2Mb + 1);
  assert(handle.mapped_size == kHugepage2Mb * 2);
  allocator.Free(handle);
  std::printf("    PASS\n");
}

void TestDoubleFreeIsSafe() {
  std::printf("  DoubleFreeIsSafe...\n");
  HostMemAllocator allocator;
  auto handle = allocator.Alloc(4096, HostBufferOptions{});
  assert(handle.valid());

  allocator.Free(handle);
  assert(!handle.valid());
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);

  allocator.Free(handle);
  assert(!handle.valid());
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);
  std::printf("    PASS\n");
}

// Pins the contract that Free invalidates the handle even when the
// underlying munmap fails — without this guarantee, a follow-up Free could
// munmap an address the kernel has since reused for a later mmap().  We
// induce munmap failure by corrupting `mapped_size` to 0 (man munmap:
// length==0 → EINVAL).  This intentionally leaks the original 4 KiB
// mapping; the OS reclaims it at process exit.
void TestFreeInvalidatesEvenOnMunmapFailure() {
  std::printf("  FreeInvalidatesEvenOnMunmapFailure...\n");
  HostMemAllocator allocator;
  auto handle = allocator.Alloc(4096, HostBufferOptions{});
  assert(handle.valid());

  handle.mapped_size = 0;  // munmap(ptr, 0) → EINVAL
  allocator.Free(handle);

  assert(!handle.valid());
  assert(handle.ptr == nullptr);
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);

  allocator.Free(handle);
  assert(!handle.valid());
  std::printf("    PASS\n");
}

void TestFreeInvalidatesHandle() {
  std::printf("  FreeInvalidatesHandle...\n");
  if (!CanAttemptHugepageAlloc(kHugepage2Mb, kHugepage2Mb)) {
    std::printf("    SKIPPED (no free 2 MiB hugepages)\n");
    return;
  }

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousHugetlb;
  opts.hugepage_size = kHugepage2Mb;
  auto handle = allocator.Alloc(kHugepage2Mb, opts);
  if (!handle.valid() || handle.actual_backing != HostBufferBacking::kAnonymousHugetlb) {
    std::printf("    SKIPPED (hugetlb request fell back on this host)\n");
    return;
  }

  const auto original_backing = handle.actual_backing;
  const auto original_alignment = handle.actual_alignment;
  allocator.Free(handle);
  assert(!handle.valid());
  assert(handle.requested_size == 0);
  assert(handle.mapped_size == 0);
  assert(handle.actual_backing == original_backing);
  assert(handle.actual_alignment == original_alignment);
  std::printf("    PASS\n");
}

}  // namespace

void TestNumaFailureAndParallelPrefault() {
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.numa_node = 9999;
  opts.require_numa_binding = true;
  auto bad = allocator.Alloc(4096, opts);
  assert(!bad.valid());
  opts.require_numa_binding = false;
  opts.numa_bind_mode = NumaBindMode::kPreferred;
  auto fallback = allocator.Alloc(4096, opts);
  assert(fallback.valid());
  allocator.Free(fallback);

  opts.numa_node = -1;
  opts.prefault_threads = 4;
  constexpr size_t bytes = 256ULL << 20;
  auto parallel = allocator.Alloc(bytes, opts);
  assert(parallel.valid());
  auto* data = static_cast<unsigned char*>(parallel.ptr);
  for (size_t offset = 0; offset < bytes; offset += GetPageSize()) {
    assert(data[offset] == 0);
    data[offset] = 0xa5;
  }
  assert(data[bytes - 1] == 0);
  allocator.Free(parallel);
  std::printf("    NUMA failure policy / parallel prefault PASS\n");
}

// A pool in the core of a process that crashed keeps the process for minutes.
void TestBuffersStayOutOfCoreDumps() {
  for (const auto backing : {HostBufferBacking::kAnonymous, HostBufferBacking::kAnonymousShm}) {
    HostMemAllocator allocator;
    HostBufferOptions opts;
    opts.backing = backing;
    auto buffer = allocator.Alloc(1 << 20, opts);
    assert(buffer.valid());
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    std::string flags;
    for (bool inside = false; std::getline(smaps, line) && flags.empty();) {
      unsigned long long begin = 0, end = 0;
      if (std::sscanf(line.c_str(), "%llx-%llx ", &begin, &end) == 2) {
        const auto address = reinterpret_cast<uintptr_t>(buffer.ptr);
        inside = begin <= address && address < end;
      } else if (inside && line.rfind("VmFlags:", 0) == 0) {
        flags = line + " ";
      }
    }
    assert(flags.find(" dd ") != std::string::npos);
    allocator.Free(buffer);
  }
  std::printf("    core dumps PASS\n");
}

int main() {
  std::printf("=== test_host_mem_allocator ===\n");
  TestAnonymousAllocFreeRoundTrip();
  TestAnonymousThpWhenEnabled();
  TestThpSplitIsDetected();
  TestConcurrentThpAllocsReportConsistently();
  TestThpDisabledUsesBasePages();
  TestSmapsHugeBytesIsALowerBound();
  TestAnonymousHugetlbWhenAvailable();
  TestHugetlbFallsBackToAnonymous();
  TestNumaBindingActuallyBinds();
  TestSpreadPrefaultSplitsUnboundPagesEvenly();
  TestNumaFailureAndParallelPrefault();
  TestNullHandleAfterAllocFailure();
  TestMappedSizeRoundsUp();
  TestDoubleFreeIsSafe();
  TestFreeInvalidatesEvenOnMunmapFailure();
  TestFreeInvalidatesHandle();
  TestBuffersStayOutOfCoreDumps();
  std::printf("=== ALL PASSED ===\n");
  return 0;
}
