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
#include "umbp/distributed/peer/backend/page_backend.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <msgpack.hpp>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "mori/utils/mori_log.hpp"
#include "umbp/common/checksum.h"
#include "umbp/common/nic_limits.h"
#include "umbp/common/numa_config.h"
#include "umbp/common/parallel_for.h"
#include "umbp/distributed/range_map.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// ---------------------------------------------------------------------------
//  File-local helpers
// ---------------------------------------------------------------------------

namespace {

// Round size up to whole pages of `page_size`.  Returns 0 only when
// size == 0; the allocator treats num_pages == 0 as ENOSPC anyway.
uint32_t SizeToPages(uint64_t size, uint64_t page_size) {
  if (page_size == 0 || size == 0) return 0;
  uint64_t pages = (size + page_size - 1) / page_size;
  // Cap at uint32_t — PageBitmapAllocator uses uint32_t for page counts.
  if (pages > std::numeric_limits<uint32_t>::max()) {
    return 0;
  }
  return static_cast<uint32_t>(pages);
}

// Unbound buffers log under a different prefix: launch scripts identify a NUMA
// tier by the "tier layout" lines.
void LogNumaPlacement(size_t index, const HostBufferHandle& handle, bool bound) {
  const char* what = bound ? "tier layout (actual sampled)" : "tier placement (unbound, sampled)";
#if defined(__linux__) && defined(__NR_move_pages)
  const size_t stride = std::max<size_t>(handle.actual_alignment, sysconf(_SC_PAGESIZE));
  const size_t pages = handle.mapped_size / stride;
  const size_t samples = std::min<size_t>(256, pages);
  if (samples == 0) return;
  std::vector<void*> addresses(samples);
  std::vector<int> status(samples);
  for (size_t i = 0; i < samples; ++i) {
    addresses[i] = static_cast<char*>(handle.ptr) + (pages / samples * i) * stride;
  }
  if (syscall(__NR_move_pages, 0, samples, addresses.data(), nullptr, status.data(), 0) < 0) {
    if (bound) {
      MORI_UMBP_WARN("[HostPageMemorySource] tier layout (actual): buffer={} query unavailable: {}",
                     index, std::strerror(errno));
    }
    return;
  }
  std::map<int, size_t> counts;
  for (int node : status) ++counts[node];
  for (const auto& [node, count] : counts) {
    MORI_UMBP_INFO("[HostPageMemorySource] {}: buffer={} node={} pages={}/{}", what, index, node,
                   count, samples);
  }
#else
  (void)index;
  (void)handle;
  (void)what;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
//  Construction
// ---------------------------------------------------------------------------

PageBackend::PageBackend(TierType tier, uint64_t page_size, TierConfig cfg,
                         std::chrono::milliseconds pending_ttl,
                         std::chrono::milliseconds read_lease_ttl,
                         std::chrono::milliseconds reaper_interval)
    : tier_(tier),
      page_size_(page_size),
      pending_ttl_(pending_ttl),
      read_lease_ttl_(read_lease_ttl),
      reaper_interval_(reaper_interval) {
  if (page_size == 0) {
    throw std::invalid_argument("PageBackend: page_size must be > 0");
  }
  InstallTierConfig(std::move(cfg));
}

// Sugar: build the host source these knobs describe and delegate, so there is
// one self-allocating constructor body and one Init path.
PageBackend::PageBackend(TierType tier, uint64_t page_size, OwnershipConfig ownership,
                         std::chrono::milliseconds pending_ttl,
                         std::chrono::milliseconds read_lease_ttl,
                         std::chrono::milliseconds reaper_interval)
    : PageBackend(tier, page_size,
                  std::make_unique<HostPageMemorySource>(HostPageMemorySource::Options{
                      ownership.use_hugepages, ownership.hugepage_size, ownership.numa_nodes,
                      ownership.prefault, ownership.numa_strict, ownership.prefault_threads}),
                  ownership.buffer_sizes, pending_ttl, read_lease_ttl, reaper_interval,
                  ownership.max_mr_bytes, ownership.numa_nodes) {}

PageBackend::PageBackend(TierType tier, uint64_t page_size,
                         std::unique_ptr<PageMemorySource> source,
                         std::vector<uint64_t> buffer_sizes, std::chrono::milliseconds pending_ttl,
                         std::chrono::milliseconds read_lease_ttl,
                         std::chrono::milliseconds reaper_interval, uint64_t max_mr_bytes,
                         std::vector<int> numa_nodes)
    : tier_(tier),
      page_size_(page_size),
      pending_ttl_(pending_ttl),
      read_lease_ttl_(read_lease_ttl),
      reaper_interval_(reaper_interval),
      source_(std::move(source)),
      source_buffer_sizes_(std::move(buffer_sizes)),
      max_mr_bytes_(max_mr_bytes) {
  if (page_size == 0) {
    throw std::invalid_argument("PageBackend: page_size must be > 0");
  }
  if (source_ == nullptr) {
    throw std::invalid_argument("PageBackend: PageMemorySource must not be null");
  }
  // Captured now rather than read through source_ at BuildBufferRefs time: that
  // runs for the TierConfig constructor too, where there is no source.
  buffer_loc_ = source_->LocationType();
  buffer_device_ = source_->Device();
  host_readable_ = source_->HostReadable();
  buffer_numa_nodes_ = NormalizeNumaNodes(std::move(numa_nodes));
  // Not yet configured — allocator_ stays null until Init() self-allocates.
}

PageBackend::~PageBackend() {
  StopReaper();
  Shutdown();
  // Shutdown cannot release a pool with an unconfirmed owner-pull copy.
  // Keep its backing allocation alive until process exit in that case.
  if (owns_memory_) (void)source_.release();
}

void PageBackend::InstallTierConfig(TierConfig cfg) {
  if (cfg.buffer_sizes.empty() && cfg.buffer_descs.empty()) {
    allocator_ = std::make_unique<PageBitmapAllocator>(page_size_, std::vector<uint64_t>{});
    return;
  }
  if (cfg.buffer_sizes.size() != cfg.buffer_descs.size()) {
    throw std::invalid_argument("PageBackend: buffer_sizes / buffer_descs length mismatch");
  }
  // buffer_bases is optional (deployments / tests that never pin leave it
  // empty); when present it must line up with the buffers one-to-one.
  if (!cfg.buffer_bases.empty() && cfg.buffer_bases.size() != cfg.buffer_sizes.size()) {
    throw std::invalid_argument("PageBackend: buffer_bases / buffer_sizes length mismatch");
  }
  allocator_ = std::make_unique<PageBitmapAllocator>(page_size_, cfg.buffer_sizes);
  owned_.reserve(KeyIndexReserve(allocator_->TotalBytes(), page_size_));
  buffer_descs_ = std::move(cfg.buffer_descs);
  buffer_bases_ = std::move(cfg.buffer_bases);
  BuildBufferRefs();
}

// Materialize the per-buffer transfer endpoints once, so BufferRef() on the
// local hot path is an index rather than an msgpack unpack.  The published size
// is the ALLOCATABLE size (total_pages * page_size), not the mapped size: it is
// the bound a same-process copy is checked against, and it is the tighter of
// the two.
void PageBackend::BuildBufferRefs() {
  buffer_refs_.clear();
  if (!allocator_) return;
  const size_t buffer_count = allocator_->NumBuffers();
  buffer_refs_.resize(buffer_count);
  for (size_t i = 0; i < buffer_count; ++i) {
    TransferRef ref;
    ref.size = static_cast<uint64_t>(allocator_->BufferPageCount(i)) * page_size_;
    // From the source that allocated these bytes, not assumed.  This is what
    // makes a local transfer against this backend select the right engine:
    // HbmCopyEngine claims the pair on loc == GPU, LocalCopyEngine on both CPU.
    ref.loc = buffer_loc_;
    ref.device = buffer_device_;
    if (i < buffer_bases_.size()) ref.host_ptr = buffer_bases_[i];
    if (i < buffer_descs_.size() && !buffer_descs_[i].empty()) {
      try {
        auto handle = msgpack::unpack(reinterpret_cast<const char*>(buffer_descs_[i].data()),
                                      buffer_descs_[i].size());
        ref.mem = handle.get().as<mori::io::MemoryDesc>();
      } catch (const std::exception& e) {
        MORI_UMBP_ERROR("[PageBackend] BuildBufferRefs: bad desc for buffer {}: {}", i, e.what());
      }
    }
    buffer_refs_[i] = std::move(ref);
  }
}

// Whole backing pages, so every region starts on one and spans exactly
// size / backing_page_size NIC page entries; whole allocator pages, so no page
// straddles two registrations.  A limit below one such unit still gets one.
uint64_t PageBackend::RegionBytes(uint64_t backing_page_size) const {
  if (max_mr_bytes_ == 0 || backing_page_size == 0) return 0;
  const uint64_t unit = std::lcm(backing_page_size, page_size_);
  return std::max(unit, max_mr_bytes_ / unit * unit);
}

// ---------------------------------------------------------------------------
//  MediumBackend — identity + ownership
// ---------------------------------------------------------------------------

bool PageBackend::Init(MemoryRegistrar* registrar) {
  if (source_ == nullptr) {
    // Constructed with a pre-built TierConfig (test / legacy-direct path) —
    // already configured, nothing to do.
    return true;
  }
  if (owns_memory_) return true;  // idempotent

  registrar_ = registrar;

  // The medium-specific half: what kind of memory, and where.  Everything after
  // this call is identical for DRAM, HBM, or any future paged medium.
  std::vector<PageMemorySource::Buffer> buffers;
  if (!source_->Allocate(source_buffer_sizes_, &buffers)) {
    MORI_UMBP_ERROR("[PageBackend] Init: {} allocation failed for tier={}", source_->Name(),
                    static_cast<int>(tier_));
    registrar_ = nullptr;
    return false;
  }

  const mori::io::MemoryLocationType loc = source_->LocationType();
  const int device = source_->Device();

  TierConfig cfg;
  cfg.buffer_sizes.reserve(buffers.size());
  cfg.buffer_descs.reserve(buffers.size());
  cfg.buffer_bases.reserve(buffers.size());

  // A buffer above max_mr_bytes_ is registered as several regions, each its
  // own allocator buffer on the same NUMA node.
  std::vector<int> region_numa_nodes;
  for (size_t b = 0; b < buffers.size(); ++b) {
    const auto& buffer = buffers[b];
    const uint64_t region_size = RegionBytes(buffer.backing_page_size);
    const uint64_t step = region_size == 0 ? buffer.size : region_size;
    if (step < buffer.size) {
      MORI_UMBP_INFO(
          "[PageBackend] Init: buffer {} ({} bytes of {}-byte pages) registered as {} regions of "
          "at most {} bytes (UMBP_DRAM_MAX_MR_BYTES={})",
          b, buffer.size, buffer.backing_page_size, (buffer.size + step - 1) / step, step,
          max_mr_bytes_);
    }
    for (uint64_t offset = 0; offset < buffer.size; offset += step) {
      const uint64_t size = std::min(step, buffer.size - offset);
      if (offset > 0 && size < page_size_) break;  // slack no page can use
      void* base = static_cast<char*>(buffer.base) + offset;
      std::vector<uint8_t> desc_bytes;
      if (registrar != nullptr) {
        // The backend supplies the facts a descriptor cannot recover — location
        // type and device — because the backend is the allocator (design doc §6).
        // They come from the source, which is the thing that actually knows.
        TransferRef ref = registrar->RegisterMemory(base, size, loc, device);
        owned_refs_.push_back(ref);
        if (ref.HasMemoryDesc()) {
          WarnIfNicRegionExceedsAinicLimit(
              "DRAM buffer " + std::to_string(b) + " region at " + std::to_string(offset >> 20) +
                  " MiB",
              size, buffer.backing_page_size,
              "Use UMBP_DRAM_USE_HUGEPAGES, or a UMBP_DRAM_MAX_MR_BYTES of at most 2^18 pages "
              "(1 GiB of 4 KiB ones).");
          msgpack::sbuffer sbuf;
          msgpack::pack(sbuf, ref.mem);
          desc_bytes.assign(sbuf.data(), sbuf.data() + sbuf.size());
        }
      }

      cfg.buffer_sizes.push_back(size);
      cfg.buffer_descs.push_back(std::move(desc_bytes));
      cfg.buffer_bases.push_back(base);
      if (b < buffer_numa_nodes_.size()) region_numa_nodes.push_back(buffer_numa_nodes_[b]);
    }
  }
  if (!buffer_numa_nodes_.empty()) buffer_numa_nodes_ = std::move(region_numa_nodes);

  const size_t buffer_count = cfg.buffer_sizes.size();
  InstallTierConfig(std::move(cfg));
  owns_memory_ = true;
  StartReaper();
  MORI_UMBP_INFO("[PageBackend] Init tier={} source={} loc={} device={} buffers={} total_bytes={}",
                 static_cast<int>(tier_), source_->Name(), static_cast<int>(loc), device,
                 buffer_count, Capacity().total_bytes);
  return true;
}

void PageBackend::Shutdown() {
  if (!owns_memory_) return;
  std::unique_lock<std::shared_mutex> lock(mutex_);
  if (std::any_of(pending_.begin(), pending_.end(),
                  [](const auto& entry) { return entry.second.owner_pull; })) {
    MORI_UMBP_ERROR("[PageBackend] retaining pool: owner-pull completion is unconfirmed");
    return;
  }
  if (registrar_ != nullptr) {
    for (const auto& ref : owned_refs_) registrar_->Deregister(ref);
  }
  owned_refs_.clear();

  // Deregistration must precede release: the registrar may still hold an MR
  // over these pages, and freeing under it is what the ordering here prevents.
  if (source_ != nullptr) source_->Release();

  owns_memory_ = false;
  registrar_ = nullptr;
}

// ---------------------------------------------------------------------------
//  HostPageMemorySource — host DRAM, verbatim what Init() used to do inline
// ---------------------------------------------------------------------------

bool HostPageMemorySource::Allocate(const std::vector<uint64_t>& sizes, std::vector<Buffer>* out) {
  HostMemAllocator allocator;
  const auto nodes = NormalizeNumaNodes(opts_.numa_nodes);
  if ((!nodes.empty() && nodes.size() != sizes.size()) || opts_.prefault_threads < 0 ||
      opts_.prefault_threads > 16 ||
      (!nodes.empty() && std::find(sizes.begin(), sizes.end(), 0) != sizes.end())) {
    MORI_UMBP_ERROR(
        "[HostPageMemorySource] invalid NUMA buffer sizes/nodes or prefault thread count");
    return false;
  }
  const bool preferred = nodes.size() > 1 && !opts_.numa_strict;
  const int thread_budget =
      opts_.prefault_threads > 0
          ? opts_.prefault_threads
          : static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
  const bool parallel =
      opts_.prefault && std::any_of(sizes.begin(), sizes.end(),
                                    [](uint64_t bytes) { return bytes >= (64ULL << 20); });
  const int buffer_workers =
      parallel ? std::max<size_t>(1, std::min<size_t>(sizes.size(), thread_budget)) : 1;
  std::vector<HostBufferHandle> taken(sizes.size());
  ParallelFor(sizes.size(), buffer_workers, [&](size_t i) {
    if (sizes[i] == 0) return;
    HostBufferOptions opts;
    opts.backing =
        opts_.use_hugepages ? HostBufferBacking::kAnonymousHugetlb : HostBufferBacking::kAnonymous;
    opts.hugepage_size = opts_.hugepage_size;
    opts.numa_node = nodes.empty() ? -1 : nodes[i];
    opts.numa_bind_mode = preferred ? NumaBindMode::kPreferred : NumaBindMode::kBind;
    opts.require_numa_binding = !nodes.empty() && opts_.numa_strict;
    opts.prefault = opts_.prefault;
    opts.prefault_threads = std::max(1, thread_budget / buffer_workers);
    opts.spread_prefault_across_nodes = nodes.empty();
    if (!nodes.empty()) {
      MORI_UMBP_INFO(
          "[HostPageMemorySource] tier layout (target): buffer={} node={} bytes={} policy={} "
          "prefault_threads={}",
          i, opts.numa_node, sizes[i], preferred ? "preferred" : "bind", opts.prefault_threads);
    }
    taken[i] = allocator.Alloc(sizes[i], opts);
  });

  std::vector<Buffer> staged;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 0) continue;
    const auto& handle = taken[i];
    if (!handle.valid()) {
      MORI_UMBP_ERROR("[HostPageMemorySource] host allocation failed for size={}", sizes[i]);
      // All-or-nothing: unwind only what THIS call took, leaving any earlier
      // successful Allocate (and `out`) untouched.
      for (auto& h : taken) allocator.Free(h);
      return false;
    }
    // mapped_size, not the request: hugepage rounding makes the extra usable.
    staged.push_back(Buffer{handle.ptr, handle.mapped_size, handle.actual_alignment});
    if (!nodes.empty() || opts_.prefault) LogNumaPlacement(i, handle, !nodes.empty());
  }

  handles_.insert(handles_.end(), taken.begin(), taken.end());
  out->insert(out->end(), staged.begin(), staged.end());
  return true;
}

void HostPageMemorySource::Release() {
  HostMemAllocator allocator;
  for (auto& handle : handles_) allocator.Free(handle);
  handles_.clear();
}

// ---------------------------------------------------------------------------
//  Allocation (reserve pages into a pending slot)
// ---------------------------------------------------------------------------

AllocateResult PageBackend::Allocate(const std::string& key, uint64_t size) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return AllocateLocked(key, size);
}

AllocateResult PageBackend::AllocateLocked(const std::string& key, uint64_t size,
                                           int preferred_numa_node) {
  auto fail = [&](AllocateOutcome outcome, const char* reason) {
    // A full tier fails every put and promotion; log a sample, not each key,
    // since this runs under the exclusive lock.
    const uint64_t n = ++alloc_failures_;
    if (n <= 16 || n % 10000 == 0) {
      MORI_UMBP_WARN("[PageBackend] Allocate reason={} key='{}' size={} tier={} [{} failed so far]",
                     reason, key, size, static_cast<int>(tier_), n);
    }
    AllocateResult r;
    r.outcome = outcome;
    return r;
  };

  const uint32_t num_pages = SizeToPages(size, page_size_);
  if (num_pages == 0) return fail(AllocateOutcome::kFailed, "ZERO_SIZE");

  // Block new allocations between ClearLocal() and full-sync ack — any
  // owned key created here would miss the empty snapshot to master.
  if (clear_full_sync_pending_.load(std::memory_order_acquire)) {
    return fail(AllocateOutcome::kFailed, "CLEAR_PENDING");
  }

  // owned_ dedup (master-index-lag fallback).  pending_ deliberately
  // not checked — same-key pending race is absorbed by Commit().
  if (owned_.find(key) != owned_.end()) {
    AllocateResult out;
    out.outcome = AllocateOutcome::kSuccessAlreadyExists;
    return out;
  }

  if (!allocator_) return fail(AllocateOutcome::kFailed, "NOT_CONFIGURED");
  std::optional<size_t> preferred_buffer;
  int node = preferred_numa_node;
  if (node < 0) {
    // No hint (a CPU caller, or a remote writer that sent none): with buffers on
    // more than one node, start on the node with the most free pages, so the nodes
    // fill evenly and readers' NICs on every node share the traffic.
    std::map<int, uint64_t> free_on_node;
    for (size_t i = 0; i < buffer_numa_nodes_.size(); ++i) {
      if (buffer_numa_nodes_[i] >= 0) {
        free_on_node[buffer_numa_nodes_[i]] += allocator_->BufferFreePages(i);
      }
    }
    if (free_on_node.size() > 1) {
      node = std::max_element(free_on_node.begin(), free_on_node.end(),
                              [](const auto& a, const auto& b) { return a.second < b.second; })
                 ->first;
    }
  }
  if (node >= 0) {
    // A node's memory can span several buffers (one per NIC registration).
    // Prefer the first that holds the whole request, else the node's first.
    for (size_t i = 0; i < buffer_numa_nodes_.size(); ++i) {
      if (buffer_numa_nodes_[i] != node) continue;
      if (!preferred_buffer) preferred_buffer = i;
      if (allocator_->BufferFreePages(i) >= num_pages) {
        preferred_buffer = i;
        break;
      }
    }
  }
  auto pages = allocator_->Allocate(num_pages, preferred_buffer);
  if (!pages) return fail(AllocateOutcome::kFailedNoSpace, "NO_SPACE");

  PendingSlot slot;
  slot.slot_id = next_slot_id_.fetch_add(1, std::memory_order_relaxed);
  slot.pages = std::move(*pages);
  slot.size = size;
  slot.deadline = std::chrono::steady_clock::now() + pending_ttl_;
  slot.generation = allocator_generation_;
  const uint64_t slot_id = slot.slot_id;
  const auto slot_pages = slot.pages;
  pending_[slot_id] = std::move(slot);

  AllocateResult out;
  out.outcome = AllocateOutcome::kSuccessAllocated;
  out.slot_id = slot_id;
  out.pages = slot_pages;
  out.size = size;
  out.page_size = page_size_;
  out.pending_ttl_ms = PendingTtlMs();
  return out;
}

std::vector<AllocateResult> PageBackend::BatchAllocate(
    const std::vector<AllocateRequest>& entries) {
  std::vector<AllocateResult> out(entries.size());
  if (entries.empty()) return out;
  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (size_t i = 0; i < entries.size(); ++i) {
    out[i] = AllocateLocked(entries[i].key, entries[i].size, entries[i].preferred_numa_node);
    if (out[i].outcome == AllocateOutcome::kSuccessAllocated) {
      out[i].descs = BuildBufferDescsLocked(out[i].pages);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
//  Commit / abort (promote a pending slot to owned, or release it)
// ---------------------------------------------------------------------------

bool PageBackend::Commit(uint64_t slot_id, const std::string& key, uint64_t& bytes_committed) {
  const auto checksum = ChecksumPendingSlots({slot_id}, {key}).front();
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return CommitLocked(slot_id, key, bytes_committed, checksum);
}

bool PageBackend::CommitLocked(uint64_t slot_id, const std::string& key, uint64_t& bytes_committed,
                               std::optional<uint32_t> checksum, std::optional<uint32_t> expected) {
  bytes_committed = 0;
  auto it = pending_.find(slot_id);
  if (it == pending_.end()) {
    MORI_UMBP_WARN("[PageBackend] Commit reason=SLOT_GONE key='{}' slot_id={}", key, slot_id);
    return false;
  }
  if (it->second.owner_pull) return false;

  // Pre-clear pending slot: free pages, report Put failure, no ADD.
  if (it->second.generation != allocator_generation_) {
    MORI_UMBP_WARN("[PageBackend] Commit reason=PRE_CLEAR key='{}' slot_id={}", key, slot_id);
    if (allocator_) allocator_->Deallocate(it->second.pages);
    pending_.erase(it);
    return false;
  }

  // Race-window safety net: two writers passed Allocate() before either
  // committed.  Keep first, drop new pages, idempotent success.
  auto existing = owned_.find(key);
  if (existing != owned_.end()) {
    MORI_UMBP_WARN(
        "[PageBackend] duplicate Commit for key='{}' (existing size={}, new size={}) — keeping "
        "prior slot",
        key, existing->second.size, it->second.size);
    if (allocator_) allocator_->Deallocate(it->second.pages);
    bytes_committed = existing->second.size;
    pending_.erase(it);
    return true;
  }

  // The bytes that landed are not the bytes the writer sent: publish nothing.
  // The writer (a put, or a tier move) still holds its source and may retry.
  if (checksum && expected && *checksum != *expected) {
    checksum_commit_mismatch_.fetch_add(1, std::memory_order_relaxed);
    MORI_UMBP_ERROR(
        "[PageBackend] checksum mismatch at commit tier={} key='{}' size={} expected={:#010x} "
        "actual={:#010x}: nothing published",
        TierTypeName(tier_), key, it->second.size, *expected, *checksum);
    if (allocator_) allocator_->Deallocate(it->second.pages);
    pending_.erase(it);
    return false;
  }

  OwnedSlot owned;
  owned.pages = std::move(it->second.pages);
  owned.size = it->second.size;
  owned.hold = std::make_shared<char>();
  owned.generation = NextCopyGeneration();
  // The writer's, which the bytes were just checked against; bytes this host
  // cannot read keep it unchecked.
  owned.checksum = expected;
  if (expected) {
    checksum_put_.fetch_add(1, std::memory_order_relaxed);
    checksum_put_bytes_.fetch_add(owned.size, std::memory_order_relaxed);
  }
  QueueEventLocked(KvEvent{KvEvent::Kind::ADD, key, tier_, owned.size});
  owned_[key] = std::move(owned);
  TouchLru(key, owned_[key]);
  pending_.erase(it);
  bytes_committed = owned_[key].size;
  return true;
}

std::vector<CommitResult> PageBackend::BatchCommit(const std::vector<CommitRequest>& entries) {
  std::vector<CommitResult> out(entries.size());
  if (entries.empty()) return out;
  // Only a commit that names its checksum has anything to be checked against.
  std::vector<size_t> checked;
  std::vector<uint64_t> slot_ids;
  std::vector<std::string> keys;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (!entries[i].expected_checksum) continue;
    checked.push_back(i);
    slot_ids.push_back(entries[i].slot_id);
    keys.push_back(entries[i].key);
  }
  std::vector<std::optional<uint32_t>> checksums(entries.size());
  const auto sums = ChecksumPendingSlots(slot_ids, keys);
  for (size_t j = 0; j < checked.size() && j < sums.size(); ++j) checksums[checked[j]] = sums[j];
  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (size_t i = 0; i < entries.size(); ++i) {
    out[i].success = CommitLocked(entries[i].slot_id, entries[i].key, out[i].bytes_committed,
                                  checksums[i], entries[i].expected_checksum);
  }
  return out;
}

bool PageBackend::BeginOwnerPull(uint64_t slot_id) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto it = pending_.find(slot_id);
  if (it == pending_.end() || it->second.owner_pull ||
      it->second.generation != allocator_generation_ ||
      it->second.deadline <= std::chrono::steady_clock::now())
    return false;
  it->second.owner_pull = true;
  return true;
}

CommitResult PageBackend::FinishOwnerPull(uint64_t slot_id, const std::string& key, bool copied,
                                          std::optional<uint32_t> expected_checksum) {
  // The pull hold keeps the slot from the reaper, so its pages are still the
  // copy's when the lock is taken below.
  const auto checksum = copied && expected_checksum
                            ? ChecksumPendingSlots({slot_id}, {key}).front()
                            : std::optional<uint32_t>{};
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto it = pending_.find(slot_id);
  if (it == pending_.end() || !it->second.owner_pull) return {};
  it->second.owner_pull = false;
  CommitResult result;
  if (copied)
    result.success =
        CommitLocked(slot_id, key, result.bytes_committed, checksum, expected_checksum);
  else
    AbortLocked(slot_id);
  return result;
}

bool PageBackend::Abort(uint64_t slot_id) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return AbortLocked(slot_id);
}

bool PageBackend::AbortLocked(uint64_t slot_id) {
  auto it = pending_.find(slot_id);
  if (it == pending_.end()) return true;  // already reaped / aborted — idempotent
  if (it->second.owner_pull) return false;
  if (allocator_) allocator_->Deallocate(it->second.pages);
  pending_.erase(it);
  return true;
}

std::vector<bool> PageBackend::BatchAbort(const std::vector<uint64_t>& slot_ids) {
  std::vector<bool> out(slot_ids.size(), false);
  if (slot_ids.empty()) return out;
  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (size_t i = 0; i < slot_ids.size(); ++i) out[i] = AbortLocked(slot_ids[i]);
  return out;
}

// ---------------------------------------------------------------------------
//  Resolve (read path; grants a short read lease to fence eviction)
// ---------------------------------------------------------------------------

ResolvedEntry PageBackend::Resolve(const std::string& key) {
  // Shared: this reads owned_ only.  The lease is an atomic and the LRU has
  // its own lock, so neither needs exclusion here.
  std::shared_lock<std::shared_mutex> lock(mutex_);
  std::vector<ResolvedEntry> r(1);
  auto it = owned_.find(key);
  if (it == owned_.end()) return r.front();
  r[0].outcome = ResolveOutcome::kFound;
  r[0].found = true;
  r[0].pages = it->second.pages;
  r[0].size = it->second.size;
  r[0].page_size = page_size_;
  r[0].generation = it->second.generation;
  r[0].checksum = it->second.checksum;
  // Extend the read lease so concurrent Evict reports bytes_freed=0 for
  // this key.  CAS-max rather than a plain store: with a shared lock two
  // readers can renew the same key at once, and neither may shorten it.
  RenewLeaseAtomic(it->second, SteadyNs(std::chrono::steady_clock::now() + read_lease_ttl_));
  TouchLru(key, it->second);
  return r.front();
}

std::vector<ResolvedEntry> PageBackend::BatchResolve(const std::vector<std::string>& keys,
                                                     bool include_descs, bool allow_file_refs,
                                                     ResolveReader reader,
                                                     const std::vector<ObjectExtent>* extents) {
  (void)allow_file_refs;  // pages are this medium's storage; there is no file to name
  (void)extents;          // ...and they already hold the whole object
  std::vector<ResolvedEntry> out(keys.size());
  if (keys.empty()) return out;
  // Shared: the whole batch -- hash lookups, page-vector copies and descriptor
  // building -- is read-only against owned_.  This is the concurrency that the
  // gated exists sweep measures, so it must not serialize.
  std::shared_lock<std::shared_mutex> lock(mutex_);
  // One now() for the batch: it runs in well under a millisecond against a
  // TTL measured in seconds, so the last key loses nothing worth a syscall.
  const int64_t lease_deadline = SteadyNs(std::chrono::steady_clock::now() + read_lease_ttl_);
  // Collect the hits, then touch the LRU once for the whole batch instead of
  // taking lru_mutex_ per key.  Nothing here can invalidate the pointers: a
  // shared lock excludes every writer of owned_.
  std::vector<std::pair<const std::string*, OwnedSlot*>> touched;
  if (track_eviction_order_) touched.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto it = owned_.find(keys[i]);
    if (it == owned_.end()) continue;
    auto& entry = out[i];
    entry.outcome = ResolveOutcome::kFound;
    entry.found = true;
    entry.pages = it->second.pages;
    entry.size = it->second.size;
    entry.page_size = page_size_;
    entry.generation = it->second.generation;
    // Taken with the pages, so it is the checksum of exactly the copy handed out.
    entry.checksum = it->second.checksum;
    if (include_descs) entry.descs = BuildBufferDescsLocked(it->second.pages);
    if (reader == ResolveReader::kLocal) {
      entry.hold = it->second.hold;
    } else {
      RenewLeaseAtomic(it->second, lease_deadline);
    }
    if (track_eviction_order_) touched.emplace_back(&keys[i], &it->second);
  }
  if (!touched.empty()) {
    std::lock_guard<std::mutex> lru_lock(lru_mutex_);
    for (auto& [key, slot] : touched) TouchLruLocked(*key, *slot);
  }
  return out;
}

bool PageBackend::AcquireMigrationRead(const std::string& key, ResolvedEntry* resolved,
                                       bool /*allow_file_ref*/) {
  if (resolved == nullptr) return false;
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto owned = owned_.find(key);
  if (owned == owned_.end() || pins_.find(key) != pins_.end()) return false;
  resolved->outcome = ResolveOutcome::kFound;
  resolved->found = true;
  resolved->pages = owned->second.pages;
  resolved->size = owned->second.size;
  resolved->page_size = page_size_;
  resolved->generation = owned->second.generation;
  resolved->checksum = owned->second.checksum;
  pins_[key] = PinState{next_pin_token_++, std::chrono::steady_clock::now()};
  lock.unlock();

  // A move must not copy bad bytes into a new tier and present them as good.
  // Checked outside the lock; the pin just taken holds the pages.
  if (!resolved->checksum) return true;
  const std::optional<uint32_t> actual = ChecksumPages(key, resolved->pages, resolved->size);
  if (!actual || *actual == *resolved->checksum) return true;

  lock.lock();
  pins_.erase(key);
  if (QuarantineLocked(key, resolved->generation)) {
    checksum_move_source_mismatch_.fetch_add(1, std::memory_order_relaxed);
    MORI_UMBP_ERROR(
        "[PageBackend] checksum mismatch at move source tier={} key='{}' size={} generation={} "
        "expected={:#010x} actual={:#010x}: copy withdrawn, move abandoned",
        TierTypeName(tier_), key, resolved->size, resolved->generation, *resolved->checksum,
        *actual);
  }
  *resolved = ResolvedEntry{};
  return false;
}

void PageBackend::ReleaseMigrationRead(const std::string& key) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  pins_.erase(key);
}

bool PageBackend::Contains(const std::string& key) const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  return owned_.find(key) != owned_.end();
}

std::vector<bool> PageBackend::BatchContains(const std::vector<std::string>& keys) const {
  std::vector<bool> out(keys.size(), false);
  if (keys.empty()) return out;
  // One lock and one hash lookup per key, and nothing allocated per key: an
  // existence answer needs no page vector, no lease renewal and no LRU touch.
  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (size_t i = 0; i < keys.size(); ++i) out[i] = owned_.find(keys[i]) != owned_.end();
  return out;
}

std::vector<bool> PageBackend::BatchStillHolds(const std::vector<std::string>& keys,
                                               const std::vector<uint64_t>& generations) const {
  std::vector<bool> out(keys.size(), false);
  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (size_t i = 0; i < keys.size() && i < generations.size(); ++i) {
    if (generations[i] == 0) {
      out[i] = true;
      continue;
    }
    const auto it = owned_.find(keys[i]);
    out[i] = it != owned_.end() && it->second.generation == generations[i];
  }
  return out;
}

// ---------------------------------------------------------------------------
//  Eviction (skips leased / copy-pinned keys; emits REMOVE)
// ---------------------------------------------------------------------------

std::vector<EvictResult> PageBackend::Evict(const std::vector<std::string>& keys) {
  std::vector<EvictResult> out;
  out.reserve(keys.size());
  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (const auto& key : keys) {
    EvictResult r;
    r.key = key;
    auto it = owned_.find(key);
    if (it == owned_.end()) {
      out.push_back(std::move(r));
      continue;
    }
    if (HasActiveReadLeaseLocked(it->second, std::chrono::steady_clock::now())) {
      // Master will retry next round once the lease expires.  Emit no event.
      out.push_back(std::move(r));
      continue;
    }
    if (HasActivePinLocked(key)) {
      // A migration is reading these pages: keep them, emit no REMOVE, and
      // report bytes_freed=0 so the caller retries.
      out.push_back(std::move(r));
      continue;
    }
    if (allocator_) allocator_->Deallocate(it->second.pages);
    r.bytes_freed = it->second.size;
    QueueEventLocked(KvEvent{KvEvent::Kind::REMOVE, key, tier_, 0});
    RemoveFromLru(it->second);
    owned_.erase(it);
    out.push_back(std::move(r));
  }
  return out;
}

bool PageBackend::HasActivePinLocked(const std::string& key) const {
  return pins_.find(key) != pins_.end();
}

// ---------------------------------------------------------------------------
//  Integrity (the writer's checksum checked at commit; copies checked on request)
// ---------------------------------------------------------------------------

std::vector<std::optional<uint32_t>> PageBackend::ChecksumObjects(
    const std::vector<const std::string*>& keys,
    const std::vector<const std::vector<PageLocation>*>& pages,
    const std::vector<uint64_t>& sizes) const {
  std::vector<std::optional<uint32_t>> out(keys.size());
  const auto readable = [&](size_t i) {
    if (pages[i] == nullptr || !SizeMatchesAllocation(sizes[i], pages[i]->size(), page_size_)) {
      return false;
    }
    for (const PageLocation& page : *pages[i]) {
      if (page.buffer_index >= buffer_bases_.size() || buffer_bases_[page.buffer_index] == nullptr) {
        return false;
      }
    }
    return true;
  };
  const auto page_bytes = [&](size_t i, size_t j) {
    const auto* base = static_cast<const uint8_t*>(buffer_bases_[(*pages[i])[j].buffer_index]);
    return std::make_pair(
        base + PageOffset((*pages[i])[j], page_size_),
        LogicalPageBytes(j, pages[i]->size(), page_size_, static_cast<size_t>(sizes[i])));
  };

  if (host_readable_) {
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!readable(i)) continue;
      ObjectChecksumBuilder builder(*keys[i]);
      for (size_t j = 0; j < pages[i]->size(); ++j) {
        const auto [data, bytes] = page_bytes(i, j);
        builder.Update(data, bytes);
      }
      out[i] = builder.Finish();
    }
    return out;
  }

  // Bytes the host cannot read go to the medium, the whole batch at once (HBM
  // stages them through pinned host memory).  Pages that follow each other in
  // a buffer go as one piece.
  if (source_ == nullptr) return out;
  std::vector<size_t> index;
  std::vector<const std::string*> medium_keys;
  std::vector<std::vector<DeviceChecksumPiece>> values;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!readable(i)) continue;
    std::vector<DeviceChecksumPiece> pieces;
    for (size_t j = 0; j < pages[i]->size(); ++j) {
      const auto [data, bytes] = page_bytes(i, j);
      if (!pieces.empty() &&
          static_cast<const uint8_t*>(pieces.back().data) + pieces.back().bytes == data) {
        pieces.back().bytes += bytes;
      } else {
        pieces.push_back(DeviceChecksumPiece{data, bytes});
      }
    }
    index.push_back(i);
    medium_keys.push_back(keys[i]);
    values.push_back(std::move(pieces));
  }
  std::vector<uint32_t> sums;
  if (index.empty() || !source_->ObjectChecksums(medium_keys, values, &sums) ||
      sums.size() != index.size()) {
    return out;
  }
  for (size_t j = 0; j < index.size(); ++j) out[index[j]] = sums[j];
  return out;
}

std::optional<uint32_t> PageBackend::ChecksumPages(const std::string& key,
                                                   const std::vector<PageLocation>& pages,
                                                   uint64_t size) const {
  return ChecksumObjects({&key}, {&pages}, {size}).front();
}

bool PageBackend::CanChecksum() const { return host_readable_ || source_ != nullptr; }

std::vector<std::optional<uint32_t>> PageBackend::ChecksumPendingSlots(
    const std::vector<uint64_t>& slot_ids, const std::vector<std::string>& keys) const {
  std::vector<std::optional<uint32_t>> out(slot_ids.size());
  if (!CanChecksum() || slot_ids.empty()) return out;
  // Page lists copied under the lock, bytes read outside it.  A slot's pages
  // are its own for as long as it stays in pending_, and slot ids are never
  // reused, so a slot CommitLocked still finds is the one these bytes came from.
  // A slot that leaves meanwhile fails its commit, so its checksum is dropped.
  std::vector<std::vector<PageLocation>> pages(slot_ids.size());
  std::vector<uint64_t> sizes(slot_ids.size(), 0);
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      const auto it = pending_.find(slot_ids[i]);
      if (it == pending_.end()) continue;
      pages[i] = it->second.pages;
      sizes[i] = it->second.size;
    }
  }
  std::vector<size_t> index;
  std::vector<const std::string*> batch_keys;
  std::vector<const std::vector<PageLocation>*> batch_pages;
  std::vector<uint64_t> batch_sizes;
  for (size_t i = 0; i < slot_ids.size() && i < keys.size(); ++i) {
    if (pages[i].empty()) continue;
    index.push_back(i);
    batch_keys.push_back(&keys[i]);
    batch_pages.push_back(&pages[i]);
    batch_sizes.push_back(sizes[i]);
  }
  const auto sums = ChecksumObjects(batch_keys, batch_pages, batch_sizes);
  for (size_t j = 0; j < index.size(); ++j) out[index[j]] = sums[j];
  return out;
}

std::vector<CopyCheck> PageBackend::VerifyCopies(const std::vector<std::string>& keys,
                                                 const std::vector<uint64_t>& generations) {
  std::vector<CopyCheck> out(keys.size(), CopyCheck::kGone);
  if (keys.empty()) return out;
  // Each copy as it is held now, and a hold on it: a held copy is neither
  // evicted nor freed, so its bytes can be read without the lock.
  struct Copy {
    size_t index;
    std::vector<PageLocation> pages;
    uint64_t size;
    uint64_t generation;
    uint32_t expected;
    std::shared_ptr<const void> hold;
  };
  std::vector<Copy> copies;
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto it = owned_.find(keys[i]);
      const uint64_t generation = i < generations.size() ? generations[i] : 0;
      if (it == owned_.end() || (generation != 0 && it->second.generation != generation)) {
        continue;
      }
      if (!it->second.checksum) {
        out[i] = CopyCheck::kUnchecked;
        checksum_verify_unchecked_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      copies.push_back(Copy{i, it->second.pages, it->second.size, it->second.generation,
                            *it->second.checksum, it->second.hold});
    }
  }
  // One batch, so a medium that checksums elsewhere (HBM) does it in one go.
  std::vector<const std::string*> batch_keys;
  std::vector<const std::vector<PageLocation>*> batch_pages;
  std::vector<uint64_t> batch_sizes;
  for (const auto& copy : copies) {
    batch_keys.push_back(&keys[copy.index]);
    batch_pages.push_back(&copy.pages);
    batch_sizes.push_back(copy.size);
  }
  const auto actual = ChecksumObjects(batch_keys, batch_pages, batch_sizes);

  std::vector<size_t> bad;  // into copies
  for (size_t j = 0; j < copies.size(); ++j) {
    Copy& copy = copies[j];
    // Let go first, so a copy withdrawn below that nobody else reads is freed
    // at once rather than at the next reaper sweep.
    copy.hold.reset();
    if (!actual[j]) {
      out[copy.index] = CopyCheck::kUnchecked;
      checksum_verify_unchecked_.fetch_add(1, std::memory_order_relaxed);
    } else if (*actual[j] == copy.expected) {
      out[copy.index] = CopyCheck::kIntact;
      checksum_verify_ok_.fetch_add(1, std::memory_order_relaxed);
      checksum_verify_bytes_.fetch_add(copy.size, std::memory_order_relaxed);
    } else {
      bad.push_back(j);
    }
  }
  if (bad.empty()) return out;

  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (size_t j : bad) {
    const Copy& copy = copies[j];
    const std::string& key = keys[copy.index];
    // A copy already gone was freed while it was being read, so the mismatch
    // says nothing about its bytes and is not counted.
    if (!QuarantineLocked(key, copy.generation)) continue;
    out[copy.index] = CopyCheck::kWithdrawn;
    checksum_verify_mismatch_.fetch_add(1, std::memory_order_relaxed);
    MORI_UMBP_ERROR(
        "[PageBackend] checksum mismatch tier={} key='{}' size={} generation={} "
        "expected={:#010x} actual={:#010x}: copy withdrawn",
        TierTypeName(tier_), key, copy.size, copy.generation, copy.expected, *actual[j]);
  }
  return out;
}

bool PageBackend::QuarantineLocked(const std::string& key, uint64_t generation) {
  auto it = owned_.find(key);
  if (it == owned_.end() || it->second.generation != generation) return false;
  OwnedSlot& slot = it->second;
  const auto pin = pins_.find(key);
  FreeOrDeferLocked(key, std::move(slot.pages), slot.read_lease_ns.load(std::memory_order_relaxed),
                    std::move(slot.hold), pin == pins_.end() ? 0 : pin->second.token);
  QueueEventLocked(KvEvent{KvEvent::Kind::REMOVE, key, tier_, 0});
  RemoveFromLru(slot);
  owned_.erase(it);
  return true;
}

void PageBackend::FreeOrDeferLocked(const std::string& key, std::vector<PageLocation> pages,
                                    int64_t lease_ns, std::shared_ptr<const void> hold,
                                    uint64_t pin_token) {
  if (lease_ns <= SteadyNs(std::chrono::steady_clock::now()) && hold.use_count() <= 1 &&
      pin_token == 0) {
    if (allocator_) allocator_->Deallocate(pages);
    return;
  }
  DeferredFree df;
  df.key = key;
  df.pages = std::move(pages);
  df.release_at = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(lease_ns));
  df.hold = std::move(hold);
  df.pin_token = pin_token;
  deferred_frees_.push_back(std::move(df));
}

std::vector<MetricSample> PageBackend::SampleMetrics() const {
  // Only what the decorator cannot see from outside: whether a commit carried a
  // checksum and held to it, and what VerifyCopies found.  Generic names with
  // the specifics in event=, per the MediumBackend observability rule.
  std::vector<MetricSample> out;
  auto event = [&out](const char* name, const std::atomic<uint64_t>& v) {
    const uint64_t n = v.load(std::memory_order_relaxed);
    if (n == 0) return;
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL_HELP,
                               {{"event", name}},
                               n});
  };
  auto bytes = [&out](const char* name, const std::atomic<uint64_t>& v) {
    const uint64_t n = v.load(std::memory_order_relaxed);
    if (n == 0) return;
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL_HELP,
                               {{"event", name}},
                               n});
  };
  event("checksum_put", checksum_put_);
  bytes("checksum_put", checksum_put_bytes_);
  event("checksum_commit_mismatch", checksum_commit_mismatch_);
  event("checksum_verify_ok", checksum_verify_ok_);
  bytes("checksum_verify_ok", checksum_verify_bytes_);
  event("checksum_verify_mismatch", checksum_verify_mismatch_);
  event("checksum_verify_unchecked", checksum_verify_unchecked_);
  event("checksum_move_source_mismatch", checksum_move_source_mismatch_);
  return out;
}

// ---------------------------------------------------------------------------
//  Clear (distributed clear; gates writes until the full-sync ack)
// ---------------------------------------------------------------------------

void PageBackend::ClearLocal() {
  std::unique_lock<std::shared_mutex> lock(mutex_);

  // Pending slots become pre-clear via generation mismatch; their pages
  // stay reserved (RDMA write may still be in flight) and are freed by the
  // writer's Commit or by the reaper's TTL path.
  ++allocator_generation_;

  // pins_ should be empty because PoolClient::Clear quiesces the copy
  // pipeline.  If not, this is a caller bug; log loudly.  We do not
  // support clearing with active copy pins and make no attempt to salvage
  // them here.  A debug assert turns this into a hard failure under
  // test/CI; release builds keep running (the freed pages cannot be
  // reused until ClearFullSyncAcked re-enables Allocate, so this stays
  // UAF-safe in practice).
  if (!pins_.empty()) {
    MORI_UMBP_ERROR(
        "[PageBackend] ClearLocal with {} active migration pin(s) — caller did not drain "
        "migrations (bug)",
        pins_.size());
    assert(pins_.empty() && "ClearLocal called with active migration pins");
  }

  // Owned: defer pages a read lease or a local reader still covers (a read
  // may be in flight); free the rest immediately.  No
  // REMOVE events — the upcoming full-sync empty snapshot collapses
  // master's index.
  for (auto& [key, slot] : owned_) {
    FreeOrDeferLocked(key, std::move(slot.pages), slot.read_lease_ns.load(std::memory_order_relaxed),
                      std::move(slot.hold), /*pin_token=*/0);
  }
  owned_.clear();
  {
    std::lock_guard<std::mutex> lru_lock(lru_mutex_);
    lru_.clear();
  }

  // Deadlines that mattered are already in deferred_frees_; the rest went
  // with owned_.
  pins_.clear();

  // Drop any queued ADD/REMOVE that the heartbeat hasn't shipped yet: the
  // snapshot we're about to send is the authoritative state.
  pending_events_.clear();

  clear_full_sync_pending_.store(true, std::memory_order_release);
  MORI_UMBP_INFO("[PageBackend] ClearLocal — pending writes will be rejected until ack");
}

void PageBackend::ClearFullSyncAcked() {
  clear_full_sync_pending_.store(false, std::memory_order_release);
}

// ---------------------------------------------------------------------------
//  Heartbeat events (drain / snapshot) — MediumBackend + OwnedLocationSource
// ---------------------------------------------------------------------------

void PageBackend::QueueEventLocked(KvEvent event) {
  // No master, no consumer: DrainPendingEvents is called only by the
  // heartbeat, so queueing here would grow by one entry per put forever.
  if (!event_publishing_) return;
  pending_events_.push_back(std::move(event));
  // Wake the heartbeat the moment the outbox first reaches the threshold.
  // Events are appended one at a time, so `==` fires at most once per
  // batch.  Called under mutex_: auto_flush_cb_ must be cheap and MUST NOT
  // re-enter this object (it only signals the heartbeat thread).
  // Exactness isn't required — the heartbeat interval is the backstop.
  // threshold_ == 0 disables size-based auto-flush entirely (ADDs then
  // ship only on the interval / explicit Flush).
  if (auto_flush_threshold_ > 0 && pending_events_.size() == auto_flush_threshold_ &&
      auto_flush_cb_) {
    auto_flush_cb_();
  }
}

std::vector<KvEvent> PageBackend::DrainPendingEvents() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  std::vector<KvEvent> drained;
  drained.swap(pending_events_);
  return drained;
}

void PageBackend::SetEventPublishing(bool enabled) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  event_publishing_ = enabled;
  // Whatever is already queued has no consumer either; drop it rather than
  // hold it for a master that will never register.
  if (!enabled) pending_events_.clear();
}

// ---------------------------------------------------------------------------
//  Eviction order (the policy that consumes it lives in PeerPool)
// ---------------------------------------------------------------------------

void PageBackend::TrackEvictionOrder() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  if (track_eviction_order_) return;
  track_eviction_order_ = true;
  // Seed keys committed before this call, as coldest.
  std::lock_guard<std::mutex> lru_lock(lru_mutex_);
  for (auto& [key, slot] : owned_) TouchLruLocked(key, slot);
}

std::vector<EvictionOffer> PageBackend::EvictionCandidates(size_t max_count) {
  std::vector<EvictionOffer> out;
  if (max_count == 0) return out;
  std::shared_lock<std::shared_mutex> lock(mutex_);
  if (!track_eviction_order_) return out;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lru_lock(lru_mutex_);
  for (auto it = lru_.rbegin(); it != lru_.rend() && out.size() < max_count; ++it) {
    auto owned_it = owned_.find(*it);
    if (owned_it == owned_.end()) continue;  // defensive; lru_/owned_ stay in sync
    // Skip what Evict() refuses for good (a read lease); a pinned key is
    // offered so the caller can count it as in flight.
    if (HasActiveReadLeaseLocked(owned_it->second, now)) continue;
    // Whole pages, as Capacity() counts them.
    out.push_back(
        EvictionOffer{*it, static_cast<uint64_t>(owned_it->second.pages.size()) * page_size_});
  }
  return out;
}

size_t PageBackend::Touch(const std::vector<std::string>& keys) {
  if (keys.empty()) return 0;
  // Shared, like the resolve paths: only the LRU position changes, and the LRU
  // has its own lock.  Collect first so lru_mutex_ is taken once.
  std::shared_lock<std::shared_mutex> lock(mutex_);
  if (!track_eviction_order_) return 0;
  std::vector<std::pair<const std::string*, OwnedSlot*>> held;
  held.reserve(keys.size());
  for (const auto& key : keys) {
    auto it = owned_.find(key);
    if (it != owned_.end()) held.emplace_back(&key, &it->second);
  }
  if (held.empty()) return 0;
  std::lock_guard<std::mutex> lru_lock(lru_mutex_);
  for (auto& [key, slot] : held) TouchLruLocked(*key, *slot);
  return held.size();
}

std::vector<bool> PageBackend::Lease(const std::vector<std::string>& keys,
                                     std::chrono::milliseconds ttl) {
  std::vector<bool> found(keys.size(), false);
  if (keys.empty()) return found;
  // Shared, like the resolve paths: the lease is an atomic, renewed CAS-max.
  std::shared_lock<std::shared_mutex> lock(mutex_);
  const int64_t deadline = SteadyNs(std::chrono::steady_clock::now() + ttl);
  for (size_t i = 0; i < keys.size(); ++i) {
    auto it = owned_.find(keys[i]);
    if (it != owned_.end()) {
      RenewLeaseAtomic(it->second, deadline);
      found[i] = true;
    }
  }
  return found;
}

void PageBackend::TouchLruLocked(const std::string& key, OwnedSlot& slot) {
  if (!track_eviction_order_) return;
  if (slot.in_lru) {
    lru_.splice(lru_.begin(), lru_, slot.lru_it);
    return;
  }
  lru_.push_front(key);
  slot.lru_it = lru_.begin();
  slot.in_lru = true;
}

void PageBackend::RemoveFromLruLocked(OwnedSlot& slot) {
  if (!slot.in_lru) return;
  lru_.erase(slot.lru_it);
  slot.in_lru = false;
}

void PageBackend::TouchLru(const std::string& key, OwnedSlot& slot) {
  if (!track_eviction_order_) return;
  std::lock_guard<std::mutex> lru_lock(lru_mutex_);
  TouchLruLocked(key, slot);
}

void PageBackend::RemoveFromLru(OwnedSlot& slot) {
  std::lock_guard<std::mutex> lru_lock(lru_mutex_);
  RemoveFromLruLocked(slot);
}

void PageBackend::SetAutoFlushHook(size_t threshold, std::function<void()> cb) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto_flush_threshold_ = threshold;
  auto_flush_cb_ = std::move(cb);
}

std::vector<KvEvent> PageBackend::SnapshotOwnedKeysLocked() const {
  std::vector<KvEvent> out;
  out.reserve(owned_.size());
  for (const auto& kv : owned_) {
    out.push_back(KvEvent{KvEvent::Kind::ADD, kv.first, tier_, kv.second.size});
  }
  return out;
}

// Test-only: a pure read-only snapshot with no outbox side effects.
// Production full-sync uses SnapshotOwnedKeysForFullSync() below; tests use
// this to assert owned state without disturbing the event outbox.
std::vector<KvEvent> PageBackend::SnapshotOwnedKeys() const {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return SnapshotOwnedKeysLocked();
}

std::vector<KvEvent> PageBackend::SnapshotOwnedKeysForFullSync() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto out = SnapshotOwnedKeysLocked();
  // The snapshot is now authoritative: drop the queued delta (already
  // reflected in it) so the next delta carries only new events.
  pending_events_.clear();
  return out;
}

// ---------------------------------------------------------------------------
//  Capacity & buffer-descriptor queries
// ---------------------------------------------------------------------------

uint64_t PageBackend::OwnedKeyCount() const {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return owned_.size();
}

TierCapacity PageBackend::Capacity() const {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  TierCapacity cap;
  if (allocator_) {
    cap.total_bytes = allocator_->TotalBytes();
    cap.available_bytes = allocator_->AvailableBytes();
    cap.max_allocatable_bytes = cap.available_bytes;
  }
  return cap;
}

std::vector<BufferMemoryDescBytes> PageBackend::AllBufferDescs() const {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  std::vector<BufferMemoryDescBytes> out;
  out.reserve(buffer_descs_.size());
  for (size_t i = 0; i < buffer_descs_.size(); ++i) {
    out.push_back({static_cast<uint32_t>(i), buffer_descs_[i]});
  }
  return out;
}

std::vector<BufferMemoryDescBytes> PageBackend::BufferDescsForPages(
    const std::vector<PageLocation>& pages) const {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return BuildBufferDescsLocked(pages);
}

// No lock: buffer_refs_ is built once by InstallTierConfig and immutable
// afterwards, and the local copy path must not contend for mutex_ (the same
// lock every Allocate/Commit/Resolve and the heartbeat snapshot take) per page.
TransferRef PageBackend::BufferRef(uint32_t buffer_index) const {
  if (buffer_index >= buffer_refs_.size()) return TransferRef{};
  return buffer_refs_[buffer_index];
}

std::vector<BufferMemoryDescBytes> PageBackend::BuildBufferDescsLocked(
    const std::vector<PageLocation>& pages) const {
  std::vector<BufferMemoryDescBytes> out;
  std::vector<uint32_t> seen;
  seen.reserve(pages.size());
  for (const auto& p : pages) {
    if (std::find(seen.begin(), seen.end(), p.buffer_index) != seen.end()) continue;
    if (p.buffer_index >= buffer_descs_.size()) continue;  // defensive: skip dangling page refs
    seen.push_back(p.buffer_index);
  }
  std::sort(seen.begin(), seen.end());
  out.reserve(seen.size());
  for (uint32_t idx : seen) out.push_back({idx, buffer_descs_[idx]});
  return out;
}

// ---------------------------------------------------------------------------
//  Read-lease helper
// ---------------------------------------------------------------------------

bool PageBackend::HasActiveReadLeaseLocked(const OwnedSlot& slot,
                                           std::chrono::steady_clock::time_point now) {
  // Exact under the exclusive lock: no resolve can copy the hold meanwhile.
  return slot.read_lease_ns.load(std::memory_order_relaxed) > SteadyNs(now) ||
         slot.hold.use_count() > 1;
}

// ---------------------------------------------------------------------------
//  Reaper (background sweep: pending TTL, expired leases, deferred frees)
// ---------------------------------------------------------------------------

void PageBackend::StartReaper() {
  bool expected = false;
  if (!reaper_running_.compare_exchange_strong(expected, true)) return;
  reaper_thread_ = std::thread([this] { ReaperLoop(); });
}

void PageBackend::StopReaper() {
  if (!reaper_running_.exchange(false)) return;
  reaper_cv_.notify_all();
  if (reaper_thread_.joinable()) reaper_thread_.join();
}

void PageBackend::ReaperLoop() {
  while (reaper_running_.load()) {
    {
      std::unique_lock<std::mutex> lk(reaper_cv_mutex_);
      reaper_cv_.wait_for(lk, reaper_interval_, [this] { return !reaper_running_.load(); });
    }
    if (!reaper_running_.load()) break;
    ReaperSweep();
  }
}

void PageBackend::ReaperSweep() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  const auto now = std::chrono::steady_clock::now();

  // Expire pending slots whose deadline has passed.  No event is emitted:
  // the slot was never owned, master never indexed it.
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (!it->second.owner_pull && it->second.deadline <= now) {
      if (allocator_) allocator_->Deallocate(it->second.pages);
      MORI_UMBP_DEBUG("[PageBackend] reaped pending slot {} ({} bytes)", it->first,
                      it->second.size);
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }

  // Warn about copy pins held far longer than any healthy copy should
  // take.  We never force-free a pin (a worker may still be reading its
  // segments — freeing would be a use-after-free); this is purely an
  // observability signal that a copy worker is stuck.
  constexpr std::chrono::seconds kLongRunningPinWarn{30};
  for (const auto& [key, pin] : pins_) {
    if (now - pin.acquired_at > kLongRunningPinWarn) {
      MORI_UMBP_WARN("[PageBackend] copy pin for key='{}' held >{}s — copy worker stuck?", key,
                     kLongRunningPinWarn.count());
    }
  }

  // Release deferred pages (ClearLocal, a withdrawn copy) that no lease, reader
  // or migration pin covers any more.
  for (auto it = deferred_frees_.begin(); it != deferred_frees_.end();) {
    const auto pin = it->pin_token == 0 ? pins_.end() : pins_.find(it->key);
    const bool pinned = pin != pins_.end() && pin->second.token == it->pin_token;
    if (it->release_at <= now && it->hold.use_count() <= 1 && !pinned) {
      if (allocator_) allocator_->Deallocate(it->pages);
      MORI_UMBP_DEBUG("[PageBackend] released deferred key='{}' pages={}", it->key,
                      it->pages.size());
      it = deferred_frees_.erase(it);
    } else {
      ++it;
    }
  }
}

// ---------------------------------------------------------------------------
//  Factory
// ---------------------------------------------------------------------------

std::unique_ptr<MediumBackend> MakePageBackend(TierType tier, uint64_t page_size,
                                               PageBackend::OwnershipConfig ownership,
                                               std::chrono::milliseconds pending_ttl,
                                               std::chrono::milliseconds read_lease_ttl) {
  return std::make_unique<PageBackend>(tier, page_size, std::move(ownership), pending_ttl,
                                       read_lease_ttl);
}

}  // namespace mori::umbp
