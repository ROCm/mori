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
#include "umbp/distributed/distributed_client.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include "mori/io/engine.hpp"
#include "mori/utils/mori_log.hpp"
#include "umbp/common/config.h"
#include "umbp/common/nic_limits.h"
#include "umbp/distributed/config.h"

namespace mori::umbp {

DistributedClient::DistributedClient(const UMBPConfig& config)
    : config_(config), platform_(MakePoolPlatform(config.sim)) {
  if (!config.distributed.has_value()) {
    throw std::runtime_error("DistributedClient requires UMBPConfig::distributed to be set");
  }

  std::string config_error;
  if (!config.ValidateStorageConfig(&config_error)) {
    throw std::runtime_error("invalid UMBP storage config: " + config_error);
  }
  if (config.sim.enabled) sim_trace_ = std::make_unique<SimTrace>(config.sim.trace_path);
  auto dc = config.distributed.value();
  if (!config.backend_policy_path.empty()) dc.backend_policy_path = config.backend_policy_path;
  if (config.page_size.has_value()) dc.dram_page_size = *config.page_size;
  local_only_ = dc.master_config.master_address.empty();

  // All three ownership blocks are lowered unconditionally; dc.medium selects
  // the one PoolClient::Init actually builds a backend from (exactly one medium
  // per node — see UMBPMedium in common/config.h).  Lowering all three keeps
  // this function free of medium branching and lets one deployment template
  // carry dram/hbm/ssd sizing while choosing between them with a single field.
  //
  // Ownership (ptr, hugepages, NUMA, prefault) moved into PoolClient's DRAM
  // PageBackend — it self-allocates at Init() instead of DistributedClient
  // calling HostMemAllocator and handing over a buffer pointer
  // (backend-agnostic refactor Phase 2b).  Only the
  // sizing/policy knobs cross this boundary now.
  DramOwnershipConfig dram_ownership;
  dram_ownership.numa_nodes = NormalizeNumaNodes(config.dram.numa_nodes);
  dram_ownership.buffer_sizes = SplitNumaCapacity(
      config.dram.capacity_bytes, dram_ownership.numa_nodes.size(), dc.dram_page_size);
  dram_ownership.use_hugepages = config.dram.use_hugepages;
  dram_ownership.hugepage_size = config.dram.hugepage_size;
  dram_ownership.prefault = config.dram.prefault;
  dram_ownership.numa_strict = config.dram.numa_strict;
  dram_ownership.prefault_threads = config.dram.prefault_threads;
  dram_ownership.max_mr_bytes = config.dram.max_mr_bytes;

  // SSD came back to the distributed data plane as a MediumBackend: Phase 0
  // unwired the old PeerSsdManager special case, and PoolClient::Init builds an
  // SsdBackend from PoolClientConfig::ssd the same way it builds DRAM and HBM.
  //
  // PeerSsdConfig::enabled is set by ToPoolClientConfig from dc.medium, NOT
  // from config.ssd.enabled — that flag defaults to true and describes the
  // LOCAL-mode tier, so keying the distributed medium off it would make every
  // existing distributed deployment start advertising SSD capacity it had never
  // opted into.
  PeerSsdConfig ssd_ownership;
  ssd_ownership.ssd = config.ssd;

  // HBM is different again: dc.hbm carries everything PoolClient's HBM
  // PageBackend needs (device/capacity), and ToPoolClientConfig lowers it
  // directly from dc — no ownership struct crosses this boundary the way dram's
  // hugepages/NUMA/prefault knobs do, because hipMalloc has none of those
  // dimensions.
  // The ranged scratch arena. It is registered with the transfer engine below.
  // It is touched once per remote ranged operation, not held as a cache, but
  // where it lives matters: its NUMA node picks the NICs its RDMA leg uses, and
  // the copy into a GPU on the other socket crosses the socket link -- hence the
  // NUMA layout for a client many GPUs share.  Its page size matters too: each
  // arena is one NIC memory region, and hugepages cut its translation entries.
  //
  // Zero (the default) skips both arenas. Local operations and direct
  // fabric ranges need neither.
  if (dc.ranged_scratch_size > 0) AllocateRangedScratch(dc);

  auto pc_config = ToPoolClientConfig(dc, std::move(dram_ownership), std::move(ssd_ownership),
                                      config.dram.high_watermark, config.dram.low_watermark);
  pc_config.ranged_get_scratch = ranged_get_scratch_;
  pc_config.ranged_put_scratch = ranged_put_scratch_;

  pool_client_ = std::make_unique<PoolClient>(std::move(pc_config), platform_);
  if (!pool_client_->Init()) {
    pool_client_.reset();
    FreeRangedScratch();
    throw std::runtime_error("DistributedClient: PoolClient::Init() failed");
  }
  // Registered explicitly rather than through a backend: each arena is a remote
  // endpoint for RDMA reads and writes, so it needs a memory region even though
  // no medium owns it. Skipped entirely when the deployment did not opt in.  An
  // arena laid out by NUMA node is one region per node, so each records its own.
  bool registered = true;
  for (const auto* arenas : {&ranged_get_scratch_, &ranged_put_scratch_}) {
    for (const auto& arena : *arenas) {
      registered = registered && pool_client_->RegisterMemory(arena.buffer, arena.size);
    }
  }
  if (!registered) {
    pool_client_->Shutdown();
    pool_client_.reset();
    FreeRangedScratch();
    throw std::runtime_error("DistributedClient: ranged scratch registration failed");
  }
  // An arena is a NIC memory region only where this node has an RDMA engine.
  // Each is checked on its own: one arena's hugepages can fall back to 4 KiB
  // pages after another's got them.
  if (!dc.io_engine.host.empty()) {
    for (const auto& handle : ranged_scratch_handles_) {
      WarnIfNicRegionExceedsAinicLimit(
          "Ranged scratch arena", handle.mapped_size, handle.actual_alignment,
          "Use UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES or a smaller "
          "UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES.");
    }
  }

  std::string tags_str;
  for (const auto& t : dc.master_config.tags) {
    if (!tags_str.empty()) tags_str += ',';
    tags_str += t;
  }

  // Only the live medium's sizing is logged: the other two blocks were lowered
  // but never allocated from, and printing them invites reading a config that
  // is not in effect (the exact confusion the single selector removes).
  const auto mb = [](uint64_t bytes) { return std::to_string(bytes / (1024 * 1024)); };
  std::string medium_desc;
  switch (dc.medium) {
    case UMBPMedium::DRAM:
      medium_desc = "DRAM pool=" + mb(config_.dram.capacity_bytes) +
                    "MB hugepages=" + (config_.dram.use_hugepages ? "true" : "false") +
                    " hugepage_size=" + mb(config_.dram.hugepage_size) +
                    "MB numa_nodes=" + FormatNumaNodes(config_.dram.numa_nodes);
      break;
    case UMBPMedium::HBM:
      medium_desc =
          "HBM pool=" + mb(dc.hbm.capacity_bytes) + "MB device=" + std::to_string(dc.hbm.device);
      break;
    case UMBPMedium::SSD:
      // The arena's bytes are on SsdBackend's own Init line.
      medium_desc = "SSD pool=" + mb(config_.ssd.capacity_bytes) +
                    "MB backend=" + config_.ssd.ssd_backend + " dir=" + config_.ssd.storage_dir +
                    " staging_slots=" +
                    (dc.ssd_staging_buffer_slots > 0 ? std::to_string(dc.ssd_staging_buffer_slots)
                                                     : std::string("preset"));
      break;
  }

  MORI_UMBP_INFO(
      "[DistributedClient] initialized — "
      "node_id={} node_address={} master={} medium=[{}] "
      "page_size={}KB staging_buffer={}MB peer_port={} cache_remote={} "
      "io_engine={}:{} tags=[{}]",
      dc.master_config.node_id, dc.master_config.node_address, dc.master_config.master_address,
      medium_desc, dc.dram_page_size / 1024, dc.staging_buffer_size / (1024 * 1024),
      dc.peer_service_port, dc.cache_remote_fetches, dc.io_engine.host, dc.io_engine.port,
      tags_str);
}

DistributedClient::~DistributedClient() { Close(); }

// ---------------------------------------------------------------------------
// Core KV Operations
// ---------------------------------------------------------------------------

void DistributedClient::ConfigureKvIndexer(const KvIndexerConfig& config) {
  std::unique_lock lock(op_mutex_);
  if (closed_ || closing_) throw std::logic_error("client is closed");
  pool_client_->ConfigureKvIndexer(config);
  kv_metadata_provider_ = config.metadata_provider;
}

KvMetadataPin DistributedClient::RegisterKvBlock(const KvBlockMetadata& block) {
  std::shared_lock lock(op_mutex_);
  if (closed_ || closing_) throw std::logic_error("client is closed");
  return pool_client_->RegisterKvBlock(block);
}

bool DistributedClient::Put(const std::string& key, uintptr_t src, size_t size) {
  return Put(key, src, size, KeyClasses{});
}

bool DistributedClient::Put(const std::string& key, uintptr_t src, size_t size,
                            const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "put", 1, size);
  if (closing_) return false;
  auto metadata = PrepareKvMetadata({key});
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  const auto* ptr = reinterpret_cast<const void*>(src);
  if (!classes.Any()) return call.Result(pool_client_->Put(key, ptr, size));
  const auto stored = pool_client_->BatchPut({key}, {ptr}, {size}, &classes);
  return call.Result(!stored.empty() && stored.front());
}

bool DistributedClient::Get(const std::string& key, uintptr_t dst, size_t size) {
  SimCall call(sim_trace_.get(), "get", 1, size);
  if (closing_) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  return call.Result(pool_client_->Get(key, reinterpret_cast<void*>(dst), size));
}

bool DistributedClient::Exists(const std::string& key) const {
  SimCall call(sim_trace_.get(), "exists", 1, 0);
  if (closing_) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  return call.Result(pool_client_->Exists(key));
}

// ---------------------------------------------------------------------------
// Batch Operations
// ---------------------------------------------------------------------------

std::vector<bool> DistributedClient::BatchPut(const std::vector<std::string>& keys,
                                              const std::vector<uintptr_t>& srcs,
                                              const std::vector<size_t>& sizes) {
  return BatchPut(keys, srcs, sizes, KeyClasses{});
}

std::vector<bool> DistributedClient::BatchPut(const std::vector<std::string>& keys,
                                              const std::vector<uintptr_t>& srcs,
                                              const std::vector<size_t>& sizes,
                                              const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put", keys.size(), sizes);
  if (closing_) return std::vector<bool>(keys.size(), false);
  auto metadata = PrepareKvMetadata(keys);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);

  std::vector<const void*> src_ptrs(srcs.size());
  for (size_t i = 0; i < srcs.size(); ++i) {
    src_ptrs[i] = reinterpret_cast<const void*>(srcs[i]);
  }
  return call.Result(pool_client_->BatchPut(keys, src_ptrs, sizes, &classes));
}

std::vector<bool> DistributedClient::BatchPutWithDepth(const std::vector<std::string>& keys,
                                                       const std::vector<uintptr_t>& srcs,
                                                       const std::vector<size_t>& sizes,
                                                       const std::vector<int>& depths) {
  return BatchPutWithDepth(keys, srcs, sizes, depths, KeyClasses{});
}

std::vector<bool> DistributedClient::BatchPutWithDepth(const std::vector<std::string>& keys,
                                                       const std::vector<uintptr_t>& srcs,
                                                       const std::vector<size_t>& sizes,
                                                       const std::vector<int>& /*depths*/,
                                                       const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put_with_depth", keys.size(), sizes);
  // Depth was a master-side hint for the prior allocator; in the
  // master-as-advisor design master no longer tracks per-key depth.
  // Forward to the depth-less BatchPut and silently drop the hint.
  if (closing_) return std::vector<bool>(keys.size(), false);
  auto metadata = PrepareKvMetadata(keys);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);
  std::vector<const void*> src_ptrs(srcs.size());
  for (size_t i = 0; i < srcs.size(); ++i) {
    src_ptrs[i] = reinterpret_cast<const void*>(srcs[i]);
  }
  return call.Result(pool_client_->BatchPut(keys, src_ptrs, sizes, &classes));
}

std::vector<bool> DistributedClient::BatchGet(const std::vector<std::string>& keys,
                                              const std::vector<uintptr_t>& dsts,
                                              const std::vector<size_t>& sizes) {
  SimCall call(sim_trace_.get(), "batch_get", keys.size(), sizes);
  if (closing_) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);

  std::vector<void*> dst_ptrs(dsts.size());
  for (size_t i = 0; i < dsts.size(); ++i) {
    dst_ptrs[i] = reinterpret_cast<void*>(dsts[i]);
  }
  return call.Result(pool_client_->BatchGet(keys, dst_ptrs, sizes));
}

std::vector<bool> DistributedClient::BatchGetRanges(
    const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dsts,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets) {
  SimCall call(sim_trace_.get(), "batch_get_ranges", keys.size(), sizes);
  if (closing_) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_ || !pool_client_) return std::vector<bool>(keys.size(), false);
  std::vector<std::vector<void*>> dst_ptrs(dsts.size());
  for (size_t i = 0; i < dsts.size(); ++i) {
    dst_ptrs[i].reserve(dsts[i].size());
    for (uintptr_t ptr : dsts[i]) dst_ptrs[i].push_back(reinterpret_cast<void*>(ptr));
  }
  return call.Result(pool_client_->BatchGetRanges(keys, dst_ptrs, sizes, src_offsets));
}

std::vector<bool> DistributedClient::BatchPutRanges(
    const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
    const std::vector<std::vector<uintptr_t>>& srcs, const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& dst_offsets) {
  return BatchPutRanges(keys, object_sizes, srcs, sizes, dst_offsets, KeyClasses{});
}

std::vector<bool> DistributedClient::BatchPutRanges(
    const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
    const std::vector<std::vector<uintptr_t>>& srcs, const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& dst_offsets, const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put_ranges", keys.size(), sizes);
  if (closing_) return std::vector<bool>(keys.size(), false);
  auto metadata = PrepareKvMetadata(keys);
  std::shared_lock lk(op_mutex_);
  if (closed_ || !pool_client_) return std::vector<bool>(keys.size(), false);
  std::vector<std::vector<const void*>> src_ptrs(srcs.size());
  for (size_t i = 0; i < srcs.size(); ++i) {
    src_ptrs[i].reserve(srcs[i].size());
    for (uintptr_t ptr : srcs[i]) src_ptrs[i].push_back(reinterpret_cast<const void*>(ptr));
  }
  return call.Result(
      pool_client_->BatchPutRanges(keys, object_sizes, src_ptrs, sizes, dst_offsets, &classes));
}

std::vector<bool> DistributedClient::BatchExists(const std::vector<std::string>& keys) const {
  SimCall call(sim_trace_.get(), "batch_exists", keys.size(), 0);
  if (closing_) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);

  // Single batched gRPC instead of N per-key Lookup RPCs (was the #5
  // bottleneck — sglang probes with batch_size=128 used to emit 128
  // roundtrips per BatchExists call).
  return call.Result(pool_client_->BatchExists(keys));
}

std::vector<bool> DistributedClient::BatchContains(const std::vector<std::string>& keys) const {
  if (closing_) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);
  return pool_client_->BatchContains(keys);
}

size_t DistributedClient::BatchPrefetch(const std::vector<std::string>& keys) {
  if (closing_) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  return pool_client_->BatchPrefetch(keys);
}

size_t DistributedClient::BatchExistsConsecutive(const std::vector<std::string>& keys) const {
  SimCall call(sim_trace_.get(), "batch_exists_consecutive", keys.size(), 0);
  if (closing_) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;

  // One batched gRPC, then scan the parallel result vector for the first
  // missing key.  A wire failure or size mismatch surfaces as an all-false
  // vector from BatchExists and we return 0 (same failure posture as
  // the old loop-over-Exists path).
  auto found = pool_client_->BatchExists(keys);
  for (size_t i = 0; i < found.size(); ++i) {
    if (!found[i]) return call.Result(i);
  }
  return call.Result(keys.size());
}

size_t DistributedClient::BatchTouch(const std::vector<std::string>& keys) {
  if (closing_ || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  return pool_client_->BatchTouch(keys);
}

std::vector<bool> DistributedClient::BatchDiscard(const std::vector<std::string>& keys) {
  if (closing_ || keys.empty()) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);
  return pool_client_->BatchDiscard(keys);
}

size_t DistributedClient::BatchRemove(const std::vector<std::string>& keys) {
  if (closing_ || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_ || !pool_client_) return 0;
  return pool_client_->BatchRemove(keys);
}

bool DistributedClient::SetLocalEvictionHooks(LocalEvictionHooks hooks) {
  if (closing_) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  return pool_client_->SetLocalEvictionHooks(std::move(hooks));
}

size_t DistributedClient::BatchSetKeyClass(const std::string& pool,
                                           const std::vector<std::string>& keys,
                                           const std::vector<uint32_t>& tags,
                                           const std::vector<uint64_t>& labels) {
  if (closing_ || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  return pool_client_->BatchSetKeyClass(pool, keys, tags, labels);
}

bool DistributedClient::ListPoolObjects(uint64_t cursor, uint64_t epoch, uint32_t max_objects,
                                        uint32_t slice_us, uint32_t /*gap_us*/,
                                        PoolObjectPage* page) {
  // One slice a call: the caller's own loop is the gap between two of them.
  std::shared_lock lk(op_mutex_);
  if (closing_ || closed_ || page == nullptr) return false;
  return pool_client_->ListPoolObjects(cursor, epoch, max_objects, slice_us, page);
}

bool DistributedClient::SetPoolRules(const std::string& pool, const std::string& table_json,
                                     std::string* error) {
  std::shared_lock lk(op_mutex_);
  if (closing_ || closed_) {
    if (error != nullptr) *error = "the client is closed";
    return false;
  }
  return pool_client_->SetPoolRules(pool, table_json, error);
}

std::string DistributedClient::GetPoolRulesState() {
  std::shared_lock lk(op_mutex_);
  if (closing_ || closed_) return {};
  return pool_client_->GetPoolRulesState();
}

bool DistributedClient::SetEvictionWatermarks(const std::string& tier, double high_watermark,
                                              double low_watermark, std::string* error) {
  std::shared_lock lk(op_mutex_);
  if (closing_ || closed_) {
    if (error != nullptr) *error = "the client is closed";
    return false;
  }
  return pool_client_->SetEvictionWatermarks(tier, high_watermark, low_watermark, error);
}

// ---------------------------------------------------------------------------
// RegisterMemory / DeregisterMemory
// ---------------------------------------------------------------------------

bool DistributedClient::RegisterMemory(uintptr_t ptr, size_t size, mori::io::MemoryLocationType loc,
                                       int device, MemoryRegistration mode) {
  SimCall call(sim_trace_.get(), "register_memory", 0, size);
  if (closing_) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  return call.Result(
      pool_client_->RegisterMemory(reinterpret_cast<void*>(ptr), size, loc, device, mode));
}

bool DistributedClient::RegisterFabricMemory(uintptr_t ptr, size_t size, int device,
                                             const mori::io::MemoryDesc& exported) {
  if (closing_) return false;
  std::shared_lock lock(op_mutex_);
  if (closed_) return false;
  return pool_client_->RegisterMemory(reinterpret_cast<void*>(ptr), size,
                                      mori::io::MemoryLocationType::GPU, device,
                                      MemoryRegistration::kPinned, &exported);
}

void DistributedClient::DeregisterMemory(uintptr_t ptr) {
  SimCall call(sim_trace_.get(), "deregister_memory", 0, 0, -1);
  if (closing_) return;
  std::shared_lock lk(op_mutex_);
  if (closed_) return;
  pool_client_->DeregisterMemory(reinterpret_cast<void*>(ptr));
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

bool DistributedClient::Clear() {
  SimCall call(sim_trace_.get(), "clear", 0, 0);
  // Vacuously done during shutdown / teardown: there is no live client to
  // converge with master, so callers in close paths should not see a
  // spurious failure.
  if (closing_) return call.Result(true);
  // Exclusive lock: Clear races with every Put/Get/Batch* (which take
  // shared_lock) and with Close (which takes unique_lock).  Holding it
  // here keeps local in-flight public API calls out of the clear
  // window — remote in-flight RDMA reads are not in scope (best
  // effort; see distributed-clear-full-sync-plan-zh.md).
  std::unique_lock lk(op_mutex_);
  if (closed_ || !pool_client_) return call.Result(true);
  const bool ok = pool_client_->Clear();
  if (ok) {
    MORI_UMBP_INFO("[DistributedClient] Clear() completed full-sync empty snapshot");
  } else {
    MORI_UMBP_WARN("[DistributedClient] Clear() full-sync empty snapshot failed");
  }
  return call.Result(ok);
}

bool DistributedClient::Flush() {
  SimCall call(sim_trace_.get(), "flush", 0, 0);
  if (closing_) return call.Result(true);
  std::shared_lock lk(op_mutex_);
  if (closed_ || !pool_client_) return call.Result(true);
  // Indexer reporting is independent of whether this node has a master.
  if (pool_client_->HasMaster()) pool_client_->Master().FlushHeartbeat();
  return call.Result(pool_client_->FlushKvIndexer());
}

void DistributedClient::Close() {
  SimCall call(sim_trace_.get(), "close", 0, 0, -1);
  closing_ = true;
  std::unique_lock lk(op_mutex_);
  if (closed_) return;
  closed_ = true;

  if (pool_client_) {
    pool_client_->Shutdown();
    pool_client_.reset();
  }

  // Only after Shutdown has deregistered the regions — the arenas are
  // caller-owned and PoolClient holds a memory region over each until then.
  FreeRangedScratch();

  MORI_UMBP_INFO("[DistributedClient] closed");
}

void DistributedClient::AllocateRangedScratch(const UMBPDistributedConfig& dc) {
  HostBufferOptions opts;
  if (dc.ranged_scratch_use_hugepages) {
    opts.backing = HostBufferBacking::kAnonymousHugetlb;
    opts.hugepage_size = dc.ranged_scratch_hugepage_size;
  }
  if (dc.ranged_scratch_numa_layout && LayOutRangedScratchByNuma(dc.ranged_scratch_size, opts)) {
    return;
  }
  // One arena per direction, each of ranged_scratch_size, so the two
  // directions never share a buffer or a lock and can run concurrently.
  for (auto* arenas : {&ranged_get_scratch_, &ranged_put_scratch_}) {
    HostBufferHandle handle = platform_->AllocateHost(dc.ranged_scratch_size, opts);
    if (!handle.valid()) {
      // HostBufferHandle is not RAII and the destructor/Close() won't run when a
      // constructor throws, so free whatever did allocate before bailing out.
      FreeRangedScratch();
      throw std::runtime_error("DistributedClient: memory allocation failed for ranged scratch");
    }
    ranged_scratch_handles_.push_back(handle);
    arenas->push_back({handle.ptr, handle.mapped_size});
  }
  // Hugepages fall back to 4 KiB silently, so log what was actually mapped.
  const HostBufferHandle& first = ranged_scratch_handles_.front();
  MORI_UMBP_INFO(
      "[DistributedClient] ranged scratch: 2 arenas x {} MiB, {} KiB pages ({})",
      first.mapped_size >> 20, first.actual_alignment >> 10,
      first.actual_backing == HostBufferBacking::kAnonymousHugetlb ? "hugetlb" : "anonymous");
}

bool DistributedClient::LayOutRangedScratchByNuma(size_t bytes, const HostBufferOptions& base) {
  // An equal part of the bytes per node that has GPUs.  The shards are counted
  // over the whole arena, as they are for one arena, so a shard is
  // bytes / shards either way; unset, there is one per GPU.
  const auto gpus = GpuNumaNodes();
  std::set<int> nodes;
  for (const auto& [device, node] : gpus) nodes.insert(node);
  if (nodes.empty()) {
    MORI_UMBP_INFO("[DistributedClient] ranged scratch: no GPU NUMA affinity, so one arena");
    return false;
  }
  const size_t part = bytes / nodes.size() / 64 * 64;
  if (part == 0) {
    MORI_UMBP_WARN(
        "[DistributedClient] ranged scratch: {} B is too small for {} NUMA nodes, so one arena",
        bytes, nodes.size());
    return false;
  }
  const size_t asked = RangedScratchShardsFromEnv();
  const size_t shards = std::max<size_t>(1, (asked > 0 ? asked : gpus.size()) / nodes.size());
  if (asked > 0 && shards * nodes.size() != asked) {
    MORI_UMBP_WARN(
        "[DistributedClient] ranged scratch: UMBP_DISTRIBUTED_RANGED_SCRATCH_SHARDS={} is not a "
        "multiple of the {} NUMA nodes with GPUs, so {} shards",
        asked, nodes.size(), shards * nodes.size());
  }

  std::string layout;
  for (const int node : nodes) {
    HostBufferOptions opts = base;
    opts.numa_node = node;
    opts.numa_bind_mode = NumaBindMode::kBind;
    opts.require_numa_binding = true;
    for (auto* arenas : {&ranged_get_scratch_, &ranged_put_scratch_}) {
      HostBufferHandle handle = platform_->AllocateHost(part, opts);
      if (!handle.valid()) {
        MORI_UMBP_WARN(
            "[DistributedClient] ranged scratch: {} B on NUMA node {} unavailable, so one arena",
            part, node);
        FreeRangedScratch();
        return false;
      }
      arenas->push_back({handle.ptr, part, node, shards});
      ranged_scratch_handles_.push_back(handle);
    }
    layout += (layout.empty() ? "node " : ", node ") + std::to_string(node) + ": " +
              std::to_string(shards) + " x " + std::to_string((part / shards) >> 10) + " KiB";
  }
  const HostBufferHandle& first = ranged_scratch_handles_.front();
  MORI_UMBP_INFO(
      "[DistributedClient] ranged scratch: 2 arenas x {} KiB by NUMA node ({}), {} KiB pages ({})",
      (part * nodes.size()) >> 10, layout, first.actual_alignment >> 10,
      first.actual_backing == HostBufferBacking::kAnonymousHugetlb ? "hugetlb" : "anonymous");
  return true;
}

void DistributedClient::FreeRangedScratch() {
  for (auto& handle : ranged_scratch_handles_) platform_->FreeHost(handle);
  ranged_scratch_handles_.clear();
  ranged_get_scratch_.clear();
  ranged_put_scratch_.clear();
}

bool DistributedClient::IsDistributed() const { return true; }

bool DistributedClient::SupportsRangedIO() const {
  // This capability covers arbitrary caller buffers. Strict fabric can
  // also transfer registered ranges directly, but an unregistered range
  // still needs scratch when its key routes to a peer.
  //
  // Deliberately NOT gated on the medium.  SSD used to be excluded here on the
  // reasoning that its bytes are not addressable by the transfer layer, but
  // that is exactly what SsdBackend already solves for every other operation:
  // it publishes a registered host staging arena and spills behind it, so a
  // resolved SSD key reaches BuildLocalRangeTransfers as ordinary pages and the
  // object-range -> page-range arithmetic never learns which medium it is
  // walking (ssd_backend.h).  All four ranged paths therefore work on an SSD
  // node: get and put, each local and remote.
  //
  // What the medium changes is the saving, not the correctness.  A local
  // ranged get off SSD reads only its extent (design-ssd-ranged-io.md D1); a
  // remote one still stages the whole object (D2).  Ranged put tiles its
  // object, so the single whole-object write was always going to happen.
  //
  // The one exception is a node with no master.  Nothing can route a key off
  // this node, so every ranged operation it will ever serve is the local path
  // -- which reads and writes the medium's own pages directly and never
  // touches an arena.  Requiring one there would make an embedded deployment
  // either report ranged I/O as unsupported or allocate two arenas it cannot
  // use.
  if (local_only_) return true;
  return !ranged_get_scratch_.empty() && !ranged_put_scratch_.empty();
}

bool DistributedClient::ReportExternalKvBlocks(const std::vector<std::string>& hashes,
                                               TierType tier) {
  if (!pool_client_) return false;
  return pool_client_->ReportExternalKvBlocks(hashes, tier);
}

bool DistributedClient::RevokeExternalKvBlocks(const std::vector<std::string>& hashes,
                                               TierType tier) {
  if (!pool_client_) return false;
  return pool_client_->RevokeExternalKvBlocks(hashes, tier);
}

bool DistributedClient::RevokeAllExternalKvBlocksAtTier(TierType tier) {
  if (!pool_client_) return false;
  return pool_client_->RevokeAllExternalKvBlocksAtTier(tier);
}

std::vector<IUMBPClient::ExternalKvMatch> DistributedClient::MatchExternalKv(
    const std::vector<std::string>& hashes, bool count_as_hit) {
  if (!pool_client_) return {};

  std::vector<MasterClient::ExternalKvNodeMatch> raw;
  if (!pool_client_->MatchExternalKv(hashes, &raw, count_as_hit)) return {};

  std::vector<IUMBPClient::ExternalKvMatch> result;
  result.reserve(raw.size());
  for (auto& r : raw) {
    IUMBPClient::ExternalKvMatch m;
    m.node_id = std::move(r.node_id);
    m.peer_address = std::move(r.peer_address);
    m.hashes_by_tier = std::move(r.hashes_by_tier);
    result.push_back(std::move(m));
  }
  return result;
}

std::vector<IUMBPClient::ExternalKvHitCountEntry> DistributedClient::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes) {
  if (!pool_client_) return {};

  std::vector<MasterClient::ExternalKvHitCountEntry> raw;
  if (!pool_client_->GetExternalKvHitCounts(hashes, &raw)) return {};

  std::vector<IUMBPClient::ExternalKvHitCountEntry> result;
  result.reserve(raw.size());
  for (auto& r : raw) {
    IUMBPClient::ExternalKvHitCountEntry entry;
    entry.hash = std::move(r.hash);
    entry.hit_count_total = r.hit_count_total;
    result.push_back(std::move(entry));
  }
  return result;
}

}  // namespace mori::umbp
