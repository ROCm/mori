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

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "umbp/common/numa_config.h"

namespace mori::umbp {

// Forward-declared rather than included: the dependency runs the other way
// (distributed/metrics/metric_sink.h is a distributed-layer header), and the
// config only ever stores a pointer to one.
class MetricSink;

enum class UMBPRole : int {
  Standalone = 0,
  SharedSSDLeader = 1,
  SharedSSDFollower = 2,
};

enum class UMBPSsdLayoutMode : int {
  SegmentedLog = 1,
  OffsetAllocator = 2,
};

enum class UMBPIoBackend : int {
  Posix = 0,
  IoUring = 1,
};

enum class UMBPDurabilityMode : int {
  Strict = 0,
  Relaxed = 1,
};

// Default UMBP_DRAM_MAX_MR_BYTES.  AMD Pensando AINIC (ionic) firmware before
// 1.117.5-a-190 translates only the first 2^18 page entries of a memory region
// and silently aliases the rest, which with 2 MiB pages is 512 GiB.  On 4 KiB
// pages the safe value is 1 GiB; PageBackend warns about a larger region.
inline constexpr uint64_t kDefaultDramMaxMrBytes = 512ULL << 30;

struct UMBPDramConfig {
  size_t capacity_bytes = 4ULL * 1024 * 1024 * 1024;
  // Accepted and ignored: nothing reads these two.  They stay only because
  // vLLM's embedded UMBP connector assigns them from Python when its
  // dram_use_shared_memory / dram_shm_name options are set.  Delete them,
  // with their bindings, once it stops.
  bool use_shared_memory = false;
  std::string shm_name = "/umbp_dram";
  double high_watermark = 0.95;
  double low_watermark = 0.9;

  // Host memory options.
  bool use_hugepages = false;
  size_t hugepage_size = 2ULL * 1024 * 1024;  // 2 MiB
  std::vector<int> numa_nodes;                // Empty = no NUMA binding.
  bool prefault = true;
  bool numa_strict = false;
  int prefault_threads = 0;  // 0 = automatic (up to 16), 1 = serial.
  // Largest piece of a host buffer registered with the NIC as one memory
  // region; a bigger buffer is registered in pieces.  0 = no limit.
  size_t max_mr_bytes = kDefaultDramMaxMrBytes;
};

struct UMBPIoConfig {
  UMBPIoBackend backend = UMBPIoBackend::IoUring;
  size_t queue_depth = 4096;
  // Rings for batch reads per drive, apart from the write ring, so concurrent
  // batches overlap on the drive.  1 = reads share the write ring and its lock.
  size_t read_rings = 4;
};

struct UMBPDurabilityConfig {
  UMBPDurabilityMode mode = UMBPDurabilityMode::Strict;
};

struct UMBPSsdConfig {
  bool enabled = true;
  // Comma-separated (same convention as spdk_nvme_pci_addr).  Naming >1 directory
  // — normally one mount point per drive — fans the tier across them via
  // ShardedSsdTier for their aggregate bandwidth.  capacity_bytes is the TOTAL,
  // split evenly among the directories.
  std::string storage_dir = "/tmp/umbp_ssd";
  size_t capacity_bytes = 32ULL * 1024 * 1024 * 1024;
  UMBPSsdLayoutMode layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  // offset_allocator layout, records written in place (demotions): write the
  // record's 4 KiB header block once, at commit and on the committing thread,
  // instead of at reserve and again at commit through the drive's one write
  // ring, whose lock makes concurrent demotions take turns.  The reserve-time
  // header is for the segment log's scanner; this layout is never scanned.
  // Ignored with strict durability.  (UMBP_SSD_PREFIX_ONCE)
  bool prefix_once = false;
  // The unit disk is reclaimed in: evicted records keep their bytes until every
  // record in their segment is gone and the file is deleted.  Each live segment
  // also holds an fd: at 4 GiB a 1.5 TB tier needs ~350, under the usual soft
  // RLIMIT_NOFILE of 1,024.  A tier smaller than 8 segments uses capacity / 8.
  size_t segment_size_bytes = 4ULL * 1024 * 1024 * 1024;
  UMBPIoConfig io;
  UMBPDurabilityConfig durability;

  // Threads for the sharded tier's batch paths, i.e. ACROSS drives.  0 = one per
  // shard, which is what saturates N drives.  Ignored with a single directory.
  int shard_io_threads = 0;

  // Threads for the CPU-bound phases WITHIN one SSDTier (CRC verify on read, CRC
  // + record assembly on write).  Defaults to 4 to match the DRAM tier, so a
  // DRAM-vs-SSD comparison is not silently 4 threads against 1.
  int tier_io_threads = 4;

  // Bypass the page cache (O_DIRECT).  On by default: the tier is itself a cache,
  // so buffered I/O adds a second unmanaged DRAM cache that steals host memory
  // from the DRAM tier and makes any drive measurement meaningless (a run can be
  // served entirely from RAM, moving zero bytes to the device).  Safe as a default
  // because the tier probes O_DIRECT at startup and falls back to buffered with a
  // warning on tmpfs/overlayfs.  Set false to deliberately exploit the page cache.
  bool direct_io = true;

  // Coalesce concurrent reads of the same key: only the first touches the drive,
  // the rest are served by memcpy from its buffer.  For MLA + TP, where every
  // attention-TP rank GETs a byte-identical key; MHA keys carry a per-rank suffix
  // and never collide, so it is a no-op there.  [SsdPerf/peer] reports
  // merged=/merged_total=, which is what tells you it fired.
  bool single_flight_reads = true;

  // Checksum on write, verify on read.  Turning it off isolates how much of the
  // SSD path's cost is integrity work (the DRAM tier does none).  Records written
  // with it off are marked kFlagNoCrc and stay readable either way.
  bool verify_crc = true;

  // Split storage_dir on ',' — one entry per drive.  Always returns at least
  // one element (falls back to the default when the string is empty).
  std::vector<std::string> StorageDirs() const {
    std::vector<std::string> dirs;
    size_t start = 0;
    while (start <= storage_dir.size()) {
      size_t comma = storage_dir.find(',', start);
      if (comma == std::string::npos) comma = storage_dir.size();
      std::string part = storage_dir.substr(start, comma - start);
      // Trim surrounding whitespace so "a, b" works as well as "a,b".
      size_t b = part.find_first_not_of(" \t");
      size_t e = part.find_last_not_of(" \t");
      if (b != std::string::npos) dirs.push_back(part.substr(b, e - b + 1));
      if (comma == storage_dir.size()) break;
      start = comma + 1;
    }
    if (dirs.empty()) dirs.push_back("/tmp/umbp_ssd");
    return dirs;
  }

  // Local SSD-tier capacity watermarks for the distributed PeerSsdManager's
  // local eviction.  When used/total crosses high_watermark the owner
  // peer evicts its oldest keys down to low_watermark.  Mirrors the DRAM tier's
  // env-tunable convention (UMBP_DRAM_HIGH_WM / LOW_WM); NOT the master-side
  // EvictionConfig (whose watermarks are intentionally not env-tunable).
  // Unset: the layout's band, see EffectiveWatermarks().
  std::optional<double> high_watermark;
  std::optional<double> low_watermark;

  // The SSD watermarks in force.  A watermark that is not set takes the
  // layout's default.  The segment log frees disk a whole segment at a time and
  // needs the wide 0.9/0.7 band.  The offset_allocator layout (file backend
  // only, the SPDK backends ignore layout_mode) frees each key's allocation at
  // once and runs at 0.99/0.97.  Validate() rejects a band with low >= high.
  std::pair<double, double> EffectiveWatermarks() const {
    const bool per_key = layout_mode == UMBPSsdLayoutMode::OffsetAllocator && ssd_backend == "file";
    return {high_watermark.value_or(per_key ? 0.99 : 0.9),
            low_watermark.value_or(per_key ? 0.97 : 0.7)};
  }

  // SSD backend selection. "file" uses the segmented-log SSDTier; "spdk" /
  // "spdk_proxy" use the SPDK NVMe path (direct SpdkSsdTier for one process, or
  // SpdkProxyTier when sharing the device across processes).  Kept here (rather
  // than at UMBPConfig top level) so PeerSsdManager and any direct SSDTier user
  // select the backend from the same config.
  std::string ssd_backend = "file";       // "file", "spdk" or "spdk_proxy"
  std::string spdk_bdev_name;             // e.g. "Malloc0" or "NVMe0n1"
  std::string spdk_reactor_mask = "0x1";  // CPU core mask for SPDK reactors
  int spdk_mem_size_mb = 256;             // DPDK hugepage limit (MB)
  std::string spdk_nvme_pci_addr;         // PCI BDF, e.g. "0000:47:00.0"
  std::string spdk_nvme_ctrl_name = "NVMe0";
  int spdk_io_workers = 4;  // Internal I/O worker threads for SpdkSsdTier batch ops

  // SPDK Proxy configuration
  std::string spdk_proxy_shm_name = "/umbp_spdk_proxy";
  uint32_t spdk_proxy_tenant_id = 0;
  size_t spdk_proxy_tenant_quota_bytes = 0;
  uint32_t spdk_proxy_max_channels = 8;
  size_t spdk_proxy_data_per_channel_mb = 32;  // MB of SHM data region per channel
  std::string spdk_proxy_bin;                  // Path to spdk_proxy binary (empty = search PATH)
  int spdk_proxy_startup_timeout_ms = 30000;   // Max ms to wait for proxy READY
  bool spdk_proxy_auto_start = true;
  int spdk_proxy_idle_exit_timeout_ms = 30000;
  bool spdk_proxy_allow_borrow = false;
  size_t spdk_proxy_reserved_shared_bytes = 0;

  // Focused validation for the SSD tier alone (used by SSDTier, which depends
  // on UMBPSsdConfig rather than the whole UMBPConfig).  UMBPConfig::Validate()
  // remains the global validator.
  bool Validate(std::string* error_message = nullptr) const {
    // capacity_bytes == 0 is legal when SSD is not in use; only enforce sizing
    // when the tier is actually enabled (mirrors UMBPConfig::Validate's
    // `if (ssd.enabled)` gate).
    if (!enabled) return true;
    if (ssd_backend != "file" && ssd_backend != "spdk" && ssd_backend != "spdk_proxy") {
      if (error_message) *error_message = "ssd.ssd_backend must be one of: file, spdk, spdk_proxy";
      return false;
    }
    if (capacity_bytes == 0) {
      if (error_message) *error_message = "ssd.capacity_bytes must be > 0";
      return false;
    }
    if (segment_size_bytes == 0) {
      if (error_message) *error_message = "ssd.segment_size_bytes must be > 0";
      return false;
    }
    // Records are padded to segment::kRecordAlign (4096), so a segment whose
    // size is not a multiple of it would leave the append cursor unaligned at
    // the roll-over and break direct I/O on the next segment.
    if (segment_size_bytes % 4096 != 0) {
      if (error_message) *error_message = "ssd.segment_size_bytes must be a multiple of 4096";
      return false;
    }
    // Watermarks must satisfy 0 < low < high <= 1.  Fail fast on a misconfigured
    // value rather than silently clamping (a clamp would hide the config error).
    const auto [high, low] = EffectiveWatermarks();
    if (!(high > 0.0 && high <= 1.0 && low > 0.0 && low < high)) {
      if (error_message)
        *error_message =
            "ssd watermarks must satisfy 0 < low_watermark < high_watermark <= 1, got high=" +
            std::to_string(high) + " low=" + std::to_string(low) +
            ".  A watermark that is not set takes the layout default: 0.99/0.97 for "
            "offset_allocator, else 0.9/0.7.";
      return false;
    }
    return true;
  }
};

struct UMBPEvictionConfig {
  std::string policy = "lru";
  size_t candidate_window = 16;
  bool auto_promote_on_read = true;
};

struct UMBPCopyPipelineConfig {
  bool async_enabled = true;
  size_t queue_depth = 4096;
  size_t worker_threads = 2;
  size_t batch_max_ops = 128;
};

// Master-control-plane client parameters.  Shared between user-facing
// UMBPDistributedConfig and the internal PoolClientConfig/MasterClient.
struct UMBPMasterClientConfig {
  std::string master_address;  // e.g. "master-host:50051"
  std::string node_id;         // unique node identifier
  std::string node_address;    // this node's reachable address for peers
  bool auto_heartbeat = true;  // start heartbeat thread on Init
  // Opaque key=value strings forwarded to master on RegisterClient and
  // attached to all metrics emitted for this node.  e.g. "sgl_role=prefill".
  std::vector<std::string> tags;
};

// Which MORI-IO backends carry bytes between nodes.
enum class UMBPTransferMode : int {
  kRdma = 0,          // RDMA only: the default, and unchanged
  kAuto = 1,          // RDMA, plus the UALink fabric for every pair it can reach
  kFabricStrict = 2,  // UALink fabric only; needs no RDMA device
};

// UMBP_TRANSFER_MODE = rdma | auto | fabric_strict.
inline UMBPTransferMode TransferModeFromEnvironment() {
  const char* value = std::getenv("UMBP_TRANSFER_MODE");
  const std::string text = value ? value : "rdma";
  if (text == "rdma") return UMBPTransferMode::kRdma;
  if (text == "auto") return UMBPTransferMode::kAuto;
  if (text == "fabric_strict") return UMBPTransferMode::kFabricStrict;
  throw std::invalid_argument("UMBP_TRANSFER_MODE must be rdma, auto or fabric_strict");
}

// IO-engine endpoint and transport parameters.
struct UMBPIoEngineConfig {
  std::string host;   // RDMA engine hostname (formerly UMBPDistributedConfig::io_engine_host)
  uint16_t port = 0;  // RDMA engine port; 0 = OS-assigned ephemeral port (formerly io_engine_port)

  UMBPTransferMode mode = TransferModeFromEnvironment();
  // The compiled src/io/kernels/fabric_copy.hip the fabric backend launches.
  // Required by fabric_strict; without it `auto` stays on RDMA.
  std::string fabric_kernel_path = [] {
    const char* value = std::getenv("UMBP_FABRIC_KERNEL_PATH");
    return value ? std::string(value) : std::string{};
  }();
  // Registered host memory (DRAM tier buffers, scratch arenas, registered
  // caller buffers) may stand as the local end of a fabric copy through the
  // address a local GPU sees it at. Host memory is never exported, so the
  // other end is still exportable HBM. UMBP_FABRIC_HOST_ENDPOINTS=0 turns it off.
  bool fabric_host_endpoints = [] {
    const char* value = std::getenv("UMBP_FABRIC_HOST_ENDPOINTS");
    return value == nullptr || std::string(value) != "0";
  }();
  // The GPU whose copy kernel serves host endpoints (UMBP_FABRIC_HOST_DEVICE).
  int fabric_host_device = [] {
    const char* value = std::getenv("UMBP_FABRIC_HOST_DEVICE");
    return value && *value ? std::atoi(value) : 0;
  }();
  // More than one GPU to serve host endpoints (UMBP_FABRIC_HOST_DEVICES, a
  // comma-separated list of ordinals such as 0,1,2,3). A copy then runs on the
  // listed GPU the other end's device ordinal maps to, so the copies for the
  // GPUs of another tray are spread over this tray's instead of all landing
  // on one. Empty (the default): fabric_host_device alone.
  std::vector<int> fabric_host_devices = [] {
    std::vector<int> devices;
    const char* value = std::getenv("UMBP_FABRIC_HOST_DEVICES");
    if (value == nullptr) return devices;
    for (const char* at = value; *at != '\0';) {
      char* end = nullptr;
      const long device = std::strtol(at, &end, 10);
      if (end == at) break;
      if (device >= 0) devices.push_back(static_cast<int>(device));
      at = *end == ',' ? end + 1 : end;
      if (*end != ',' && *end != '\0') break;
    }
    return devices;
  }();
  // Exportable HBM a node keeps on each of its GPUs to read another node's
  // host-resident tiers through (UMBP_FABRIC_READ_STAGE_MB; FabricReadStage).
  // The owner pushes whole objects into it and this node's GPU scatters them,
  // instead of the owner writing every small piece across the fabric. 0, the
  // default: off. fabric_strict only.
  uint64_t fabric_read_stage_bytes = [] {
    const char* value = std::getenv("UMBP_FABRIC_READ_STAGE_MB");
    return value && *value ? std::strtoull(value, nullptr, 10) << 20 : 0ULL;
  }();
  // Windows each buffer is cut into: how many pushes and scatters may run at
  // once for one GPU (UMBP_FABRIC_READ_STAGE_WINDOWS).
  uint32_t fabric_read_stage_windows = [] {
    const char* value = std::getenv("UMBP_FABRIC_READ_STAGE_WINDOWS");
    return value && *value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 4u;
  }();
  // The owner's GPUs that push for one GPU of this node, when the owner has
  // several for host memory (UMBP_FABRIC_READ_STAGE_PUSHERS).
  uint32_t fabric_read_stage_pushers = [] {
    const char* value = std::getenv("UMBP_FABRIC_READ_STAGE_PUSHERS");
    return value && *value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 1u;
  }();
  // Scatter with the SDMA batch copy (UMBP_HBM_COPY_HSA must be on) instead of
  // the gather kernel: slower, and takes no compute units
  // (UMBP_FABRIC_READ_STAGE_SCATTER=sdma).
  bool fabric_read_stage_sdma = [] {
    const char* value = std::getenv("UMBP_FABRIC_READ_STAGE_SCATTER");
    return value != nullptr && std::string(value) == "sdma";
  }();
};

// Admission policy for re-caching remotely-fetched blocks locally.
enum class CacheRemoteAdmission : int {
  SIZE = 0,    // admit if block size <= admission_max_block_bytes AND DRAM has room
  NEVER = 1,   // never re-cache (equivalent to cache_remote_fetches = false)
  ALWAYS = 2,  // always attempt re-cache (skip size gate)
};

// The allocator checks available capacity separately.
inline bool ShouldAdmitReCache(bool cache_remote_fetches, CacheRemoteAdmission policy,
                               size_t admission_max_block_bytes, size_t size) {
  if (!cache_remote_fetches) return false;
  if (size == 0) return false;
  if (policy == CacheRemoteAdmission::NEVER) return false;
  if (policy == CacheRemoteAdmission::SIZE) {
    if (admission_max_block_bytes > 0 && size > admission_max_block_bytes) return false;
  }
  return true;  // ALWAYS, or SIZE within cap
}

// What a remote RANGED read may spend on leaving a local copy behind, so the
// next read of the key is served by this node instead of the peer.  A copy
// always costs local capacity; the modes differ in what else they pay.
//
//   kNone             keep nothing, at the cost of pulling the key again on
//                     every read: concurrent whole reads of one key each pull
//                     it, so a TP-replicated key is pulled up to tp_size times.
//   kWholeOnly        keep a copy only when the read itself brought the whole
//                     object, i.e. its ranges tile the object in order from
//                     byte 0.  The bytes are already here, so nothing more
//                     crosses the wire; the copy still takes capacity.
//   kWholeAndPartial  also pull the whole object in the background after a read
//                     that took only part of it -- up to one more copy of it on
//                     the wire -- gated by cache_remote_admission /
//                     admission_max_block_bytes.
//
// Which reads are whole is a property of the caller: vLLM's connector reads a
// block's every layer at once, sglang's layer-wise reader one layer group at a
// time.  So for vLLM whole_only and whole_and_partial coincide, and for sglang
// whole_only and none do.
enum class CacheRemoteRangeFetches : int {
  kNone = 0,
  kWholeOnly = 1,
  kWholeAndPartial = 2,
};

inline const char* CacheRemoteRangeFetchesName(CacheRemoteRangeFetches mode) {
  switch (mode) {
    case CacheRemoteRangeFetches::kNone:
      return "none";
    case CacheRemoteRangeFetches::kWholeOnly:
      return "whole_only";
    case CacheRemoteRangeFetches::kWholeAndPartial:
      return "whole_and_partial";
  }
  return "unknown";
}

// Accepts the names CacheRemoteRangeFetchesName returns, in any case.
inline bool ParseCacheRemoteRangeFetches(std::string value, CacheRemoteRangeFetches* out) {
  for (char& ch : value) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  for (CacheRemoteRangeFetches mode :
       {CacheRemoteRangeFetches::kNone, CacheRemoteRangeFetches::kWholeOnly,
        CacheRemoteRangeFetches::kWholeAndPartial}) {
    if (value == CacheRemoteRangeFetchesName(mode)) {
      *out = mode;
      return true;
    }
  }
  return false;
}

// The mode a node runs with: `cache_remote_range_fetches`, lowered to kWholeOnly by the
// deprecated `ranged_locality_prefetch = false` that predates it.
inline CacheRemoteRangeFetches EffectiveCacheRemoteRangeFetches(
    CacheRemoteRangeFetches cache_remote_range_fetches, bool ranged_locality_prefetch) {
  if (!ranged_locality_prefetch &&
      cache_remote_range_fetches == CacheRemoteRangeFetches::kWholeAndPartial) {
    return CacheRemoteRangeFetches::kWholeOnly;
  }
  return cache_remote_range_fetches;
}

// User-facing HBM-tier knobs for distributed mode. Unlike dram/ssd, HBM has
// no local (non-distributed) mode, so it lives only here rather than on the
// top-level UMBPConfig. Mirrors HbmOwnershipConfig's shape (device +
// buffer_sizes) deliberately: hipMalloc has no hugepage/NUMA/prefault
// dimension the way host memory does, so there is nothing else to expose.
// No `enabled` flag: UMBPDistributedConfig::medium is the single selector,
// and these knobs are read only when it names HBM.
struct UMBPHbmConfig {
  int device = 0;               // GPU ordinal the pool is allocated on
  uint64_t capacity_bytes = 0;  // single-buffer pool size
};

// The legacy selector serves one medium unless a backend policy configures peer-local tiering.
enum class UMBPMedium {
  DRAM,  // host memory (default; the pre-selector behaviour)
  HBM,   // device memory on UMBPHbmConfig::device
  SSD,   // local NVMe/file storage, staged through registered host memory
};

// User-facing distributed configuration. Set UMBPConfig::distributed to enable
// distributed mode. Internally translated to PoolClientConfig by DistributedClient.
struct UMBPDistributedConfig {
  UMBPMasterClientConfig master_config;
  UMBPIoEngineConfig io_engine;

  size_t staging_buffer_size = 64ULL * 1024 * 1024;  // 64 MB

  // Registered host arena used by ranged multi-buffer I/O. Remote objects are
  // fetched into disjoint slices here before being installed into the local
  // medium; ranged puts routed to another node assemble their scattered ranges
  // into a matching arena. Purely a remote-path resource — ranged I/O served by
  // this node's own medium never touches it.
  //
  // This sizes EACH of the two arenas UMBP allocates: a separate GET arena and
  // PUT arena, each under its own mutex, so a remote ranged get and a remote
  // ranged put run concurrently instead of serializing on one lock. Each must
  // hold at least one whole object.
  //
  // Zero skips arena allocation while still allowing directly transferable registered ranges on
  // strict fabric.
  size_t ranged_scratch_size = 0;

  // Back both ranged scratch arenas with hugetlbfs pages.  Each arena is one
  // NIC memory region, so hugepages cut its translation entries, which NICs
  // cap per region.  Falls back to 4 KiB pages when no hugetlb pages are free.
  bool ranged_scratch_use_hugepages = false;
  size_t ranged_scratch_hugepage_size = 2ULL * 1024 * 1024;  // 2 MiB

  // Lay each ranged scratch arena out by NUMA node: its bytes split evenly over
  // the nodes that have GPUs, each part bound to its node and cut into shards,
  // one per GPU unless UMBP_DISTRIBUTED_RANGED_SCRATCH_SHARDS sets the arena's
  // total, so a remote ranged call stages on its GPU's node.  For a client that
  // many GPUs share, as the standalone server's is; an in-process client serves
  // one GPU and keeps one arena.
  bool ranged_scratch_numa_layout = false;

  // SSD staging arena in pages (env UMBP_DISTRIBUTED_SSD_STAGING_BUFFER_SLOTS);
  // 0 = 4 GiB capped at the SSD tier.
  int ssd_staging_buffer_slots = 0;

  // Back the SSD staging arena with hugetlbfs pages.  Every byte the SSD
  // backend moves crosses that arena twice (device <-> arena, arena <-> wire),
  // so its TLB behaviour sits on the critical path in a way an ordinary
  // buffer's does not.  Falls back to 4 KiB pages when no hugetlb pages are
  // free — a node must still come up.
  bool ssd_staging_use_hugepages = false;
  size_t ssd_staging_hugepage_size = 2ULL * 1024 * 1024;  // 2 MiB

  uint16_t peer_service_port = 0;  // gRPC peer service port

  // Start the peer service on a gRPC-selected port instead of a caller-supplied
  // one. See PoolClientConfig::auto_peer_service_port.
  bool auto_peer_service_port = false;

  // Re-cache what a remote NON-ranged BatchGet fetched, by copying it out of the
  // caller's destination buffer.  Ranged reads never use this path; their
  // local copies are cache_remote_range_fetches's.
  bool cache_remote_fetches = true;

  // Local copies of remote ranged reads; see CacheRemoteRangeFetches.  The default keeps
  // every copy the ranged path has always kept.
  CacheRemoteRangeFetches cache_remote_range_fetches = CacheRemoteRangeFetches::kWholeAndPartial;

  // Deprecated: false lowers cache_remote_range_fetches from whole_and_partial to whole_only, which
  // is all it ever switched off (the background pull after a partial read).  Kept so a config
  // written before cache_remote_range_fetches keeps its meaning.
  bool ranged_locality_prefetch = true;

  // One remote pull per key per node at a time.  Concurrent whole-object ranged
  // reads of the same remote key (every TP rank of an engine reading one
  // TP-replicated object through a node-shared server) otherwise each pull it
  // over RDMA and each commit it, and all but the first commit are thrown away.
  // With this on, the first read pulls and commits; the others wait for that
  // commit (up to remote_single_flight_wait_ms) and read the local copy, or
  // pull it themselves if it did not land.  Under cache_remote_range_fetches = none nothing
  // is committed, so there is nothing to wait for and every read pulls.
  bool remote_single_flight = true;
  uint32_t remote_single_flight_wait_ms = 30000;

  // Ask this node's own media before asking the master.
  // With this on, BatchGet and BatchExists resolve locally first and contact
  // the master ONLY for the keys this node missed; a fully-local batch issues
  // no RPC at all.  A local hit is conclusive (the backends own the bytes), so
  // this cannot invent a hit; a local MISS is not conclusive — another node may
  // hold the key — which is why the misses still go to the master.
  //
  // The cost is on multi-node deployments: local and remote reads stop
  // overlapping (the local half is served before the routing RPC is issued
  // rather than inside its in-flight window), and a batch whose keys are mostly
  // remote pays a local resolve that mostly misses.  Set false to restore
  // route-first ordering.
  //
  // One visible consequence: on a node that holds the key, Exists() now answers
  // as soon as the put commits, rather than a heartbeat publication interval
  // later once the master's index has it.  That is a more current answer about
  // the key, but it means Exists() on the HOLDER is no longer a barrier for
  // "the rest of the cluster can route to this".  Poll the node that will
  // actually read it -- which has to go to the master -- when that is what is
  // being waited for.
  bool local_first = true;

  // Applies to enabled whole-object re-caching and background pulls after partial reads.
  CacheRemoteAdmission cache_remote_admission = CacheRemoteAdmission::SIZE;

  // Maximum block size (bytes) eligible for local re-cache under SIZE policy.
  // 0 means unlimited (no size gate). Default 16 MB.
  size_t admission_max_block_bytes = 16ULL * 1024 * 1024;

  // DRAM held by BatchPrefetch copies of local SSD-resident keys; past it the
  // oldest copies are dropped. Pulls from peers are ordinary residents. 0 turns
  // prefetch off.
  size_t prefetch_budget_bytes = 16ULL << 30;

  // Page size of this node's paged medium.  Forwarded to
  // PoolClientConfig::dram_page_size by DistributedClient unmodified.  (Named
  // for DRAM because the wire field is; it applies to whichever medium this
  // node serves.)  0 = PoolClient's default, 2 MiB.  Set to an explicit byte
  // count to override.
  uint64_t dram_page_size = 0;

  // Which medium the legacy distributed data plane serves. Ignored when
  // backend_policy_path is set. Defaults to DRAM, so existing deployments are
  // bit-identical.
  //
  // The selected medium's sizing knobs come from the config it names:
  //   DRAM -> UMBPConfig::dram   (capacity, hugepages, NUMA, prefault)
  //   HBM  -> distributed.hbm    (device, capacity)
  //   SSD  -> UMBPConfig::ssd    (storage_dir, capacity, layout, io, backend)
  // The other two are ignored rather than validated, so a config that carries
  // all three (a common deployment template) selects by this field alone.
  UMBPMedium medium = UMBPMedium::DRAM;

  UMBPHbmConfig hbm;

  // Optional JSON backend/tier policy. When set, it replaces the legacy
  // single-medium ownership settings with named heterogeneous backends,
  // weighted logical tiers, and peer-local offload rules. Appended for
  // aggregate-init compatibility.
  std::string backend_policy_path;

  // Optional production PUT/GET trace. Payload bytes are regenerated during
  // replay, so production traces should disable payload validation.
  std::string workload_trace_path;
  uint32_t workload_trace_client_id = 0;
  uint64_t workload_trace_seed = 0;

  // Where a MASTERLESS node publishes its metrics; see
  // PoolClientConfig::metric_sink, which this is lowered into verbatim.
  // Caller-owned, must outlive the client, null disables. Ignored when
  // master_config.master_address is set.
  MetricSink* metric_sink = nullptr;
};

// User-facing same-host standalone-process configuration.  Set
// UMBPConfig::standalone_process to make CreateUMBPClient construct a
// StandaloneProcessClient that talks to an umbp_standalone_server over UDS.
struct UMBPStandaloneProcessConfig {
  std::string address;             // e.g. unix:///run/umbp/standalone/node0.grpc.sock
  bool auto_start = false;         // opt-in fork+exec convenience path
  int startup_timeout_ms = 30000;  // readiness wait bound for auto_start
  // Deadline on Exists/BatchExists/BatchExistsConsecutive. A lookup that gets
  // no answer within it reports a miss. 0 waits for ever.
  int lookup_timeout_ms = 0;

  // Optional distributed identity for external-KV reports routed through a
  // distributed-backed standalone server. Empty means external-KV identity is
  // not requested for this worker.
  std::string worker_node_id;
  std::string worker_node_address;
  std::vector<std::string> tags;
};

struct UMBPSimConfig {
  bool enabled = false;
  std::string profile_path;
  std::string trace_path;  // Optional JSONL output; empty uses the UMBP INFO logger.
};

struct KvBlockMetadata {
  int64_t hash = 0;
  std::optional<int64_t> parent;
  uint32_t block_size = 0;  // Token count.
  // Every physical object needed for each FULL=1/SWA=2/MAMBA=4 component.
  std::map<uint32_t, std::vector<std::string>> component_keys;
};

// Keep canonical metadata alive from registration until its write completes.
using KvMetadataPin = std::shared_ptr<const KvBlockMetadata>;

struct KvIndexerConfig {
  std::string endpoint, dram_pool_id;
  uint32_t timeout_ms = 2000;
  // Called before each write with its physical keys; empty means no blocks to track.
  std::function<std::vector<KvBlockMetadata>(const std::vector<std::string>&)> metadata_provider;
  uint32_t repair_interval_ms = 30000;
};

struct UMBPConfig {
  // The UMBP_* environment supplies the defaults, so a caller that builds a
  // config and assigns only some fields (vLLM's UMBPStoreConnector) still gets
  // the rest, sim mode included, from the environment.  Assignments win.
  UMBPConfig() { LoadEnvironment(); }

  UMBPDramConfig dram;
  UMBPSsdConfig ssd;
  // Unset disables Indexer reporting; configure once per storage owner.
  std::optional<KvIndexerConfig> kv_indexer;

  // Accepted and ignored.  `role` selected the shared-SSD leader/follower
  // behaviour of the local storage manager, and `eviction` / `copy_pipeline`
  // tuned its eviction and its asynchronous DRAM->SSD copy; that manager is
  // gone and nothing acts on the three any more (Validate still range-checks
  // copy_pipeline).  They stay only because the SGLang connector still
  // assigns them from Python, and nothing fills them from the environment.
  // Delete them, with their types and bindings, once it stops.
  UMBPEvictionConfig eviction;
  UMBPCopyPipelineConfig copy_pipeline;
  UMBPRole role = UMBPRole::Standalone;

  // A distributed configuration selects the in-process client and only a configured master enables
  // heartbeats.
  std::optional<UMBPDistributedConfig> distributed;

  // Optional same-host standalone-process mode.  Mutually exclusive with
  // distributed: this mode uses one local server process and shm fd handoff,
  // not the cross-node master/RDMA path.
  std::optional<UMBPStandaloneProcessConfig> standalone_process;

  // Storage settings shared by embedded, distributed, and auto-started servers.
  // Unset values preserve the existing deployment-specific defaults.
  std::string backend_policy_path;
  std::optional<uint64_t> page_size;
  UMBPSimConfig sim;

  bool ValidateStorageConfig(std::string* error_message = nullptr) const {
    if (sim.enabled && sim.profile_path.empty() &&
        (!standalone_process.has_value() || standalone_process->auto_start)) {
      if (error_message) *error_message = "sim backend requires profile_path";
      return false;
    }
    if (page_size.has_value() && *page_size == 0) {
      if (error_message) *error_message = "page_size must be > 0 when supplied";
      return false;
    }
    if (distributed.has_value()) {
      const auto& d = *distributed;
      if (!backend_policy_path.empty() && !d.backend_policy_path.empty() &&
          backend_policy_path != d.backend_policy_path) {
        if (error_message)
          *error_message = "backend_policy_path conflicts with distributed.backend_policy_path";
        return false;
      }
      if (page_size.has_value() && d.dram_page_size != 0 && *page_size != d.dram_page_size) {
        if (error_message) *error_message = "page_size conflicts with distributed.dram_page_size";
        return false;
      }
    }
    if (standalone_process.has_value() && !standalone_process->auto_start &&
        (!backend_policy_path.empty() || page_size.has_value())) {
      if (error_message)
        *error_message =
            "standalone storage settings require auto_start; configure an existing "
            "server separately";
      return false;
    }
    return true;
  }

  bool Validate(std::string* error_message = nullptr) const {
    if (!ValidateStorageConfig(error_message)) return false;
    if (dram.capacity_bytes == 0) {
      if (error_message) *error_message = "dram.capacity_bytes must be > 0";
      return false;
    }
    if (ssd.enabled) {
      if (ssd.capacity_bytes == 0) {
        if (error_message) *error_message = "ssd.capacity_bytes must be > 0";
        return false;
      }
      if (ssd.segment_size_bytes == 0) {
        if (error_message) *error_message = "ssd.segment_size_bytes must be > 0";
        return false;
      }
    }
    if (dram.use_hugepages && dram.hugepage_size != 0 &&
        (dram.hugepage_size & (dram.hugepage_size - 1)) != 0) {
      if (error_message) *error_message = "dram.hugepage_size must be a power of two";
      return false;
    }
    if (copy_pipeline.queue_depth == 0) {
      if (error_message) *error_message = "copy_pipeline.queue_depth must be > 0";
      return false;
    }
    if (copy_pipeline.worker_threads == 0) {
      if (error_message) *error_message = "copy_pipeline.worker_threads must be > 0";
      return false;
    }
    if (copy_pipeline.batch_max_ops == 0) {
      if (error_message) *error_message = "copy_pipeline.batch_max_ops must be > 0";
      return false;
    }
    if (ssd.spdk_proxy_max_channels == 0) {
      if (error_message) *error_message = "ssd.spdk_proxy_max_channels must be > 0";
      return false;
    }
    if (distributed.has_value()) {
      const auto& d = distributed.value();
      // master_address MAY be empty.  That is the single-node deployment: the
      // client keeps its whole data plane -- backends, transfer engine, peer
      // service -- and simply never consults a master.  Every read already
      // resolves locally first (see local_first), and on one node a local miss
      // is the final answer, so there is nothing a master could add.  Setting
      // the address later is what turns the same process into a cluster member.
      if (d.master_config.node_id.empty()) {
        if (error_message) *error_message = "distributed.master_config.node_id must not be empty";
        return false;
      }
      if (d.master_config.node_address.empty()) {
        if (error_message)
          *error_message = "distributed.master_config.node_address must not be empty";
        return false;
      }
      // Only the selected medium's sizing is checked: a node that serves HBM
      // still carries a defaulted dram/ssd block it never allocates from.
      if (backend_policy_path.empty() && d.backend_policy_path.empty() &&
          d.medium == UMBPMedium::HBM && d.hbm.capacity_bytes == 0) {
        if (error_message)
          *error_message =
              "distributed.hbm.capacity_bytes must be > 0 when distributed.medium is HBM";
        return false;
      }
      // Not ssd.Validate(): that returns early on ssd.enabled == false, and
      // selecting SSD here IS the opt-in (DistributedClient enables the tier
      // from `medium`, so an unset ssd.enabled must not skip the sizing check).
      if (backend_policy_path.empty() && d.backend_policy_path.empty() &&
          d.medium == UMBPMedium::SSD) {
        if (ssd.capacity_bytes == 0) {
          if (error_message)
            *error_message = "ssd.capacity_bytes must be > 0 when distributed.medium is SSD";
          return false;
        }
        if (ssd.segment_size_bytes == 0) {
          if (error_message)
            *error_message = "ssd.segment_size_bytes must be > 0 when distributed.medium is SSD";
          return false;
        }
      }
    }
    if (distributed.has_value() && standalone_process.has_value()) {
      if (error_message)
        *error_message = "distributed and standalone_process are mutually exclusive";
      return false;
    }
    if (standalone_process.has_value()) {
      const auto& sp = standalone_process.value();
      if (sp.address.empty()) {
        if (error_message) *error_message = "standalone_process.address must not be empty";
        return false;
      }
      if (sp.startup_timeout_ms <= 0) {
        if (error_message) *error_message = "standalone_process.startup_timeout_ms must be > 0";
        return false;
      }
      if (sp.lookup_timeout_ms < 0) {
        if (error_message) *error_message = "standalone_process.lookup_timeout_ms must be >= 0";
        return false;
      }
    }
    return true;
  }

  // Same as UMBPConfig(); kept for existing callers.
  static UMBPConfig FromEnvironment() { return UMBPConfig(); }

 private:
  void LoadEnvironment() {
    UMBPConfig& cfg = *this;
    auto getenv_str = [](const char* name, const std::string& def) -> std::string {
      const char* v = std::getenv(name);
      return v ? v : def;
    };
    auto getenv_size = [](const char* name, size_t def) -> size_t {
      const char* v = std::getenv(name);
      return v ? static_cast<size_t>(std::stoull(v)) : def;
    };
    auto getenv_int = [](const char* name, int def) -> int {
      const char* v = std::getenv(name);
      return v ? std::atoi(v) : def;
    };
    auto getenv_double = [](const char* name, double def) -> double {
      const char* v = std::getenv(name);
      return v ? std::atof(v) : def;
    };

    cfg.sim.enabled = getenv_int("UMBP_SIM_ENABLE", 0) != 0;
    cfg.sim.profile_path = getenv_str("UMBP_SIM_PROFILE", "");
    cfg.sim.trace_path = getenv_str("UMBP_SIM_TRACE", "");

    cfg.dram.capacity_bytes = getenv_size("UMBP_DRAM_CAPACITY", cfg.dram.capacity_bytes);
    cfg.ssd.enabled = getenv_int("UMBP_SSD_ENABLED", cfg.ssd.enabled ? 1 : 0) != 0;
    cfg.ssd.storage_dir = getenv_str("UMBP_SSD_DIR", cfg.ssd.storage_dir);
    cfg.ssd.capacity_bytes = getenv_size("UMBP_SSD_CAPACITY", cfg.ssd.capacity_bytes);
    cfg.ssd.segment_size_bytes = getenv_size("UMBP_SSD_SEGMENT_SIZE", cfg.ssd.segment_size_bytes);
    {
      // Empty keeps the configured layout.  Any other value is an error, so a
      // typo cannot run the wrong layout.
      const std::string layout = getenv_str("UMBP_SSD_LAYOUT", "");
      if (layout == "segmented_log" || layout == "SEGMENTED_LOG") {
        cfg.ssd.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
      } else if (layout == "offset_allocator" || layout == "OFFSET_ALLOCATOR") {
        cfg.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
      } else if (!layout.empty()) {
        throw std::invalid_argument("UMBP_SSD_LAYOUT=" + layout +
                                    ": use 'segmented_log' or 'offset_allocator'");
      }
    }
    cfg.ssd.prefix_once = getenv_int("UMBP_SSD_PREFIX_ONCE", cfg.ssd.prefix_once ? 1 : 0) != 0;
    cfg.ssd.shard_io_threads = getenv_int("UMBP_SSD_SHARD_IO_THREADS", cfg.ssd.shard_io_threads);
    cfg.ssd.tier_io_threads = getenv_int("UMBP_SSD_TIER_IO_THREADS", cfg.ssd.tier_io_threads);
    cfg.ssd.io.read_rings = getenv_size("UMBP_SSD_READ_RINGS", cfg.ssd.io.read_rings);
    cfg.ssd.direct_io = getenv_int("UMBP_SSD_DIRECT_IO", cfg.ssd.direct_io ? 1 : 0) != 0;
    cfg.ssd.single_flight_reads =
        getenv_int("UMBP_SSD_SINGLE_FLIGHT", cfg.ssd.single_flight_reads ? 1 : 0) != 0;
    cfg.ssd.verify_crc = getenv_int("UMBP_SSD_VERIFY_CRC", cfg.ssd.verify_crc ? 1 : 0) != 0;
    // Durability of the SSD cache tier.  "strict" (default) fdatasync()s every
    // batch write; "relaxed" leaves the data in the page cache and lets the
    // kernel flush it.  Relaxed is safe for a pure cache — the bytes are
    // re-fetchable, and the distributed peer discards leftover segments at
    // startup anyway (see PeerSsdManager::DiscardLeftoverOnStartup) — so the
    // flush buys nothing there while costing a large share of write time.
    {
      const std::string durability =
          getenv_str("UMBP_SSD_DURABILITY",
                     cfg.ssd.durability.mode == UMBPDurabilityMode::Relaxed ? "relaxed" : "strict");
      if (durability == "relaxed" || durability == "RELAXED") {
        cfg.ssd.durability.mode = UMBPDurabilityMode::Relaxed;
      } else if (durability == "strict" || durability == "STRICT") {
        cfg.ssd.durability.mode = UMBPDurabilityMode::Strict;
      }
      // Any other value leaves the configured mode untouched; Validate() does
      // not police this field, so silently keeping the default beats guessing.
    }
    cfg.dram.high_watermark = getenv_double("UMBP_DRAM_HIGH_WM", cfg.dram.high_watermark);
    cfg.dram.low_watermark = getenv_double("UMBP_DRAM_LOW_WM", cfg.dram.low_watermark);
    // Unset, the band follows ssd.layout_mode (UMBPSsdConfig::EffectiveWatermarks).
    if (const char* v = std::getenv("UMBP_SSD_HIGH_WM")) cfg.ssd.high_watermark = std::atof(v);
    if (const char* v = std::getenv("UMBP_SSD_LOW_WM")) cfg.ssd.low_watermark = std::atof(v);
    cfg.dram.use_hugepages =
        getenv_int("UMBP_DRAM_USE_HUGEPAGES", cfg.dram.use_hugepages ? 1 : 0) != 0;
    cfg.dram.hugepage_size = getenv_size("UMBP_DRAM_HUGEPAGE_SIZE", cfg.dram.hugepage_size);
    cfg.dram.max_mr_bytes = getenv_size("UMBP_DRAM_MAX_MR_BYTES", cfg.dram.max_mr_bytes);
    // Blank counts as unset, like -1: launch scripts often export VAR=${X:-}.
    if (const char* nodes = std::getenv("UMBP_DRAM_NUMA_NODE");
        nodes != nullptr && std::string(nodes).find_first_not_of(" \t\r\n") != std::string::npos) {
      cfg.dram.numa_nodes = ParseNumaNodes(nodes);
    }
    cfg.dram.numa_strict = getenv_int("UMBP_DRAM_NUMA_STRICT", 0) != 0;
    cfg.dram.prefault_threads = getenv_int("UMBP_DRAM_PREFAULT_THREADS", 0);
    if (cfg.dram.prefault_threads < 0 || cfg.dram.prefault_threads > 16) {
      throw std::invalid_argument("UMBP_DRAM_PREFAULT_THREADS must be between 0 and 16");
    }
    cfg.dram.prefault = getenv_int("UMBP_DRAM_PREFAULT", cfg.dram.prefault ? 1 : 0) != 0;

    cfg.ssd.ssd_backend = getenv_str("UMBP_SSD_BACKEND", cfg.ssd.ssd_backend);
    if (cfg.ssd.ssd_backend == "file" && !std::getenv("UMBP_SSD_BACKEND") &&
        std::getenv("UMBP_SPDK_NVME_PCI")) {
      cfg.ssd.ssd_backend = "spdk";
    }
    cfg.ssd.spdk_bdev_name = getenv_str("UMBP_SPDK_BDEV", cfg.ssd.spdk_bdev_name);
    cfg.ssd.spdk_reactor_mask = getenv_str("UMBP_SPDK_REACTOR_MASK", cfg.ssd.spdk_reactor_mask);
    cfg.ssd.spdk_mem_size_mb = getenv_int("UMBP_SPDK_MEM_MB", cfg.ssd.spdk_mem_size_mb);
    cfg.ssd.spdk_nvme_pci_addr = getenv_str("UMBP_SPDK_NVME_PCI", cfg.ssd.spdk_nvme_pci_addr);
    cfg.ssd.spdk_nvme_ctrl_name = getenv_str("UMBP_SPDK_NVME_CTRL", cfg.ssd.spdk_nvme_ctrl_name);
    cfg.ssd.spdk_io_workers = getenv_int("UMBP_SPDK_IO_WORKERS", cfg.ssd.spdk_io_workers);

    cfg.ssd.spdk_proxy_shm_name = getenv_str("UMBP_SPDK_PROXY_SHM", cfg.ssd.spdk_proxy_shm_name);
    cfg.ssd.spdk_proxy_tenant_id = static_cast<uint32_t>(
        getenv_int("UMBP_SPDK_PROXY_TENANT_ID", static_cast<int>(cfg.ssd.spdk_proxy_tenant_id)));
    cfg.ssd.spdk_proxy_tenant_quota_bytes =
        getenv_size("UMBP_SPDK_PROXY_TENANT_QUOTA_BYTES", cfg.ssd.spdk_proxy_tenant_quota_bytes);

    const char* max_channels_env = std::getenv("UMBP_SPDK_PROXY_MAX_CHANNELS");
    if (!max_channels_env) max_channels_env = std::getenv("UMBP_SPDK_PROXY_MAX_RANKS");
    if (max_channels_env) {
      cfg.ssd.spdk_proxy_max_channels = static_cast<uint32_t>(std::atoi(max_channels_env));
    }

    const char* data_mb_env = std::getenv("UMBP_SPDK_PROXY_DATA_PER_CHANNEL_MB");
    if (!data_mb_env) data_mb_env = std::getenv("UMBP_SPDK_PROXY_DATA_MB");
    if (data_mb_env) {
      cfg.ssd.spdk_proxy_data_per_channel_mb = static_cast<size_t>(std::stoull(data_mb_env));
    }

    cfg.ssd.spdk_proxy_bin = getenv_str("UMBP_SPDK_PROXY_BIN", cfg.ssd.spdk_proxy_bin);
    cfg.ssd.spdk_proxy_startup_timeout_ms =
        getenv_int("UMBP_SPDK_PROXY_TIMEOUT_MS", cfg.ssd.spdk_proxy_startup_timeout_ms);
    cfg.ssd.spdk_proxy_auto_start =
        getenv_int("UMBP_SPDK_PROXY_AUTO_START", cfg.ssd.spdk_proxy_auto_start ? 1 : 0) != 0;
    cfg.ssd.spdk_proxy_idle_exit_timeout_ms =
        getenv_int("UMBP_SPDK_PROXY_IDLE_EXIT_TIMEOUT_MS", cfg.ssd.spdk_proxy_idle_exit_timeout_ms);
    cfg.ssd.spdk_proxy_allow_borrow =
        getenv_int("UMBP_SPDK_PROXY_ALLOW_BORROW", cfg.ssd.spdk_proxy_allow_borrow ? 1 : 0) != 0;
    cfg.ssd.spdk_proxy_reserved_shared_bytes = getenv_size(
        "UMBP_SPDK_PROXY_RESERVED_SHARED_BYTES", cfg.ssd.spdk_proxy_reserved_shared_bytes);
  }
};

}  // namespace mori::umbp
