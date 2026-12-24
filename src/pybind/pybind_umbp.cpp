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
#include <hip/hip_runtime_api.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <sstream>
#include <stdexcept>

#include "src/pybind/mori.hpp"
#include "umbp/common/config.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/distributed_client.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/types.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/umbp_client.h"

namespace py = pybind11;

namespace mori {
using namespace umbp;

namespace {

// Copies fragment i from src_ptrs[i] to dst_ptrs[i] (sizes[i] bytes) on SDMA engines and
// blocks until all have landed.
std::string HbmBatchCopyPy(int src_device, int dst_device, const std::vector<uint64_t>& src_ptrs,
                           const std::vector<uint64_t>& dst_ptrs,
                           const std::vector<uint64_t>& sizes, const std::vector<int>& relays,
                           bool skip_busy) {
  if (src_ptrs.size() != dst_ptrs.size() || src_ptrs.size() != sizes.size()) {
    throw std::invalid_argument("src_ptrs, dst_ptrs and sizes must have the same length");
  }
  if (!HsaBatchCopyAvailable()) {
    throw std::runtime_error(
        "HSA batch copy is not available: ROCr has no batch copy, or HSA_SDMA_LINEAR_B2B="
        "sdma_linear_b2b_value() was not in the environment before the first HIP call, "
        "or an earlier batch failed");
  }
  HsaCopyList list;
  for (size_t i = 0; i < sizes.size(); ++i) {
    list.Add(reinterpret_cast<const void*>(src_ptrs[i]), reinterpret_cast<void*>(dst_ptrs[i]),
             sizes[i]);
  }
  std::string error;
  HsaCopyStatus status;
  {
    py::gil_scoped_release release;
    status = HsaBatchCopy(src_device, dst_device, list, &error, relays, skip_busy);
  }
  switch (status) {
    case HsaCopyStatus::kDone:
      return "done";
    case HsaCopyStatus::kNotTaken:
      return "not_taken";
    case HsaCopyStatus::kFailed:
      break;
  }
  throw std::runtime_error("HSA batch copy failed (a copy may still be in flight): " + error);
}

// Peer access both ways between every two of `devices`, which HsaBatchCopy needs for the
// source, the destination and each relay.  Already enabled is not an error.
void HbmEnablePeerAccess(const std::vector<int>& devices) {
  int current = 0;
  if (hipGetDevice(&current) != hipSuccess) throw std::runtime_error("hipGetDevice failed");
  for (int a : devices) {
    if (hipSetDevice(a) != hipSuccess) {
      (void)hipSetDevice(current);
      throw std::runtime_error("hipSetDevice(" + std::to_string(a) + ") failed");
    }
    for (int b : devices) {
      if (a == b) continue;
      const hipError_t e = hipDeviceEnablePeerAccess(b, 0);
      if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
        (void)hipSetDevice(current);
        throw std::runtime_error("hipDeviceEnablePeerAccess " + std::to_string(a) + " -> " +
                                 std::to_string(b) + ": " + hipGetErrorString(e));
      }
      (void)hipGetLastError();
    }
  }
  (void)hipSetDevice(current);
}

// UMBP's HBM copy on SDMA engines (HsaBatchCopy) between GPUs, with optional relay GPUs.
// Not HbmCopyEngine itself: the caller names the relays, and every batch goes to SDMA.
struct HbmCopyPy {};

void RegisterUmbpHbmCopy(py::module_& m) {
  py::class_<HbmCopyPy>(m, "UMBPHbmCopy",
                        "UMBP HBM copy between GPUs on SDMA engines (HsaBatchCopy), with "
                        "optional relay GPUs")
      .def_static("sdma_linear_b2b_value", &HsaSdmaLinearB2bValue,
                  "The HSA_SDMA_LINEAR_B2B value this host needs. Reads KFD topology only, "
                  "so a launcher can call it before the first HIP call to set the variable.")
      .def_static("available", &HsaBatchCopyAvailable,
                  "Whether batch copies can run in this process (ROCr API, "
                  "HSA_SDMA_LINEAR_B2B, HSA agents, no earlier failure)")
      .def_static("batch_copy", &HbmBatchCopyPy, py::arg("src_device"), py::arg("dst_device"),
                  py::arg("src_ptrs"), py::arg("dst_ptrs"), py::arg("sizes"),
                  py::arg("relays") = std::vector<int>{}, py::arg("skip_busy") = false,
                  "Copy fragments src_device -> dst_device (HIP ordinals) on SDMA engines and "
                  "wait; with relays, each engine gets about the same number of bytes. Returns "
                  "'done', or 'not_taken' when nothing was copied; raises on failure. Releases "
                  "the GIL.")
      .def_static("enable_peer_access", &HbmEnablePeerAccess, py::arg("devices"))
      .def_static("copy_count", &HsaBatchCopyCount, "Batches completed so far")
      .def_static("relay_count", &HsaBatchRelayCount,
                  "Batches that went through at least one relay so far");
}

}  // namespace

void RegisterMoriUmbp(py::module_& m) {
  RegisterUmbpHbmCopy(m);

  py::enum_<HostBufferBacking>(m, "UMBPHostBufferBacking")
      .value("Anonymous", HostBufferBacking::kAnonymous)
      .value("AnonymousHugetlb", HostBufferBacking::kAnonymousHugetlb)
      .value("AnonymousShm", HostBufferBacking::kAnonymousShm)
      .value("AnonymousShmHugetlb", HostBufferBacking::kAnonymousShmHugetlb)
      .export_values();

  py::class_<HostBufferHandle>(m, "UMBPHostBufferHandle")
      .def(py::init<>())
      .def_property_readonly(
          "ptr",
          [](const HostBufferHandle& handle) { return reinterpret_cast<uintptr_t>(handle.ptr); })
      .def_readonly("requested_size", &HostBufferHandle::requested_size)
      .def_readonly("mapped_size", &HostBufferHandle::mapped_size)
      .def_readonly("actual_backing", &HostBufferHandle::actual_backing)
      .def_readonly("actual_alignment", &HostBufferHandle::actual_alignment)
      .def("__bool__", &HostBufferHandle::valid)
      .def("__repr__", [](const HostBufferHandle& handle) {
        std::ostringstream oss;
        oss << "<UMBPHostBufferHandle ptr=0x" << std::hex << reinterpret_cast<uintptr_t>(handle.ptr)
            << std::dec << " requested_size=" << handle.requested_size
            << " mapped_size=" << handle.mapped_size << ">";
        return oss.str();
      });

  py::class_<HostMemAllocator>(m, "UMBPHostMemAllocator")
      .def(py::init<>())
      .def(
          "alloc",
          [](HostMemAllocator& self, size_t size, HostBufferBacking backing, size_t hugepage_size,
             int numa_node, bool prefault) {
            HostBufferOptions opts;
            opts.backing = backing;
            opts.hugepage_size = hugepage_size;
            opts.numa_node = numa_node;
            opts.prefault = prefault;
            return self.Alloc(size, opts);
          },
          py::arg("size"), py::arg("backing") = HostBufferBacking::kAnonymous,
          py::arg("hugepage_size") = size_t{2ULL * 1024 * 1024}, py::arg("numa_node") = -1,
          py::arg("prefault") = true, py::call_guard<py::gil_scoped_release>())
      .def(
          "free", [](HostMemAllocator& self, HostBufferHandle& handle) { self.Free(handle); },
          py::arg("handle"), py::call_guard<py::gil_scoped_release>());

  py::enum_<TierType>(m, "UMBPTierType")
      .value("Unknown", TierType::UNKNOWN)
      .value("HBM", TierType::HBM)
      .value("DRAM", TierType::DRAM)
      .value("SSD", TierType::SSD)
      .export_values();

  py::class_<IUMBPClient::ExternalKvMatch>(m, "UMBPExternalKvMatch")
      .def(py::init<>())
      .def_readwrite("node_id", &IUMBPClient::ExternalKvMatch::node_id)
      .def_readwrite("peer_address", &IUMBPClient::ExternalKvMatch::peer_address)
      .def_readwrite("hashes_by_tier", &IUMBPClient::ExternalKvMatch::hashes_by_tier)
      .def("matched_hash_count", &IUMBPClient::ExternalKvMatch::MatchedHashCount)
      .def("__repr__", [](const IUMBPClient::ExternalKvMatch& m) {
        return "<UMBPExternalKvMatch node_id='" + m.node_id +
               "' matched=" + std::to_string(m.MatchedHashCount()) + ">";
      });

  py::class_<ExternalKvHitCountEntry>(m, "UMBPExternalKvHitCountEntry")
      .def(py::init<>())
      .def_readwrite("hash", &ExternalKvHitCountEntry::hash)
      .def_readwrite("hit_count_total", &ExternalKvHitCountEntry::hit_count_total)
      .def("__repr__", [](const ExternalKvHitCountEntry& e) {
        return "<UMBPExternalKvHitCountEntry hash='" + e.hash +
               "' hit_count_total=" + std::to_string(e.hit_count_total) + ">";
      });

  py::enum_<UMBPRole>(m, "UMBPRole")
      .value("Standalone", UMBPRole::Standalone)
      .value("SharedSSDLeader", UMBPRole::SharedSSDLeader)
      .value("SharedSSDFollower", UMBPRole::SharedSSDFollower)
      .export_values();

  py::enum_<UMBPDeploymentMode>(m, "UMBPDeploymentMode")
      .value("Local", UMBPDeploymentMode::Local)
      .value("StandaloneProcess", UMBPDeploymentMode::StandaloneProcess)
      .value("Distributed", UMBPDeploymentMode::Distributed)
      .export_values();

  py::enum_<UMBPSsdLayoutMode>(m, "UMBPSsdLayoutMode")
      .value("SegmentedLog", UMBPSsdLayoutMode::SegmentedLog)
      .export_values();

  py::enum_<UMBPIoBackend>(m, "UMBPIoBackend")
      .value("Posix", UMBPIoBackend::Posix)
      .value("IoUring", UMBPIoBackend::IoUring)
      .export_values();

  py::enum_<UMBPDurabilityMode>(m, "UMBPDurabilityMode")
      .value("Strict", UMBPDurabilityMode::Strict)
      .value("Relaxed", UMBPDurabilityMode::Relaxed)
      .export_values();

  py::class_<UMBPDramConfig>(m, "UMBPDramConfig")
      .def(py::init<>())
      .def_readwrite("capacity_bytes", &UMBPDramConfig::capacity_bytes)
      .def_readwrite("use_shared_memory", &UMBPDramConfig::use_shared_memory)
      .def_readwrite("shm_name", &UMBPDramConfig::shm_name)
      .def_readwrite("high_watermark", &UMBPDramConfig::high_watermark)
      .def_readwrite("low_watermark", &UMBPDramConfig::low_watermark)
      .def_readwrite("use_hugepages", &UMBPDramConfig::use_hugepages)
      .def_readwrite("hugepage_size", &UMBPDramConfig::hugepage_size)
      .def_property(
          "numa_nodes", [](const UMBPDramConfig& cfg) { return cfg.numa_nodes; },
          [](UMBPDramConfig& cfg, std::vector<int> nodes) {
            cfg.numa_nodes = NormalizeNumaNodes(std::move(nodes));
          })
      .def_property(
          "numa_node",
          [](const UMBPDramConfig& cfg) {
            return cfg.numa_nodes.empty() ? -1 : cfg.numa_nodes.front();
          },
          [](UMBPDramConfig& cfg, int node) { cfg.numa_nodes = NormalizeNumaNodes({node}); },
          "Deprecated: use numa_nodes. Setting this property replaces the node list.")
      .def_readwrite("numa_strict", &UMBPDramConfig::numa_strict)
      .def_readwrite("prefault_threads", &UMBPDramConfig::prefault_threads)
      .def_readwrite("max_mr_bytes", &UMBPDramConfig::max_mr_bytes)
      .def_readwrite("prefault", &UMBPDramConfig::prefault);

  py::class_<UMBPIoConfig>(m, "UMBPIoConfig")
      .def(py::init<>())
      .def_readwrite("backend", &UMBPIoConfig::backend)
      .def_readwrite("queue_depth", &UMBPIoConfig::queue_depth);

  py::class_<UMBPDurabilityConfig>(m, "UMBPDurabilityConfig")
      .def(py::init<>())
      .def_readwrite("mode", &UMBPDurabilityConfig::mode);

  py::class_<UMBPSsdConfig>(m, "UMBPSsdConfig")
      .def(py::init<>())
      .def_readwrite("enabled", &UMBPSsdConfig::enabled)
      .def_readwrite("storage_dir", &UMBPSsdConfig::storage_dir)
      .def_readwrite("capacity_bytes", &UMBPSsdConfig::capacity_bytes)
      .def_readwrite("layout_mode", &UMBPSsdConfig::layout_mode)
      .def_readwrite("segment_size_bytes", &UMBPSsdConfig::segment_size_bytes)
      // Multi-drive: storage_dir accepts a comma-separated list (one per drive);
      // shard_io_threads=0 means one worker per drive.
      .def_readwrite("shard_io_threads", &UMBPSsdConfig::shard_io_threads)
      .def_readwrite("tier_io_threads", &UMBPSsdConfig::tier_io_threads)
      .def_readwrite("direct_io", &UMBPSsdConfig::direct_io)
      .def_readwrite("verify_crc", &UMBPSsdConfig::verify_crc)
      .def_readwrite("single_flight_reads", &UMBPSsdConfig::single_flight_reads)
      .def_readwrite("high_watermark", &UMBPSsdConfig::high_watermark)
      .def_readwrite("low_watermark", &UMBPSsdConfig::low_watermark)
      .def_readwrite("io", &UMBPSsdConfig::io)
      .def_readwrite("durability", &UMBPSsdConfig::durability)
      .def_readwrite("ssd_backend", &UMBPSsdConfig::ssd_backend)
      .def_readwrite("spdk_bdev_name", &UMBPSsdConfig::spdk_bdev_name)
      .def_readwrite("spdk_reactor_mask", &UMBPSsdConfig::spdk_reactor_mask)
      .def_readwrite("spdk_mem_size_mb", &UMBPSsdConfig::spdk_mem_size_mb)
      .def_readwrite("spdk_nvme_pci_addr", &UMBPSsdConfig::spdk_nvme_pci_addr)
      .def_readwrite("spdk_nvme_ctrl_name", &UMBPSsdConfig::spdk_nvme_ctrl_name)
      .def_readwrite("spdk_io_workers", &UMBPSsdConfig::spdk_io_workers)
      .def_readwrite("spdk_proxy_shm_name", &UMBPSsdConfig::spdk_proxy_shm_name)
      .def_readwrite("spdk_proxy_bin", &UMBPSsdConfig::spdk_proxy_bin)
      .def_readwrite("spdk_proxy_tenant_id", &UMBPSsdConfig::spdk_proxy_tenant_id)
      .def_readwrite("spdk_proxy_tenant_quota_bytes", &UMBPSsdConfig::spdk_proxy_tenant_quota_bytes)
      .def_readwrite("spdk_proxy_max_channels", &UMBPSsdConfig::spdk_proxy_max_channels)
      .def_readwrite("spdk_proxy_data_per_channel_mb",
                     &UMBPSsdConfig::spdk_proxy_data_per_channel_mb)
      .def_readwrite("spdk_proxy_startup_timeout_ms", &UMBPSsdConfig::spdk_proxy_startup_timeout_ms)
      .def_readwrite("spdk_proxy_auto_start", &UMBPSsdConfig::spdk_proxy_auto_start)
      .def_readwrite("spdk_proxy_idle_exit_timeout_ms",
                     &UMBPSsdConfig::spdk_proxy_idle_exit_timeout_ms)
      .def_readwrite("spdk_proxy_allow_borrow", &UMBPSsdConfig::spdk_proxy_allow_borrow)
      .def_readwrite("spdk_proxy_reserved_shared_bytes",
                     &UMBPSsdConfig::spdk_proxy_reserved_shared_bytes);

  py::class_<UMBPEvictionConfig>(m, "UMBPEvictionConfig")
      .def(py::init<>())
      .def_readwrite("policy", &UMBPEvictionConfig::policy)
      .def_readwrite("candidate_window", &UMBPEvictionConfig::candidate_window)
      .def_readwrite("auto_promote_on_read", &UMBPEvictionConfig::auto_promote_on_read);

  py::class_<UMBPCopyPipelineConfig>(m, "UMBPCopyPipelineConfig")
      .def(py::init<>())
      .def_readwrite("async_enabled", &UMBPCopyPipelineConfig::async_enabled)
      .def_readwrite("queue_depth", &UMBPCopyPipelineConfig::queue_depth)
      .def_readwrite("worker_threads", &UMBPCopyPipelineConfig::worker_threads)
      .def_readwrite("batch_max_ops", &UMBPCopyPipelineConfig::batch_max_ops);

  py::class_<UMBPMasterClientConfig>(m, "UMBPMasterClientConfig")
      .def(py::init<>())
      .def_readwrite("master_address", &UMBPMasterClientConfig::master_address)
      .def_readwrite("node_id", &UMBPMasterClientConfig::node_id)
      .def_readwrite("node_address", &UMBPMasterClientConfig::node_address)
      .def_readwrite("auto_heartbeat", &UMBPMasterClientConfig::auto_heartbeat)
      .def_readwrite("tags", &UMBPMasterClientConfig::tags);

  py::class_<UMBPIoEngineConfig>(m, "UMBPIoEngineConfig")
      .def(py::init<>())
      .def_readwrite("host", &UMBPIoEngineConfig::host)
      .def_readwrite("port", &UMBPIoEngineConfig::port);

  py::enum_<CacheRemoteAdmission>(m, "CacheRemoteAdmission")
      .value("SIZE", CacheRemoteAdmission::SIZE)
      .value("NEVER", CacheRemoteAdmission::NEVER)
      .value("ALWAYS", CacheRemoteAdmission::ALWAYS);

  py::enum_<CacheRemoteRangeFetches>(m, "UMBPCacheRemoteRangeFetches")
      .value("NONE", CacheRemoteRangeFetches::kNone)
      .value("WHOLE_ONLY", CacheRemoteRangeFetches::kWholeOnly)
      .value("WHOLE_AND_PARTIAL", CacheRemoteRangeFetches::kWholeAndPartial);

  py::enum_<UMBPMedium>(m, "UMBPMedium")
      .value("DRAM", UMBPMedium::DRAM)
      .value("HBM", UMBPMedium::HBM)
      .value("SSD", UMBPMedium::SSD);

  py::class_<UMBPHbmConfig>(m, "UMBPHbmConfig")
      .def(py::init<>())
      .def_readwrite("device", &UMBPHbmConfig::device)
      .def_readwrite("capacity_bytes", &UMBPHbmConfig::capacity_bytes);

  py::class_<UMBPDistributedConfig>(m, "UMBPDistributedConfig")
      .def(py::init<>())
      .def_readwrite("master_config", &UMBPDistributedConfig::master_config)
      .def_readwrite("io_engine", &UMBPDistributedConfig::io_engine)
      .def_readwrite("staging_buffer_size", &UMBPDistributedConfig::staging_buffer_size)
      .def_readwrite("ranged_scratch_size", &UMBPDistributedConfig::ranged_scratch_size)
      .def_readwrite("ranged_scratch_use_hugepages",
                     &UMBPDistributedConfig::ranged_scratch_use_hugepages)
      .def_readwrite("ranged_scratch_hugepage_size",
                     &UMBPDistributedConfig::ranged_scratch_hugepage_size)
      .def_readwrite("ssd_staging_buffer_slots", &UMBPDistributedConfig::ssd_staging_buffer_slots)
      .def_readwrite("ssd_staging_use_hugepages", &UMBPDistributedConfig::ssd_staging_use_hugepages)
      .def_readwrite("ssd_staging_hugepage_size", &UMBPDistributedConfig::ssd_staging_hugepage_size)
      .def_readwrite("peer_service_port", &UMBPDistributedConfig::peer_service_port)
      .def_readwrite("cache_remote_fetches", &UMBPDistributedConfig::cache_remote_fetches)
      .def_readwrite("cache_remote_range_fetches",
                     &UMBPDistributedConfig::cache_remote_range_fetches)
      .def_readwrite("ranged_locality_prefetch", &UMBPDistributedConfig::ranged_locality_prefetch)
      .def_readwrite("remote_single_flight", &UMBPDistributedConfig::remote_single_flight)
      .def_readwrite("remote_single_flight_wait_ms",
                     &UMBPDistributedConfig::remote_single_flight_wait_ms)
      .def_readwrite("local_first", &UMBPDistributedConfig::local_first)
      .def_readwrite("cache_remote_admission", &UMBPDistributedConfig::cache_remote_admission)
      .def_readwrite("admission_max_block_bytes", &UMBPDistributedConfig::admission_max_block_bytes)
      .def_readwrite("dram_page_size", &UMBPDistributedConfig::dram_page_size)
      .def_readwrite("backend_policy_path", &UMBPDistributedConfig::backend_policy_path)
      .def_readwrite("workload_trace_path", &UMBPDistributedConfig::workload_trace_path)
      .def_readwrite("workload_trace_client_id", &UMBPDistributedConfig::workload_trace_client_id)
      .def_readwrite("workload_trace_seed", &UMBPDistributedConfig::workload_trace_seed)
      .def_readwrite("medium", &UMBPDistributedConfig::medium)
      .def_readwrite("hbm", &UMBPDistributedConfig::hbm);

  py::class_<UMBPStandaloneProcessConfig>(m, "UMBPStandaloneProcessConfig")
      .def(py::init<>())
      .def_readwrite("address", &UMBPStandaloneProcessConfig::address)
      .def_readwrite("auto_start", &UMBPStandaloneProcessConfig::auto_start)
      .def_readwrite("startup_timeout_ms", &UMBPStandaloneProcessConfig::startup_timeout_ms)
      .def_readwrite("lookup_timeout_ms", &UMBPStandaloneProcessConfig::lookup_timeout_ms)
      .def_readwrite("worker_node_id", &UMBPStandaloneProcessConfig::worker_node_id)
      .def_readwrite("worker_node_address", &UMBPStandaloneProcessConfig::worker_node_address)
      .def_readwrite("tags", &UMBPStandaloneProcessConfig::tags);

  py::class_<UMBPSimConfig>(m, "UMBPSimConfig")
      .def(py::init<>())
      .def_readwrite("enabled", &UMBPSimConfig::enabled)
      .def_readwrite("profile_path", &UMBPSimConfig::profile_path)
      .def_readwrite("trace_path", &UMBPSimConfig::trace_path);

  py::class_<KvIndexerConfig>(m, "KvIndexerConfig")
      .def(py::init([](const std::string& endpoint, const std::string& pool_id,
                       py::function provider, uint32_t timeout, uint32_t repair_interval) {
             // A bound method must not keep its owner (and that owner's client) alive.
             if (py::hasattr(provider, "__self__") && py::hasattr(provider, "__func__")) {
               auto weak = py::module_::import("weakref").attr("WeakMethod")(provider);
               provider = py::cpp_function([weak](const std::vector<std::string>& keys) {
                 auto method = weak();
                 if (method.is_none())
                   throw std::runtime_error("metadata provider owner was released");
                 return method(keys).cast<std::vector<KvBlockMetadata>>();
               });
             }
             return KvIndexerConfig{endpoint, pool_id, timeout,
                                    provider.cast<decltype(KvIndexerConfig::metadata_provider)>(),
                                    repair_interval};
           }),
           py::arg("endpoint"), py::arg("dram_pool_id"), py::arg("metadata_provider").none(false),
           py::arg("timeout_ms") = 2000, py::arg("repair_interval_ms") = 30000);
  py::class_<KvBlockMetadata>(m, "KvBlockMetadata")
      .def(py::init([](int64_t hash, std::optional<int64_t> parent, uint32_t size,
                       const std::map<uint32_t, std::vector<std::string>>& keys) {
             return KvBlockMetadata{hash, parent, size, keys};
           }),
           py::arg("hash"), py::arg("parent_hash"), py::arg("block_size"),
           py::arg("component_keys"));

  py::class_<UMBPConfig>(m, "UMBPConfig")
      .def(py::init<>())
      .def_static("from_environment", &UMBPConfig::FromEnvironment)
      .def_readwrite("sim", &UMBPConfig::sim)
      .def_readwrite("dram", &UMBPConfig::dram)
      .def_readwrite("ssd", &UMBPConfig::ssd)
      .def_readwrite("eviction", &UMBPConfig::eviction)
      .def_readwrite("copy_pipeline", &UMBPConfig::copy_pipeline)
      .def_readwrite("kv_indexer", &UMBPConfig::kv_indexer)
      .def_readwrite("role", &UMBPConfig::role)
      .def_readwrite("distributed", &UMBPConfig::distributed)
      .def_readwrite("standalone_process", &UMBPConfig::standalone_process)
      .def_readwrite("backend_policy_path", &UMBPConfig::backend_policy_path)
      .def_readwrite("page_size", &UMBPConfig::page_size);

  py::class_<IUMBPClient, std::unique_ptr<IUMBPClient>>(m, "UMBPClient")
      // Not `py::arg("config") = UMBPConfig{}`: that default would snapshot the
      // environment once, at import time.
      .def(py::init([]() { return CreateUMBPClient(UMBPConfig{}); }))
      .def(py::init([](const UMBPConfig& cfg) { return CreateUMBPClient(cfg); }), py::arg("config"))
      // All I/O-path methods release the GIL: they block on RDMA, SSD, or gRPC
      // Python metadata providers reacquire it through pybind11/functional.h.
      .def("put_from_ptr", &IUMBPClient::Put, py::arg("key"), py::arg("src"), py::arg("size"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_into_ptr", &IUMBPClient::Get, py::arg("key"), py::arg("dst"), py::arg("size"),
           py::call_guard<py::gil_scoped_release>())
      .def("exists", &IUMBPClient::Exists, py::arg("key"), py::call_guard<py::gil_scoped_release>())
      .def("batch_put_from_ptr", &IUMBPClient::BatchPut, py::arg("keys"), py::arg("ptrs"),
           py::arg("sizes"), py::call_guard<py::gil_scoped_release>())
      .def("batch_put_from_ptr_with_depth", &IUMBPClient::BatchPutWithDepth, py::arg("keys"),
           py::arg("ptrs"), py::arg("sizes"), py::arg("depths"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_get_into_ptr", &IUMBPClient::BatchGet, py::arg("keys"), py::arg("ptrs"),
           py::arg("sizes"), py::call_guard<py::gil_scoped_release>())
      .def("batch_get_ranges_into_ptr", &IUMBPClient::BatchGetRanges, py::arg("keys"),
           py::arg("ptrs"), py::arg("sizes"), py::arg("src_offsets"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_put_ranges_from_ptr", &IUMBPClient::BatchPutRanges, py::arg("keys"),
           py::arg("object_sizes"), py::arg("ptrs"), py::arg("sizes"), py::arg("dst_offsets"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_exists", &IUMBPClient::BatchExists, py::arg("keys"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_exists_consecutive", &IUMBPClient::BatchExistsConsecutive, py::arg("keys"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_prefetch", &IUMBPClient::BatchPrefetch, py::arg("keys"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_touch", &IUMBPClient::BatchTouch, py::arg("keys"),
           py::call_guard<py::gil_scoped_release>())
      .def("batch_remove", &IUMBPClient::BatchRemove, py::arg("keys"),
           py::call_guard<py::gil_scoped_release>())
      .def("clear", &IUMBPClient::Clear, py::call_guard<py::gil_scoped_release>())
      .def("flush", &IUMBPClient::Flush, py::call_guard<py::gil_scoped_release>())
      .def("is_distributed", &IUMBPClient::IsDistributed)           // pure getter, no I/O
      .def("get_deployment_mode", &IUMBPClient::GetDeploymentMode)  // pure getter, no I/O
      .def("get_backend_mode", &IUMBPClient::GetBackendMode)        // pure getter, no I/O
      .def("supports_ranged_io", &IUMBPClient::SupportsRangedIO)    // pure getter, no I/O
      // Bound to the pinned form on purpose.  MemoryRegistration selects
      // whether a region is pinned for RDMA or merely recorded for local
      // copies, and that is decided by the deployment -- the standalone server
      // picks it from its inner backend mode.  A caller reaching this binding
      // is registering its own buffers and always wants them pinned, so the
      // knob is kept off the Python surface rather than offered and ignored.
      .def(
          "register_memory",
          [](IUMBPClient& self, uintptr_t ptr, size_t size, mori::io::MemoryLocationType loc,
             int device) { return self.RegisterMemory(ptr, size, loc, device); },
          py::arg("ptr"), py::arg("size"), py::arg("loc") = mori::io::MemoryLocationType::CPU,
          py::arg("device") = -1, py::call_guard<py::gil_scoped_release>())
      .def("deregister_memory", &IUMBPClient::DeregisterMemory, py::arg("ptr"),
           py::call_guard<py::gil_scoped_release>())
      .def("report_external_kv_blocks", &IUMBPClient::ReportExternalKvBlocks, py::arg("hashes"),
           py::arg("tier"), py::call_guard<py::gil_scoped_release>())
      .def("revoke_external_kv_blocks", &IUMBPClient::RevokeExternalKvBlocks, py::arg("hashes"),
           py::arg("tier"), py::call_guard<py::gil_scoped_release>())
      .def("revoke_all_external_kv_blocks_at_tier", &IUMBPClient::RevokeAllExternalKvBlocksAtTier,
           py::arg("tier"), py::call_guard<py::gil_scoped_release>())
      .def("match_external_kv", &IUMBPClient::MatchExternalKv, py::arg("hashes"),
           py::arg("count_as_hit") = false, py::call_guard<py::gil_scoped_release>())
      .def("get_external_kv_hit_counts", &IUMBPClient::GetExternalKvHitCounts, py::arg("hashes"),
           py::call_guard<py::gil_scoped_release>());

  // UMBPMasterClient is a read-only query client for the UMBP master.
  // It is intended solely for information lookup (e.g. matching external KV
  // blocks) and does not register with the master, send heartbeats, or mutate
  // any master state.
  py::class_<MasterClient::ExternalKvNodeMatch>(m, "UMBPExternalKvNodeMatch")
      .def(py::init<>())
      .def_readwrite("node_id", &MasterClient::ExternalKvNodeMatch::node_id)
      .def_readwrite("peer_address", &MasterClient::ExternalKvNodeMatch::peer_address)
      .def_readwrite("hashes_by_tier", &MasterClient::ExternalKvNodeMatch::hashes_by_tier)
      .def("matched_hash_count", &MasterClient::ExternalKvNodeMatch::MatchedHashCount)
      .def("__repr__", [](const MasterClient::ExternalKvNodeMatch& m) {
        return "<UMBPExternalKvNodeMatch node_id='" + m.node_id +
               "' matched=" + std::to_string(m.MatchedHashCount()) + ">";
      });

  py::class_<MasterClient>(m, "UMBPMasterClient")
      .def(py::init([](const std::string& master_address, const std::string& node_id,
                       const std::string& node_address) {
             UMBPMasterClientConfig cfg;
             cfg.master_address = master_address;
             cfg.node_id = node_id;
             cfg.node_address = node_address;
             cfg.auto_heartbeat = false;
             return std::make_unique<MasterClient>(cfg);
           }),
           py::arg("master_address"), py::arg("node_id") = std::string{},
           py::arg("node_address") = std::string{})
      .def(
          "register_self",
          [](MasterClient& self,
             const std::map<TierType, std::pair<uint64_t, uint64_t>>& tier_capacities) {
            std::map<TierType, TierCapacity> caps;
            for (const auto& [tier, total_avail] : tier_capacities) {
              caps[tier] = {total_avail.first, total_avail.second};
            }
            auto status = self.RegisterSelf(caps);
            if (!status.ok())
              throw std::runtime_error("RegisterSelf failed: " + status.error_message());
          },
          py::arg("tier_capacities") = std::map<TierType, std::pair<uint64_t, uint64_t>>{},
          py::call_guard<py::gil_scoped_release>())
      .def(
          "unregister_self",
          [](MasterClient& self) {
            auto status = self.UnregisterSelf();
            if (!status.ok())
              throw std::runtime_error("UnregisterSelf failed: " + status.error_message());
          },
          py::call_guard<py::gil_scoped_release>())
      .def("is_registered", &MasterClient::IsRegistered)  // pure getter, no I/O
      .def(
          "report_external_kv_blocks",
          [](MasterClient& self, const std::string& node_id, const std::vector<std::string>& hashes,
             TierType tier) {
            auto status = self.ReportExternalKvBlocks(node_id, hashes, tier);
            if (!status.ok())
              throw std::runtime_error("ReportExternalKvBlocks failed: " + status.error_message());
          },
          py::arg("node_id"), py::arg("hashes"), py::arg("tier"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "revoke_external_kv_blocks",
          [](MasterClient& self, const std::string& node_id, const std::vector<std::string>& hashes,
             TierType tier) {
            auto status = self.RevokeExternalKvBlocks(node_id, hashes, tier);
            if (!status.ok())
              throw std::runtime_error("RevokeExternalKvBlocks failed: " + status.error_message());
          },
          py::arg("node_id"), py::arg("hashes"), py::arg("tier"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "revoke_all_external_kv_blocks_at_tier",
          [](MasterClient& self, const std::string& node_id, TierType tier) {
            auto status = self.RevokeAllExternalKvBlocksAtTier(node_id, tier);
            if (!status.ok())
              throw std::runtime_error("RevokeAllExternalKvBlocksAtTier failed: " +
                                       status.error_message());
          },
          py::arg("node_id"), py::arg("tier"), py::call_guard<py::gil_scoped_release>())
      .def(
          "match_external_kv",
          [](MasterClient& self, const std::vector<std::string>& hashes, bool count_as_hit) {
            std::vector<MasterClient::ExternalKvNodeMatch> matches;
            auto status = self.MatchExternalKv(hashes, &matches, count_as_hit);
            if (!status.ok())
              throw std::runtime_error("MatchExternalKv failed: " + status.error_message());
            return matches;
          },
          py::arg("hashes"), py::arg("count_as_hit") = false,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "get_external_kv_hit_counts",
          [](MasterClient& self, const std::vector<std::string>& hashes) {
            std::vector<MasterClient::ExternalKvHitCountEntry> entries;
            auto status = self.GetExternalKvHitCounts(hashes, &entries);
            if (!status.ok())
              throw std::runtime_error("GetExternalKvHitCounts failed: " + status.error_message());
            return entries;
          },
          py::arg("hashes"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace mori
