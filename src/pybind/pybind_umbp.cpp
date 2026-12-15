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
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <sstream>

#include "src/pybind/mori.hpp"
#include "umbp/common/config.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/distributed_client.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/types.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/sim/pool_replay.h"
#include "umbp/umbp_client.h"

namespace py = pybind11;

namespace mori {
using namespace umbp;

namespace {

// The class of a batch put as Python gives it.  A pool named without tags is
// tag 0 for every key, the single put's default: an empty list would fit no
// batch (KeyClasses::Fits), and every key of the put would fail to store.
KeyClasses ClassesOf(const std::string& pool, const std::vector<uint32_t>& tags,
                     const std::vector<uint64_t>& labels) {
  if (!pool.empty() && tags.empty()) return KeyClasses{pool, {0}, labels};
  return KeyClasses{pool, tags, labels};
}

// A PoolReplay argument that is one number for every key, or a list of them.
template <typename T>
std::vector<T> OneOrEach(const py::object& value) {
  if (py::isinstance<py::int_>(value)) return {value.cast<T>()};
  return value.cast<std::vector<T>>();
}

// One tier of a PoolReplay: {"name", "medium", "bytes"} and optionally "high", "low".
PoolReplay::Tier ReplayTierOf(const py::dict& fields) {
  PoolReplay::Tier tier;
  for (const auto& [name, value] : fields) {
    const std::string field = py::cast<std::string>(name);
    if (field == "name") {
      tier.name = py::cast<std::string>(value);
    } else if (field == "medium") {
      std::string medium = py::cast<std::string>(value);
      std::transform(medium.begin(), medium.end(), medium.begin(),
                     [](unsigned char c) { return std::tolower(c); });
      tier.medium = medium == "dram"  ? TierType::DRAM
                    : medium == "hbm" ? TierType::HBM
                    : medium == "ssd" ? TierType::SSD
                                      : TierType::UNKNOWN;
      if (tier.medium == TierType::UNKNOWN) {
        throw py::value_error("PoolReplay: medium '" + medium + "' is not dram, hbm or ssd");
      }
    } else if (field == "bytes") {
      tier.bytes = py::cast<uint64_t>(value);
    } else if (field == "high") {
      tier.high_watermark = py::cast<double>(value);
    } else if (field == "low") {
      tier.low_watermark = py::cast<double>(value);
    } else {
      throw py::value_error("PoolReplay: tier field '" + field +
                            "' is not name, medium, bytes, high or low");
    }
  }
  return tier;
}

}  // namespace

void RegisterMoriUmbp(py::module_& m) {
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
      // The puts take the keys' class (doc/pool-rules.md) as `pool` and `tags`:
      // one tag per key, or a single tag for all.  Left out, the keys have none;
      // a pool named without tags is tag 0 for every key, as the single put's
      // default is.
      // `labels` (`label` of the single put): one 64-bit name per key or none, given
      // back by list_pool_objects().
      .def(
          "put_from_ptr",
          [](IUMBPClient& client, const std::string& key, uintptr_t src, size_t size,
             const std::string& pool, uint32_t tag, uint64_t label) {
            return client.Put(key, src, size, KeyClasses{pool, {tag}, {label}});
          },
          py::arg("key"), py::arg("src"), py::arg("size"), py::arg("pool") = std::string(),
          py::arg("tag") = 0, py::arg("label") = 0, py::call_guard<py::gil_scoped_release>())
      .def("get_into_ptr", &IUMBPClient::Get, py::arg("key"), py::arg("dst"), py::arg("size"),
           py::call_guard<py::gil_scoped_release>())
      .def("exists", &IUMBPClient::Exists, py::arg("key"), py::call_guard<py::gil_scoped_release>())
      .def(
          "batch_put_from_ptr",
          [](IUMBPClient& client, const std::vector<std::string>& keys,
             const std::vector<uintptr_t>& ptrs, const std::vector<size_t>& sizes,
             const std::string& pool, const std::vector<uint32_t>& tags,
             const std::vector<uint64_t>& labels) {
            return client.BatchPut(keys, ptrs, sizes, ClassesOf(pool, tags, labels));
          },
          py::arg("keys"), py::arg("ptrs"), py::arg("sizes"), py::arg("pool") = std::string(),
          py::arg("tags") = std::vector<uint32_t>(), py::arg("labels") = std::vector<uint64_t>(),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "batch_put_from_ptr_with_depth",
          [](IUMBPClient& client, const std::vector<std::string>& keys,
             const std::vector<uintptr_t>& ptrs, const std::vector<size_t>& sizes,
             const std::vector<int>& depths, const std::string& pool,
             const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels) {
            return client.BatchPutWithDepth(keys, ptrs, sizes, depths,
                                            ClassesOf(pool, tags, labels));
          },
          py::arg("keys"), py::arg("ptrs"), py::arg("sizes"), py::arg("depths"),
          py::arg("pool") = std::string(), py::arg("tags") = std::vector<uint32_t>(),
          py::arg("labels") = std::vector<uint64_t>(), py::call_guard<py::gil_scoped_release>())
      .def("batch_get_into_ptr", &IUMBPClient::BatchGet, py::arg("keys"), py::arg("ptrs"),
           py::arg("sizes"), py::call_guard<py::gil_scoped_release>())
      .def("batch_get_ranges_into_ptr", &IUMBPClient::BatchGetRanges, py::arg("keys"),
           py::arg("ptrs"), py::arg("sizes"), py::arg("src_offsets"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "batch_put_ranges_from_ptr",
          [](IUMBPClient& client, const std::vector<std::string>& keys,
             const std::vector<size_t>& object_sizes,
             const std::vector<std::vector<uintptr_t>>& ptrs,
             const std::vector<std::vector<size_t>>& sizes,
             const std::vector<std::vector<size_t>>& dst_offsets, const std::string& pool,
             const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels) {
            return client.BatchPutRanges(keys, object_sizes, ptrs, sizes, dst_offsets,
                                         ClassesOf(pool, tags, labels));
          },
          py::arg("keys"), py::arg("object_sizes"), py::arg("ptrs"), py::arg("sizes"),
          py::arg("dst_offsets"), py::arg("pool") = std::string(),
          py::arg("tags") = std::vector<uint32_t>(), py::arg("labels") = std::vector<uint64_t>(),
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
      .def("batch_set_key_class", &IUMBPClient::BatchSetKeyClass, py::arg("pool"), py::arg("keys"),
           py::arg("tags"), py::arg("labels") = std::vector<uint64_t>{},
           py::call_guard<py::gil_scoped_release>(),
           "Change the class of keys stored with one (one tag per key, or one for all); the "
           "class itself comes with the put. Returns the number of keys now in the class; 0 "
           "when pool rules are unsupported. labels: one 64-bit name per key (or none), given "
           "back by list_pool_objects().")
      .def(
          "list_pool_objects",
          [](IUMBPClient& client, uint64_t cursor, uint64_t epoch, uint32_t max_objects,
             uint32_t slice_us, uint32_t gap_us) -> py::object {
            PoolObjectPage page;
            bool ok = false;
            {
              py::gil_scoped_release release;
              ok = client.ListPoolObjects(cursor, epoch, max_objects, slice_us, gap_us, &page);
            }
            if (!ok) return py::none();
            py::dict out;
            out["records"] = py::bytes(page.records);
            out["cursor"] = page.cursor;
            out["epoch"] = page.epoch;
            out["done"] = page.done;
            out["restarted"] = page.restarted;
            out["pools"] = page.pools;
            out["now_unix_s"] = page.now_unix_s;
            out["max_hold_ns"] = page.max_hold_ns;
            out["slices"] = page.slices;
            return out;
          },
          py::arg("cursor") = 0, py::arg("epoch") = 0, py::arg("max_objects") = 16384,
          py::arg("slice_us") = 20, py::arg("gap_us") = 50,
          "One step of a listing of the stored objects of the pool-rules classes: a dict with "
          "records (32 bytes an object, little-endian: label u64, bytes u64, tag u32, idle_ms "
          "u32, age_ms u32, reads u16, pool u8, tier u8; no key, no content), cursor, epoch, "
          "done, restarted, pools (names by index), now_unix_s, max_hold_ns, slices. Call with "
          "the cursor and epoch of the reply before until done; on restarted drop the earlier "
          "records. The lock of the put and get decisions is held slice_us at a time, never for "
          "the whole table. None when unsupported.")
      .def(
          "set_pool_rules",
          [](IUMBPClient& client, const std::string& pool, const std::string& table_json) {
            std::string error;
            bool ok = false;
            {
              py::gil_scoped_release release;
              ok = client.SetPoolRules(pool, table_json, &error);
            }
            if (!ok) throw py::value_error("pool rules for '" + pool + "' rejected: " + error);
          },
          py::arg("pool"), py::arg("table_json"),
          "Replace a pool's rule table (JSON) while the store runs. Raises ValueError with "
          "the reason when the table is rejected.")
      .def("get_pool_rules_state", &IUMBPClient::GetPoolRulesState,
           py::call_guard<py::gil_scoped_release>(),
           "Every pool's table and per-class counters, as a JSON string ('' when unsupported).")
      .def(
          "set_eviction_watermarks",
          [](IUMBPClient& client, const std::string& tier, double high, double low) {
            std::string error;
            bool ok = false;
            {
              py::gil_scoped_release release;
              ok = client.SetEvictionWatermarks(tier, high, low, &error);
            }
            if (!ok) {
              throw py::value_error("eviction watermarks of " + tier + " rejected: " + error);
            }
          },
          py::arg("tier"), py::arg("high"), py::arg("low"),
          "Replace the eviction watermarks of a medium ('HBM', 'DRAM' or 'SSD'), or of one "
          "backend ('backend:<name>', named as in get_pool_rules_state()), while the store runs; "
          "get_pool_rules_state() shows the pair in force. Raises ValueError with the reason "
          "when the pair is rejected; nothing has changed then.")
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

  py::class_<PoolReplay>(
      m, "PoolReplay",
      "UMBP's pool code as a fast model of one node's store (doc/pool-replay.md): keys and "
      "sizes only, a clock the caller moves, no thread. Use from one thread; an instance "
      "stays usable in the child of a fork.")
      .def(py::init([](const std::vector<py::dict>& tiers, uint64_t page_size,
                       uint64_t ssd_segment_bytes) {
             PoolReplay::Config config;
             for (const py::dict& tier : tiers) config.tiers.push_back(ReplayTierOf(tier));
             config.page_size = page_size;
             config.ssd_segment_bytes = ssd_segment_bytes;
             return std::make_unique<PoolReplay>(config);
           }),
           py::arg("tiers"), py::arg("page_size") = 65536, py::arg("ssd_segment_bytes") = 0,
           "tiers: hottest first, each {'name', 'medium': 'dram'|'hbm'|'ssd', 'bytes', 'high': "
           "0.95, 'low': 0.90}; a tier offloads to the next when it evicts. ssd_segment_bytes 0 "
           "is UMBP's default. Raises ValueError when the layout is rejected.")
      .def("set_time", &PoolReplay::SetTime, py::arg("seconds"),
           "Seconds since the replay began; a value before the present one is ignored.")
      .def("now", &PoolReplay::Now)
      .def(
          "put",
          [](PoolReplay& replay, const std::vector<std::string>& keys, const py::object& sizes,
             const std::string& pool, const py::object& tags,
             const std::optional<std::vector<uint64_t>>& labels,
             const std::optional<std::string>& tier) {
            return replay.Put(keys, OneOrEach<uint64_t>(sizes), pool, OneOrEach<uint32_t>(tags),
                              labels.value_or(std::vector<uint64_t>{}),
                              tier.value_or(std::string{}));
          },
          py::arg("keys"), py::arg("sizes"), py::arg("pool") = "", py::arg("tags") = 0,
          py::arg("labels") = py::none(), py::arg("tier") = py::none(),
          "Store keys. sizes and tags: one int for all, or a list. tier: None for the entry "
          "tier (overflowing as the pool does), or a tier's name to place the keys from that "
          "tier on. Per key: 1 stored, 0 not stored, 2 declined by its class's rule, 3 already "
          "there.")
      .def("read", &PoolReplay::Read, py::arg("keys"),
           "Read keys as a local reader does (counted, made most recent). Per key the index "
           "of the tier that served it, -1 when it is not stored.")
      .def("where", &PoolReplay::Where, py::arg("keys"),
           "The hottest tier holding each key, -1 for none. Changes nothing.")
      .def("exists_prefix", &PoolReplay::ExistsPrefix, py::arg("keys"),
           "How many leading keys are stored. Changes nothing.")
      .def(
          "retag",
          [](PoolReplay& replay, const std::string& pool, const std::vector<std::string>& keys,
             const py::object& tags, const std::optional<std::vector<uint64_t>>& labels) {
            return replay.Retag(pool, keys, OneOrEach<uint32_t>(tags),
                                labels.value_or(std::vector<uint64_t>{}));
          },
          py::arg("pool"), py::arg("keys"), py::arg("tags"), py::arg("labels") = py::none(),
          "Change the class of stored keys, as batch_set_key_class does. Returns the keys now "
          "in the class.")
      .def("remove", &PoolReplay::Remove, py::arg("keys"),
           "Drop keys from every tier. Returns how many were stored.")
      .def("set_rules", &PoolReplay::SetRules, py::arg("pool"), py::arg("json_text"),
           "Replace a pool's rule table. Raises ValueError with the reason when it is rejected.")
      .def("state", &PoolReplay::State,
           "The JSON document get_pool_rules_state returns: tables, per-class counters, "
           "eviction watermarks.")
      .def("set_watermarks", &PoolReplay::SetWatermarks, py::arg("tier_name"), py::arg("high"),
           py::arg("low"), "Replace a tier's eviction watermarks. Raises ValueError when rejected.")
      .def("settle", &PoolReplay::Settle,
           "Run the background work (reapers, eviction, queued tier moves) until nothing more "
           "moves. Returns the evictions and moves carried out.")
      .def("usage", [](const PoolReplay& replay) {
        py::list out;
        for (const auto& tier : replay.Usage()) {
          py::dict entry;
          entry["name"] = tier.name;
          entry["capacity_bytes"] = tier.capacity_bytes;
          entry["used_bytes"] = tier.used_bytes;
          out.append(std::move(entry));
        }
        return out;
      });
}

}  // namespace mori
