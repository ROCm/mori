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

#include <cstdlib>
#include <optional>
#include <string>

#include "umbp/common/config.h"

namespace mori::umbp::standalone::detail {

inline void SetEnv(const char* name, const std::string& value) {
  if (!value.empty()) setenv(name, value.c_str(), 1);
}

inline void SetEnv(const char* name, size_t value) {
  setenv(name, std::to_string(value).c_str(), 1);
}

inline void SetEnv(const char* name, int value) { setenv(name, std::to_string(value).c_str(), 1); }

inline void SetEnv(const char* name, bool value) { setenv(name, value ? "1" : "0", 1); }

inline void SetEnv(const char* name, double value) {
  setenv(name, std::to_string(value).c_str(), 1);
}

// Clear inherited overrides so the server uses the selected layout's defaults.
inline void SetEnv(const char* name, const std::optional<double>& value) {
  if (value) {
    SetEnv(name, *value);
  } else {
    unsetenv(name);
  }
}

inline void ExportServerEnv(const UMBPConfig& config, const std::string& address) {
  SetEnv("UMBP_STANDALONE_ADDRESS", address);
  SetEnv("UMBP_SIM_ENABLE", config.sim.enabled);
  setenv("UMBP_SIM_PROFILE", config.sim.profile_path.c_str(), 1);
  const std::string server_trace =
      config.sim.trace_path.empty() ? "" : config.sim.trace_path + ".server";
  setenv("UMBP_SIM_TRACE", server_trace.c_str(), 1);
  SetEnv("UMBP_DRAM_CAPACITY", config.dram.capacity_bytes);
  SetEnv("UMBP_DRAM_USE_HUGEPAGES", config.dram.use_hugepages);
  SetEnv("UMBP_DRAM_HUGEPAGE_SIZE", config.dram.hugepage_size);
  SetEnv("UMBP_DRAM_USE_HIP_HOST_MALLOC", config.dram.use_hip_host_malloc);
  SetEnv("UMBP_DRAM_MAX_MR_BYTES", config.dram.max_mr_bytes);
  SetEnv("UMBP_DRAM_NUMA_NODE", FormatNumaNodes(config.dram.numa_nodes));
  SetEnv("UMBP_DRAM_NUMA_STRICT", config.dram.numa_strict);
  SetEnv("UMBP_DRAM_PREFAULT_THREADS", config.dram.prefault_threads);
  SetEnv("UMBP_DRAM_PREFAULT", config.dram.prefault);
  SetEnv("UMBP_DRAM_HIGH_WM", config.dram.high_watermark);
  SetEnv("UMBP_DRAM_LOW_WM", config.dram.low_watermark);
  SetEnv("UMBP_SSD_ENABLED", config.ssd.enabled);
  setenv("UMBP_SSD_DIR", config.ssd.storage_dir.c_str(), 1);
  SetEnv("UMBP_SSD_CAPACITY", config.ssd.capacity_bytes);
  SetEnv("UMBP_SSD_SEGMENT_SIZE", config.ssd.segment_size_bytes);
  SetEnv("UMBP_SSD_SHARD_IO_THREADS", config.ssd.shard_io_threads);
  SetEnv("UMBP_SSD_TIER_IO_THREADS", config.ssd.tier_io_threads);
  SetEnv("UMBP_SSD_READ_RINGS", config.ssd.io.read_rings);
  SetEnv("UMBP_SSD_DIRECT_IO", config.ssd.direct_io);
  SetEnv("UMBP_SSD_SINGLE_FLIGHT", config.ssd.single_flight_reads);
  SetEnv("UMBP_SSD_VERIFY_CRC", config.ssd.verify_crc);
  setenv("UMBP_SSD_DURABILITY",
         config.ssd.durability.mode == UMBPDurabilityMode::Relaxed ? "relaxed" : "strict", 1);
  SetEnv("UMBP_SSD_BACKEND", config.ssd.ssd_backend);
  setenv("UMBP_SSD_LAYOUT",
         config.ssd.layout_mode == UMBPSsdLayoutMode::OffsetAllocator ? "offset_allocator"
                                                                      : "segmented_log",
         1);
  SetEnv("UMBP_SSD_HIGH_WM", config.ssd.high_watermark);
  SetEnv("UMBP_SSD_LOW_WM", config.ssd.low_watermark);
  SetEnv("UMBP_SPDK_BDEV", config.ssd.spdk_bdev_name);
  SetEnv("UMBP_SPDK_REACTOR_MASK", config.ssd.spdk_reactor_mask);
  SetEnv("UMBP_SPDK_MEM_MB", config.ssd.spdk_mem_size_mb);
  SetEnv("UMBP_SPDK_NVME_PCI", config.ssd.spdk_nvme_pci_addr);
  SetEnv("UMBP_SPDK_NVME_CTRL", config.ssd.spdk_nvme_ctrl_name);
  SetEnv("UMBP_SPDK_IO_WORKERS", config.ssd.spdk_io_workers);
  SetEnv("UMBP_SPDK_PROXY_SHM", config.ssd.spdk_proxy_shm_name);
  SetEnv("UMBP_SPDK_PROXY_BIN", config.ssd.spdk_proxy_bin);
  SetEnv("UMBP_SPDK_PROXY_TENANT_ID", static_cast<int>(config.ssd.spdk_proxy_tenant_id));
  SetEnv("UMBP_SPDK_PROXY_TENANT_QUOTA_BYTES", config.ssd.spdk_proxy_tenant_quota_bytes);
  SetEnv("UMBP_SPDK_PROXY_MAX_CHANNELS", static_cast<int>(config.ssd.spdk_proxy_max_channels));
  SetEnv("UMBP_SPDK_PROXY_DATA_PER_CHANNEL_MB", config.ssd.spdk_proxy_data_per_channel_mb);
  SetEnv("UMBP_SPDK_PROXY_TIMEOUT_MS", config.ssd.spdk_proxy_startup_timeout_ms);
  SetEnv("UMBP_SPDK_PROXY_AUTO_START", config.ssd.spdk_proxy_auto_start);
  SetEnv("UMBP_SPDK_PROXY_IDLE_EXIT_TIMEOUT_MS", config.ssd.spdk_proxy_idle_exit_timeout_ms);
  SetEnv("UMBP_SPDK_PROXY_ALLOW_BORROW", config.ssd.spdk_proxy_allow_borrow);
  SetEnv("UMBP_SPDK_PROXY_RESERVED_SHARED_BYTES", config.ssd.spdk_proxy_reserved_shared_bytes);

  if (!config.backend_policy_path.empty()) {
    SetEnv("UMBP_BACKEND_POLICY", config.backend_policy_path);
  }
  if (config.page_size.has_value()) {
    SetEnv("UMBP_DISTRIBUTED_DRAM_PAGE_SIZE", *config.page_size);
  }
}

}  // namespace mori::umbp::standalone::detail
