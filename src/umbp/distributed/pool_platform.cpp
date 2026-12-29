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
#include "umbp/distributed/pool_platform.h"

#include <hip/hip_runtime_api.h>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/device_copy.h"
#include "umbp/common/env_time.h"
#include "umbp/distributed/peer/backend/hbm_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/mori_io_engine.h"
#include "umbp/distributed/transfer/posix_engine.h"
#ifdef UMBP_ENABLE_GDS
#include "umbp/distributed/transfer/gds_engine.h"
#endif

namespace mori::io {
// The fabric allocator (src/io/fabric/backend_impl.cpp).
void* FabricMalloc(size_t size, int device);
void FabricFree(void* ptr);
}  // namespace mori::io

namespace mori::umbp {

std::shared_ptr<PoolPlatform> MakeSimPoolPlatform(const UMBPSimConfig& sim);

namespace {

// Smallest item UMBP_LOCAL_RDMA_COPY carries on the NIC.  Measured on MI355X
// (2 NICs, GPU idle): at 37-42 KiB the NIC is within ~6-23% of the gather
// kernel, at 8 KiB it is 1.3-1.9x slower and at 1.7 KiB 2.5x.
constexpr uint64_t kDefaultLocalRdmaCopyMinBytes = 32 * 1024;

std::chrono::milliseconds DramReadLeaseTtl() {
  static const auto v = GetEnvMilliseconds("UMBP_DRAM_READ_LEASE_MS",
                                           std::chrono::milliseconds(500), /*min_allowed=*/1);
  return v;
}

// The SSD equivalent, which is a different number for a different reason: it has
// to cover an SSD read plus the RDMA, not just the RDMA. It is also the window a
// staging page stays claimed, so it sets this backend's read concurrency against
// a fixed arena -- shortening it frees pages and costs read coalescing.
std::chrono::milliseconds SsdReadLeaseTtl() {
  static const auto v = GetEnvMilliseconds("UMBP_SSD_READ_LEASE_MS",
                                           std::chrono::milliseconds(3000), /*min_allowed=*/1);
  return v;
}

class RealPoolPlatform final : public PoolPlatform {
 public:
  Engines CreateTransferEngine(const PoolClientConfig& config,
                               const std::vector<BackendInstanceConfig>&) override {
    // Local host, local GPU, file, then remote: preserve the real dispatch order.
    auto composite = std::make_unique<CompositeTransferEngine>();
    composite->AddEngine(std::make_unique<LocalCopyEngine>());
    auto hbm = std::make_unique<HbmCopyEngine>();
    auto* hbm_observer = hbm.get();
    composite->AddEngine(std::move(hbm));
    composite->AddEngine(std::make_unique<PosixEngine>());
#ifdef UMBP_ENABLE_GDS
    if (GdsEngine::Available()) {
      composite->AddEngine(std::make_unique<GdsEngine>());
    } else {
      MORI_UMBP_INFO("[PoolClient] libhipfile unavailable — SSD reads stay host-staged");
    }
#endif
    PeerDirectory* peers = nullptr;
    // The fabric needs no listener, so fabric_strict runs without an RDMA host.
    if (!config.io_engine.host.empty() ||
        config.io_engine.mode == UMBPTransferMode::kFabricStrict) {
      mori::io::IOEngineConfig io_cfg;
      io_cfg.host = config.io_engine.host;
      io_cfg.port = config.io_engine.port;
      auto rdma = std::make_unique<MoriIoEngine>(config.master_config.node_id, io_cfg,
                                                 config.staging_buffer_size, config.io_engine);
      // Opt-in: carry registered host <-> GPU copies on the NIC instead of the
      // copy engine / gather kernel.  Off by default; see runtime-env-vars.md.
      const bool local_rdma_copy = GetEnvUint32("UMBP_LOCAL_RDMA_COPY", 0) != 0;
      // The NIC only keeps up with the copy engine on large fragments, so the
      // opt-in applies per item above this size (0: every item).
      const uint64_t local_rdma_min_bytes =
          GetEnvUint64("UMBP_LOCAL_RDMA_COPY_MIN_BYTES", kDefaultLocalRdmaCopyMinBytes);
      rdma->SetLocalLoopback(local_rdma_copy, local_rdma_min_bytes);
      if (!rdma->Init()) {
        MORI_UMBP_ERROR("[PoolClient] MoriIoEngine init failed on {}:{}", config.io_engine.host,
                        config.io_engine.port);
        return {};
      }
      // Host memory the gather kernel can address is also what a fabric copy
      // can address, so the same registrations serve both.
      rdma->SetHostPieceLookup([hbm_observer](const void* ptr, int device, HostDevicePiece* out) {
        return hbm_observer->HostRegionDevicePiece(ptr, device, out);
      });
      peers = rdma.get();
      io_engine_ = rdma.get();
      // Only yield the pair if the loopback really came up: Init() clears the
      // flag when the engine cannot register itself.
      hbm_observer->YieldRegisteredHostGpuPairs(rdma->LocalLoopback(),
                                                rdma->LocalLoopbackMinBytes());
      if (rdma->LocalLoopback()) {
        MORI_UMBP_INFO(
            "[PoolClient] UMBP_LOCAL_RDMA_COPY=1: registered host<->GPU copies use the NIC");
      }
      composite->AddEngine(std::move(rdma));
    }
    hbm_engine_ = hbm_observer;
    return {std::move(composite), peers};
  }

  std::unique_ptr<MediumBackend> CreateBackend(const BackendInstanceConfig& config,
                                               uint64_t page_size,
                                               const PoolClientConfig& pool_config) override {
    switch (config.tier) {
      case TierType::DRAM: {
        PageBackend::OwnershipConfig ownership;
        ownership.buffer_sizes = config.dram.buffer_sizes;
        ownership.use_hugepages = config.dram.use_hugepages;
        ownership.hugepage_size = config.dram.hugepage_size;
        ownership.numa_nodes = config.dram.numa_nodes;
        ownership.prefault = config.dram.prefault;
        ownership.numa_strict = config.dram.numa_strict;
        ownership.prefault_threads = config.dram.prefault_threads;
        ownership.max_mr_bytes = config.dram.max_mr_bytes;
        return MakePageBackend(TierType::DRAM, page_size, std::move(ownership),
                               /*pending_ttl=*/std::chrono::milliseconds{30000},
                               /*read_lease_ttl=*/DramReadLeaseTtl());
      }
      case TierType::HBM: {
        // With the fabric in play the pool is allocated exportable, so a GPU
        // on another tray can read and write it directly.
        using Allocation = HbmPageMemorySource::Allocation;
        const auto mode = pool_config.io_engine.mode;
        const Allocation allocation = mode == UMBPTransferMode::kFabricStrict ? Allocation::kFabric
                                      : mode == UMBPTransferMode::kAuto ? Allocation::kFabricOrHip
                                                                        : Allocation::kHip;
        return MakeHbmBackend(page_size, config.hbm.device, config.hbm.buffer_sizes,
                              /*pending_ttl=*/std::chrono::milliseconds{30000},
                              /*read_lease_ttl=*/DramReadLeaseTtl(), allocation);
      }
      case TierType::SSD: {
        SsdBackend::Config ssd_cfg;
        ssd_cfg.page_size = page_size;
        ssd_cfg.staging_pages = SsdStagingPages(config.ssd_staging_buffer_slots,
                                                config.ssd.ssd.capacity_bytes, page_size);
        ssd_cfg.staging_use_hugepages = pool_config.ssd_staging_use_hugepages;
        ssd_cfg.staging_hugepage_size = pool_config.ssd_staging_hugepage_size;
        ssd_cfg.ssd = config.ssd;
        ssd_cfg.ssd.enabled = true;
        ssd_cfg.read_lease_ttl = SsdReadLeaseTtl();
        return MakeSsdBackend(std::move(ssd_cfg));
      }
      case TierType::UNKNOWN:
        return nullptr;
    }
    return nullptr;
  }

  TransferRef LocalUserBytes(void* ptr, size_t size, const TransferRef&) const override {
    const PointerLocation location = DetectPointerLocation(ptr);
    if (!location.IsDevice()) return TransferRef::HostBytes(ptr, size);
    return TransferRef::HostBytes(ptr, size, mori::io::MemoryLocationType::GPU, location.device_id);
  }

  HostBufferHandle AllocateHost(size_t size, const HostBufferOptions& options) override {
    return HostMemAllocator().Alloc(size, options);
  }
  void FreeHost(HostBufferHandle& buffer) override { HostMemAllocator().Free(buffer); }
  void AddHostGatherRegion(void* ptr, size_t size) override {
    if (hbm_engine_) hbm_engine_->AddHostGatherRegion(ptr, size);
  }
  void RemoveHostGatherRegion(void* ptr, size_t size) override {
    // The transport's view of the region goes first: it names the device
    // address the registration is about to give up.
    if (io_engine_) io_engine_->DropHostViews(ptr, size);
    if (hbm_engine_) hbm_engine_->RemoveHostGatherRegion(ptr);
  }
  bool HostFabricAddressable(const void* ptr, size_t size) const override {
    return io_engine_ != nullptr && io_engine_->HostRangeAddressable(ptr, size);
  }
  std::optional<bool> CopyPagedRanges(const MediumBackend& backend, std::vector<size_t>& candidates,
                                      const std::vector<ResolvedEntry>& resolved,
                                      const std::vector<std::vector<void*>>& dsts,
                                      const std::vector<std::vector<size_t>>& sizes,
                                      const std::vector<std::vector<size_t>>& offsets, int device,
                                      double* copy_seconds) override {
    if (!hbm_engine_) return std::nullopt;
    return hbm_engine_->CopyPagedRanges(backend, candidates, resolved, dsts, sizes, offsets, device,
                                        copy_seconds);
  }
  int GpuCount() const override {
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess) return count;
    (void)hipGetLastError();
    return 0;
  }
  void* AllocateExportable(size_t size, int device) override {
    return mori::io::FabricMalloc(size, device);
  }
  void FreeExportable(void* ptr) override { mori::io::FabricFree(ptr); }
  void ClearHostGatherRegions() override {
    if (io_engine_) io_engine_->DropHostViews();
    io_engine_ = nullptr;
    if (hbm_engine_) hbm_engine_->ClearHostGatherRegions();
    hbm_engine_ = nullptr;
  }

 private:
  HbmCopyEngine* hbm_engine_ = nullptr;
  MoriIoEngine* io_engine_ = nullptr;
};

}  // namespace

std::shared_ptr<PoolPlatform> MakePoolPlatform(const UMBPSimConfig& sim) {
  return sim.enabled ? MakeSimPoolPlatform(sim) : std::make_shared<RealPoolPlatform>();
}

}  // namespace mori::umbp
