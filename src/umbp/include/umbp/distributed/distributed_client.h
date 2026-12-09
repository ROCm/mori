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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "umbp/distributed/pool_client.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/sim/trace.h"
#include "umbp/umbp_client.h"

namespace mori::umbp {

/// The IUMBPClient implementation: this node's medium, plus master-led global
/// routing over an RDMA/MORI-IO data plane when a master address is configured.
///
/// With none it is an embedded, single-process store — the same backends and
/// the same transfer engine, with nothing routed, registered or heartbeated,
/// and a local miss as the final answer.  Configuration alone decides which,
/// which is why there is no separate local implementation.
class DistributedClient : public IUMBPClient {
 public:
  explicit DistributedClient(const UMBPConfig& config);
  ~DistributedClient() override;
  void ConfigureKvIndexer(const KvIndexerConfig& config) override;
  KvMetadataPin RegisterKvBlock(const KvBlockMetadata& block) override;

  // ---- IUMBPClient interface ----
  bool Put(const std::string& key, uintptr_t src, size_t size) override;
  bool Put(const std::string& key, uintptr_t src, size_t size, const KeyClasses& classes) override;
  bool Get(const std::string& key, uintptr_t dst, size_t size) override;
  bool Exists(const std::string& key) const override;

  std::vector<bool> BatchPut(const std::vector<std::string>& keys,
                             const std::vector<uintptr_t>& srcs,
                             const std::vector<size_t>& sizes) override;
  std::vector<bool> BatchPut(const std::vector<std::string>& keys,
                             const std::vector<uintptr_t>& srcs, const std::vector<size_t>& sizes,
                             const KeyClasses& classes) override;
  std::vector<bool> BatchPutWithDepth(const std::vector<std::string>& keys,
                                      const std::vector<uintptr_t>& srcs,
                                      const std::vector<size_t>& sizes,
                                      const std::vector<int>& depths) override;
  std::vector<bool> BatchPutWithDepth(const std::vector<std::string>& keys,
                                      const std::vector<uintptr_t>& srcs,
                                      const std::vector<size_t>& sizes,
                                      const std::vector<int>& depths,
                                      const KeyClasses& classes) override;
  std::vector<bool> BatchGet(const std::vector<std::string>& keys,
                             const std::vector<uintptr_t>& dsts,
                             const std::vector<size_t>& sizes) override;
  std::vector<bool> BatchGetRanges(const std::vector<std::string>& keys,
                                   const std::vector<std::vector<uintptr_t>>& dsts,
                                   const std::vector<std::vector<size_t>>& sizes,
                                   const std::vector<std::vector<size_t>>& src_offsets) override;
  std::vector<bool> BatchPutRanges(const std::vector<std::string>& keys,
                                   const std::vector<size_t>& object_sizes,
                                   const std::vector<std::vector<uintptr_t>>& srcs,
                                   const std::vector<std::vector<size_t>>& sizes,
                                   const std::vector<std::vector<size_t>>& dst_offsets) override;
  std::vector<bool> BatchPutRanges(const std::vector<std::string>& keys,
                                   const std::vector<size_t>& object_sizes,
                                   const std::vector<std::vector<uintptr_t>>& srcs,
                                   const std::vector<std::vector<size_t>>& sizes,
                                   const std::vector<std::vector<size_t>>& dst_offsets,
                                   const KeyClasses& classes) override;
  std::vector<bool> BatchPutRangesNotingDuplicates(
      const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
      const std::vector<std::vector<uintptr_t>>& srcs,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& dst_offsets, std::vector<bool>* duplicates) override;
  std::vector<bool> BatchPutRangesHere(
      const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
      const std::vector<std::vector<uintptr_t>>& srcs,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& dst_offsets) override;
  std::vector<bool> BatchExists(const std::vector<std::string>& keys) const override;
  std::vector<bool> BatchContains(const std::vector<std::string>& keys) const override;
  std::vector<bool> BatchRefresh(const std::vector<std::string>& keys) override;
  size_t BatchExistsConsecutive(const std::vector<std::string>& keys) const override;
  size_t BatchPrefetch(const std::vector<std::string>& keys) override;
  size_t BatchTouch(const std::vector<std::string>& keys) override;
  std::vector<bool> BatchDiscard(const std::vector<std::string>& keys) override;
  size_t BatchRemove(const std::vector<std::string>& keys) override;
  bool SetLocalEvictionHooks(LocalEvictionHooks hooks) override;
  size_t BatchSetKeyClass(const std::string& pool, const std::vector<std::string>& keys,
                          const std::vector<uint32_t>& tags,
                          const std::vector<uint64_t>& labels = {}) override;
  bool ListPoolObjects(uint64_t cursor, uint64_t epoch, uint32_t max_objects, uint32_t slice_us,
                       uint32_t gap_us, PoolObjectPage* page) override;
  bool SetPoolRules(const std::string& pool, const std::string& table_json,
                    std::string* error = nullptr) override;
  std::string GetPoolRulesState() override;
  bool SetEvictionWatermarks(const std::string& tier, double high_watermark, double low_watermark,
                             std::string* error = nullptr) override;

  bool Clear() override;
  bool Flush() override;
  void Close() override;
  bool IsDistributed() const override;
  UMBPDeploymentMode GetDeploymentMode() const override { return UMBPDeploymentMode::Distributed; }
  // Masterless clients serve ranges locally. With a master, both scratch arenas are required.
  bool SupportsRangedIO() const override;

  bool RegisterMemory(uintptr_t ptr, size_t size,
                      mori::io::MemoryLocationType loc = mori::io::MemoryLocationType::CPU,
                      int device = -1,
                      MemoryRegistration mode = MemoryRegistration::kPinned) override;
  bool RegisterFabricMemory(uintptr_t ptr, size_t size, int device,
                            const mori::io::MemoryDesc& exported) override;
  void DeregisterMemory(uintptr_t ptr) override;

  bool ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) override;
  bool RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) override;
  bool RevokeAllExternalKvBlocksAtTier(TierType tier) override;
  std::vector<ExternalKvMatch> MatchExternalKv(const std::vector<std::string>& hashes,
                                               bool count_as_hit = false) override;
  std::vector<ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& hashes) override;

 private:
  std::vector<bool> BatchPutRangesImpl(const std::vector<std::string>& keys,
                                       const std::vector<size_t>& object_sizes,
                                       const std::vector<std::vector<uintptr_t>>& srcs,
                                       const std::vector<std::vector<size_t>>& sizes,
                                       const std::vector<std::vector<size_t>>& dst_offsets,
                                       const KeyClasses& classes, std::vector<bool>* duplicates);

  UMBPConfig config_;
  std::shared_ptr<PoolPlatform> platform_;
  // The client owns separate GET and PUT arenas so opposite directions can overlap until Shutdown
  // deregisters them.
  std::vector<PoolClientConfig::RangedScratchArena> ranged_get_scratch_;
  std::vector<PoolClientConfig::RangedScratchArena> ranged_put_scratch_;
  std::vector<HostBufferHandle> ranged_scratch_handles_;
  void AllocateRangedScratch(const UMBPDistributedConfig& dc);
  bool LayOutRangedScratchByNuma(size_t bytes, const HostBufferOptions& base);
  void FreeRangedScratch();
  // No master address => no routing => this node can never hold, fetch or
  // serve a remote key.  Set once at construction; read by SupportsRangedIO,
  // which is the one place the distinction changes an answer rather than just
  // a code path.
  bool local_only_ = false;
  std::unique_ptr<SimTrace> sim_trace_;
  std::unique_ptr<PoolClient> pool_client_;
  std::atomic<bool> closing_{false};
  mutable std::shared_mutex op_mutex_;
  bool closed_ = false;
};

}  // namespace mori::umbp
