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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <string>
#include <vector>

#include "umbp/sim/trace.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

namespace mori::umbp::standalone {

// Sets the environment of the server process that the client starts.  The
// child calls it after fork().  It is public only for tests.
void ExportServerEnv(const UMBPConfig& config, const std::string& address);

class StandaloneProcessClient : public IUMBPClient {
 public:
  explicit StandaloneProcessClient(const UMBPConfig& config);
  ~StandaloneProcessClient() override;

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
  std::vector<bool> BatchExists(const std::vector<std::string>& keys) const override;
  size_t BatchExistsConsecutive(const std::vector<std::string>& keys) const override;
  size_t BatchPrefetch(const std::vector<std::string>& keys) override;
  size_t BatchTouch(const std::vector<std::string>& keys) override;
  size_t BatchRemove(const std::vector<std::string>& keys) override;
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

  void ConfigureKvIndexer(const KvIndexerConfig& config) override;

  bool Clear() override;
  bool Flush() override;
  void Close() override;
  bool IsDistributed() const override { return false; }
  UMBPDeploymentMode GetDeploymentMode() const override {
    return UMBPDeploymentMode::StandaloneProcess;
  }
  UMBPDeploymentMode GetBackendMode() const override { return backend_mode_; }
  bool SupportsRangedIO() const override { return supports_ranged_io_; }

  // `mode` is accepted and ignored: this client owns nothing to pin. It forwards
  // the region to the server, which decides how to declare it to the backend.
  bool RegisterMemory(uintptr_t ptr, size_t size,
                      mori::io::MemoryLocationType loc = mori::io::MemoryLocationType::CPU,
                      int device = -1,
                      MemoryRegistration mode = MemoryRegistration::kPinned) override;
  void DeregisterMemory(uintptr_t ptr) override;

  bool ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) override;
  bool RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) override;
  bool RevokeAllExternalKvBlocksAtTier(TierType tier) override;
  std::vector<ExternalKvMatch> MatchExternalKv(const std::vector<std::string>& hashes,
                                               bool count_as_hit = false) override;
  std::vector<ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& hashes) override;

 private:
  std::vector<bool> BatchPutImpl(const std::vector<std::string>& keys,
                                 const std::vector<uintptr_t>& srcs,
                                 const std::vector<size_t>& sizes, const KeyClasses& classes);
  // Writes `classes` into a put request.  The first put that names a class
  // also asks the server whether it has pool rules: one built before them
  // would drop the class without a word, so that is logged once.  The ask has
  // a deadline, is made by one thread at a time, and is made again later when
  // the server gave no answer.  Call with op_mutex_ held.
  void EncodeClasses(const KeyClasses& classes, ::umbp::PutClasses* out);
  // Steady-clock time (ns) before which the server is not asked; INT64_MAX
  // once it has answered.
  std::atomic<int64_t> pool_rules_probe_at_{0};
  // Return the worker base and offset within a registered host, GPU or virtual region.
  bool OffsetFor(uintptr_t ptr, size_t size, uint64_t* offset, uint64_t* region_base) const;
  // Batch callers hold registration_mu_ once for all ranges.
  bool OffsetForLocked(uintptr_t ptr, size_t size, uint64_t* offset, uint64_t* region_base) const;
  // Not const: a successful Ping is where the server's backend mode and ranged
  // capability become known, and they are cached on the client.
  bool WaitReady(int timeout_ms);
  void MaybeAutoStart();
  std::string ClientId();
  void DeregisterMemoryLocked();
  bool RegisterDeviceMemory(uintptr_t ptr, size_t size, int device_id);
  // A HIP GEM allocator buffer: hands the server its dma-buf instead of an IPC handle.
  bool RegisterGemDeviceMemory(uintptr_t ptr, size_t size, uintptr_t alloc_base, size_t alloc_size,
                               int device_id, int dmabuf_fd);
  bool RegisterHostShmMemory(uintptr_t ptr, size_t size);

  // Makes a data call. A server restarted at the same address answers it with
  // client_unknown; the regions and KV Indexer configuration are then
  // registered with it again and the call made once more. Callers hold
  // op_mutex_ shared.
  template <typename Method, typename Request, typename Response>
  grpc::Status CallRegistered(Method method, const Request& req, Response& resp);
  // False while a failed restore waits to be tried again.
  bool EnsureRegistrations(uint64_t observed_epoch, bool client_unknown);

  class MemoryExporter;
  class RealMemoryExporter;
  class VirtualMemoryExporter;

  UMBPConfig config_;
  std::unique_ptr<SimTrace> sim_trace_;
  UMBPStandaloneProcessConfig standalone_config_;
  std::string address_;
  std::string fd_socket_path_;
  std::shared_ptr<::grpc::ChannelInterface> channel_;
  std::unique_ptr<::umbp::UMBPStandalone::Stub> stub_;
  std::unique_ptr<MemoryExporter> memory_exporter_;

  mutable std::shared_mutex op_mutex_;
  std::atomic<bool> closing_{false};
  bool closed_ = false;
  UMBPDeploymentMode backend_mode_ = UMBPDeploymentMode::StandaloneProcess;
  bool supports_ranged_io_ = false;

  enum class RegionKind { kHostShm, kGpuIpc, kVirtual };

  // A hybrid worker can register several non-contiguous host or GPU regions.
  // `base` is the worker VA used as region_base in data requests.
  struct RegisteredRegion {
    uintptr_t base = 0;
    size_t size = 0;
    RegionKind kind = RegionKind::kHostShm;
    int device_id = -1;  // -1 for host memory
  };

  mutable std::mutex registration_mu_;
  std::string client_id_;
  std::vector<RegisteredRegion> regions_;

  // A restore runs under replay_mu_. replay_needed_ stays set until one
  // completes, which also advances the epoch.
  std::mutex replay_mu_;
  std::atomic<bool> replay_needed_{false};
  std::atomic<uint64_t> registration_epoch_{0};
  std::chrono::steady_clock::time_point next_replay_{};                  // under replay_mu_
  std::optional<::umbp::StandaloneKvIndexerConfig> kv_indexer_request_;  // under replay_mu_

  // Reuse key lists across layer groups to avoid serializing them repeatedly.
  // Matching is by full equality of the key vector, not by hash, so nothing
  // here can select the wrong list: the fingerprint travels only so the server
  // can make the same check on its side. A handle the server has dropped comes
  // back as key_handle_unknown, the entry is discarded, and the call is simply
  // repeated carrying the keys.
  struct KeyHandle {
    std::vector<std::string> keys;
    uint64_t handle = 0;
    uint64_t fingerprint = 0;
  };

  // Use random eviction because LRU misses every access when layer groups cycle through more key
  // sets than fit.
  // Capacity is a guess at that chunking, so UMBP_KEY_HANDLE_SLOTS overrides
  // it. Each slot holds one key set: for the thousand-odd 128-byte keys a
  // layer group asks about, roughly 160 KiB.
  static size_t KeyHandleSlots();

  // Always fill fingerprint and return zero when no cached handle is usable.
  uint64_t LookupKeyHandle(const std::vector<std::string>& keys, uint64_t* fingerprint);
  void RememberKeyHandle(const std::vector<std::string>& keys, uint64_t handle,
                         uint64_t fingerprint);
  void ForgetKeyHandle(uint64_t handle);

  std::mutex key_handle_mu_;
  std::vector<KeyHandle> key_handles_;  // unordered: the victim is drawn, not aged
  // Only has to be uncorrelated with the caller's access order, so a fixed
  // seed is deliberate: it keeps a run reproducible.
  std::minstd_rand key_handle_rng_{0x9e3779b9};
};

}  // namespace mori::umbp::standalone
