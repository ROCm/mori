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

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "umbp/distributed/master/external_kv_reports.h"
#include "umbp/sim/trace.h"
#include "umbp/standalone/ipc.h"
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
  bool Ping();
  bool WaitReady(int timeout_ms);
  void MaybeAutoStart();
  std::string ClientId();
  // Opens the lifeline the server reclaims this client's memory by, and which
  // brings the server's death notice, or replaces one the server closed. Call
  // ahead of a registration, so that no exit after it goes unnoticed, with
  // op_mutex_ held as Attach or RegisterMemory hold it.
  void EnsureLifeline();
  void DeregisterMemoryLocked();
  bool RegisterDeviceMemory(uintptr_t ptr, size_t size, int device_id);
  // A HIP GEM allocator buffer: hands the server its dma-buf instead of an IPC handle.
  bool RegisterGemDeviceMemory(uintptr_t ptr, size_t size, uintptr_t alloc_base, size_t alloc_size,
                               int device_id, int dmabuf_fd);
  bool RegisterHostShmMemory(uintptr_t ptr, size_t size);

  enum class RegionKind { kHostShm, kGpuIpc, kVirtual };

  // A hybrid worker can register several non-contiguous host or GPU regions.
  // `base` is the worker VA used as region_base in data requests.
  struct RegisteredRegion {
    uintptr_t base = 0;
    size_t size = 0;
    RegionKind kind = RegionKind::kHostShm;
    int device_id = -1;  // -1 for host memory
  };
  // With registration_mu_ held, as its last one: what is registered last counts.
  void AddRegionLocked(const RegisteredRegion& region);

  // ---- A server that restarts under this client ----
  //
  // The new server holds nothing of what was registered with the old one. One
  // thread notices, waits for it and registers everything again. No call waits
  // for that, since it takes seconds where a whole GPU KV cache is registered:
  // until it is done puts are refused, and reads and lookups miss. Lookups have
  // to, even where the server could answer them: an engine loads what it is told
  // it has, and a load that fails can cost it the request. That covers an engine
  // whose lookups and loads share a client. vLLM's scheduler has its own, with
  // nothing to register, and can find what its workers cannot load for a moment.
  void WatchServer();
  // Tells the server of the change, or has WatchServer do it later. Whether the master
  // knows of it.
  bool ChangeExternalKv(const ExternalKvReports::Change& change);
  // Whether the server knows of it; `master_knows` if it asks for that.
  bool SendExternalKv(const ExternalKvReports::Change& change, bool* master_knows = nullptr);
  // Registers everything with the server as it is now.
  bool Attach();
  // Drops a region whose memory the application freed without a word.
  bool ForgetIfFreed(const RegisteredRegion& region);
  // Makes a call the server serves only to a client it knows. client_unknown in
  // the answer is a restart WatchServer has not noticed yet. Call with op_mutex_
  // held.
  template <typename Method, typename Request, typename Response>
  grpc::Status CallAttached(Method method, const Request& req, Response& resp,
                            bool ends_at_close = false);
  bool Unavailable() const { return closing_ || !attached_; }

  // A call the server's death ends. On its own it would end only with the
  // connection (see DeathNotice).
  class ServerCall {
   public:
    // Close() ends it as well if `ends_at_close`: a server that hangs could hold it up for
    // good. Not for data calls, for which the server uses the client's memory.
    explicit ServerCall(const StandaloneProcessClient& client, bool ends_at_close = false);
    ~ServerCall();
    grpc::ClientContext context;

   private:
    const StandaloneProcessClient& client_;
  };
  // Whether the server has died and no other one has answered yet. Ends the calls
  // that still wait for it.
  bool ServerDied();
  void CancelRegistrations();  // the calls that end at Close()
  // How long to wait for the server to take over what it is handed on the fd socket,
  // where it sees to one client after the other. An application is told when that takes
  // too long; WatchServer has the time. With op_mutex_ held.
  void SetPatience(std::optional<int> timeout_ms);
  GiveUp give_up_;
  // op_mutex_ for what no call may overlap. Not taken if Attach() has it for longer than
  // `patience_ms`: it keeps it for as long as the server takes.
  std::unique_lock<std::shared_timed_mutex> LockAlone(int patience_ms);

  ExternalKvReports external_kv_;

  std::atomic<bool> attached_{true};
  std::atomic<bool> give_way_{false};  // DeregisterMemory() wants what Attach() has locked
  mutable std::mutex calls_mu_;
  // These three are under calls_mu_.
  mutable std::unordered_map<grpc::ClientContext*, bool> calls_;  // whether Close() ends it
  std::unique_ptr<DeathNotice> death_notice_;
  bool server_died_ = false;
  std::mutex watcher_mu_;  // for the join
  std::thread watcher_;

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

  mutable std::shared_timed_mutex op_mutex_;
  std::atomic<bool> closing_{false};
  bool closed_ = false;
  int lifeline_fd_ = -1;  // see EnsureLifeline
  std::string lifeline_error_;
  std::atomic<UMBPDeploymentMode> backend_mode_{UMBPDeploymentMode::StandaloneProcess};
  std::atomic<bool> supports_ranged_io_{false};

  mutable std::mutex registration_mu_;
  std::string client_id_;
  std::vector<RegisteredRegion> regions_;

  std::optional<::umbp::StandaloneKvIndexerConfig> kv_indexer_request_;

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
