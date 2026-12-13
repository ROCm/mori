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
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mori/io/engine.hpp"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/metrics/activity_summary.h"
#include "umbp/distributed/metrics/component_metrics.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool_platform.h"
#include "umbp/distributed/transfer/transfer_engine.h"
#include "umbp/distributed/types.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {

namespace benchmark {
class WorkloadTraceRecorder;
}

class PeerServiceServer;
class PeerPool;
class KvIndexerReporter;

// Short name for log output. Generic FAILED maps to "FAILED" — the
// detailed reason for that case lives in the peer's allocator log.
inline const char* OutcomeName(::umbp::AllocateSlotOutcome o) {
  switch (o) {
    case ::umbp::ALLOCATE_SLOT_OUTCOME_UNSPECIFIED:
      return "UNSPECIFIED";
    case ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED:
      return "SUCCESS_ALLOCATED";
    case ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALREADY_EXISTS:
      return "SUCCESS_ALREADY_EXISTS";
    case ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED:
      return "FAILED";
    case ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED_NO_SPACE:
      return "NO_SPACE";
    case ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT:
      return "IN_FLIGHT";
    default:
      return "UNKNOWN";
  }
}

// The NUMA node of each GPU this process sees, by device ordinal; a GPU with no
// node is left out.
std::unordered_map<int, int> GpuNumaNodes();

// In the master-as-advisor design, PoolClient drives the Put/Get
// pipeline: master gives a routing advisory, then the writer talks
// directly to the peer (AllocateSlot → RDMA → CommitSlot or
// ResolveKey → RDMA).  Master holds no per-Put state.  The peer's
// allocator outbox is shipped to master via the heartbeat thread.
class PoolClient {
 public:
  explicit PoolClient(PoolClientConfig config, std::shared_ptr<PoolPlatform> platform = nullptr);
  ~PoolClient();

  PoolClient(const PoolClient&) = delete;
  PoolClient& operator=(const PoolClient&) = delete;

  bool Init();
  void Shutdown();

  // Drop every locally-owned key, cancel in-flight pending writes, clear
  // external HiCache placement, and ask master to collapse this node's
  // index via full-sync empty snapshots.  Returns true when the target
  // empty state is reached: vacuously so if the client is uninitialised
  // or no master is configured, otherwise only after master acknowledges
  // both clear full-sync snapshots before this call returns.  Returns
  // false only on an actual synchronous full-sync RPC failure; the
  // heartbeat loop will then retry until convergence.  See ClearLocal()
  // / ClearFullSync() for the semantics of the write gate and the
  // best-effort caveat around in-flight remote reads.
  bool Clear();

  const std::string& NodeId() const { return config_.master_config.node_id; }

  // Record a caller-owned region.  The descriptor is cached and looked up by
  // (ptr, size) on the Put/Get hot paths; `loc`/`device` describe the caller's
  // allocation (CPU, or a GPU ordinal) so the transfer layer routes to
  // HbmCopyEngine instead of assuming host memory.
  //
  // kPinned also hands the region to the IO engine for zero-copy RDMA.
  // kLocalCopyOnly skips that, for a region that is only ever a local copy
  // endpoint -- it still has to be recorded, because a range that misses this
  // table is described by its own address rather than its region base and so
  // becomes its own transfer plan.
  // Bytes of remote writes the owner's GPU read straight from this node's
  // HBM (owner pull), and of remote reads the owner's GPU wrote straight into
  // it (owner push). Neither passes through this node's transfer engine.
  uint64_t OwnerPullBytes() const { return owner_pull_bytes_.load(std::memory_order_relaxed); }
  uint64_t OwnerPushBytes() const { return owner_push_bytes_.load(std::memory_order_relaxed); }

  bool RegisterMemory(void* ptr, size_t size,
                      mori::io::MemoryLocationType loc = mori::io::MemoryLocationType::CPU,
                      int device = -1, MemoryRegistration mode = MemoryRegistration::kPinned);

  void DeregisterMemory(void* ptr);

  // Optional Indexer reporting, configured once at the storage owner.
  void ConfigureKvIndexer(const KvIndexerConfig& config);
  KvMetadataPin RegisterKvBlock(const KvBlockMetadata& block);
  bool FlushKvIndexer();

  // Hot paths.  Both retry up to `max_route_retries` times when the
  // chosen peer reports ENOSPC (Put) or unknown-key (Get); each retry
  // adds the failed node to the exclude set.
  bool Put(const std::string& key, const void* src, size_t size);
  bool Get(const std::string& key, void* dst, size_t size);

  std::vector<bool> BatchPut(const std::vector<std::string>& keys,
                             const std::vector<const void*>& srcs,
                             const std::vector<size_t>& sizes);

  std::vector<bool> BatchGet(const std::vector<std::string>& keys, const std::vector<void*>& dsts,
                             const std::vector<size_t>& sizes);

  // Ranged multi-buffer I/O.  One stored object is backed by scattered tier
  // pages while the caller supplies several disjoint object-relative ranges,
  // each with its own buffer.  This is what a KV connector wants: read layer k
  // of every block without materializing the blocks.
  //
  // Both directions map a range onto pages the same way the whole-object path
  // does, because a TransferItem already carries src_offset/dst_offset/size —
  // it *is* a range.  Whole-object I/O is the degenerate case with the range
  // pinned to [0, size); nothing in the backend, the engine or the wire format
  // changes to support this.
  //
  // Get: ranges must be disjoint and inside the stored object.  Keys held by
  // this node are served straight out of its medium; the rest are fetched whole
  // into the registered scratch arena, installed locally, and served from
  // there.
  //
  // Put: ranges must *tile* the object — disjoint and covering [0, object_size)
  // exactly — since a partial write would commit a slot with undefined gaps.
  // A key routed to this node is written range-by-range directly into its
  // pages, with no assembly step; a key routed elsewhere is assembled in the
  // scratch arena and sent as one object.
  // One caller range against one stored object.  `user` is the caller's buffer
  // for this range (the whole of it — the range's own base), `object_offset`
  // where the range starts inside the stored object.
  struct ObjectRange {
    void* user = nullptr;
    size_t size = 0;
    size_t object_offset = 0;
  };

  // Where a ranged call's internal helpers report the time they spent, so the
  // phases can be attributed without the helpers knowing about the reporting
  // machinery.  Split this finely because the costs scale differently: `resolve`
  // is per key, `classify` is per RANGE, and one call carries thousands of
  // ranges per key batch.  Every member is nullable; null is inert.
  struct RangedPhaseSinks {
    double* resolve = nullptr;   // medium index lookup / slot allocation
    double* classify = nullptr;  // classifying the caller's range pointers
    double* build = nullptr;     // TransferItem assembly (classify excluded)
    double* commit = nullptr;    // slot commit / abort
    size_t* items = nullptr;     // TransferItems handed to the engine
    // Forwarded straight to TransferEngine::Transfer so the engine's own three
    // steps land in the same report as the phases around them.
    const TransferEngine::StepTiming* steps = nullptr;
  };

  std::vector<bool> BatchGetRanges(const std::vector<std::string>& keys,
                                   const std::vector<std::vector<void*>>& dsts,
                                   const std::vector<std::vector<size_t>>& sizes,
                                   const std::vector<std::vector<size_t>>& src_offsets);
  std::vector<bool> BatchPutRanges(const std::vector<std::string>& keys,
                                   const std::vector<size_t>& object_sizes,
                                   const std::vector<std::vector<const void*>>& srcs,
                                   const std::vector<std::vector<size_t>>& sizes,
                                   const std::vector<std::vector<size_t>>& dst_offsets);

  // Cluster-wide existence check: this node's media first, the master for the
  // rest.  No RDMA.  BatchExists is a lookup and leases what this node holds
  // (IUMBPClient::BatchExists); BatchContains changes nothing.
  bool Exists(const std::string& key);
  std::vector<bool> BatchExists(const std::vector<std::string>& keys);
  std::vector<bool> BatchContains(const std::vector<std::string>& keys);
  // Ahead of a read: local SSD keys are copied into DRAM (PeerPool::Prefetch),
  // and keys on peers are pulled into this node's medium in the background.
  size_t BatchPrefetch(const std::vector<std::string>& keys);

  // Recency hint (IUMBPClient::BatchTouch); returns the copies touched on this
  // node's media.  In the master eviction modes the keys also join the local
  // reads reported to the master.  Never contacts another peer.
  size_t BatchTouch(const std::vector<std::string>& keys);
  // Drops every copy of keys the caller will never read again, best effort;
  // this node only, and only without a master, whose index would still name
  // the dropped copies.  Returns the keys that had a copy freed.
  size_t BatchRemove(const std::vector<std::string>& keys);

  // IUMBPClient::SetLocalEvictionHooks, on this node's pool.  The drop hooks
  // always apply; `candidates` only where this node chooses its own victims
  // (no master, or UMBP_EVICTION_MODE=local): in the master modes the victims
  // are the master's to rank.
  bool SetLocalEvictionHooks(LocalEvictionHooks hooks);

  MasterClient& Master();

  // Every named storage backend live on this node.  Callers use them through
  // MediumBackend — no concrete backend type is named outside PoolClient::Init.
  BackendRegistry& Backends();
  TierTransitionMetrics TransitionMetrics() const;
  LocalEvictionMetrics LocalEvictionStats() const;
  // Cumulative remote single-flight outcomes (config remote_single_flight).
  SingleFlightActivity RemoteSingleFlightStats() const;
  // Cumulative ranged reads by shape, and the local copies remote ones left.
  RangedReadActivity RangedReadStats() const;
  std::map<std::string, uint64_t> TierReadHits() const;
  std::string LogicalTierForBackend(uint32_t backend_id) const;

  // Legacy default medium: the first configured backend's tier.  Valid after
  // Init and retained for callers that have not adopted named instances.
  TierType Medium() const { return medium_; }

  // Whether this node is part of a master-coordinated cluster.  False is the
  // single-node deployment: the data plane is unchanged, but nothing is routed,
  // registered, or heartbeated, and a local miss is the final answer.
  bool HasMaster() const { return master_client_ != nullptr; }

  bool IsInitialized() const;

  // Fault injection, tests only (cf. PageBackend::RunReaperOnceForTest).  The
  // put hook runs on each source a put checksummed, after the checksum and
  // before the copy; the get hook on each whole-object destination a get will
  // check, after the bytes land and before the check.  Changing the bytes there
  // is corruption in transfer.  Set before the calls it should see; empty to
  // remove.  Called from worker threads.
  using BytesHookForTest = std::function<void(const std::string& key, void* bytes, size_t size)>;
  void SetPutTamperForTest(BytesHookForTest hook) { put_tamper_ = std::move(hook); }
  void SetGetTamperForTest(BytesHookForTest hook) { get_tamper_ = std::move(hook); }

  // External KV block events.
  bool ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier);
  bool RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier);
  bool RevokeAllExternalKvBlocksAtTier(TierType tier);
  bool MatchExternalKv(const std::vector<std::string>& hashes,
                       std::vector<MasterClient::ExternalKvNodeMatch>* out_matches,
                       bool count_as_hit = false);
  bool GetExternalKvHitCounts(const std::vector<std::string>& hashes,
                              std::vector<MasterClient::ExternalKvHitCountEntry>* out_entries);

  struct SlotPlan {
    uint64_t slot_id = 0;
    std::vector<PageLocation> pages;
    uint64_t page_size = 0;
    std::vector<BufferMemoryDescBytes> descs;
    // Which of the peer's backends `pages` index into.  A slot lives entirely
    // in one medium, so one id covers the whole plan; without it the
    // backend-local buffer_index does not name a buffer (see
    // BufferMemoryDescBytes).
    uint32_t backend_id = 0;
    // A write slot with no pages: the owner's GPU reads the source ranges
    // named in the commit straight into its tier.
    bool owner_pull = false;
  };

  // Per-entry outcome inside the Put pipeline; projected to `bool` at
  // BatchPut's return boundary (anything but kFailed is success).
  // `kAlreadyExists` (master- or peer-side dedup) is success-to-caller
  // but excluded from bandwidth metrics — no bytes on the wire.
  // Aggregates all SUCCESS_* / FAILED_* variants of
  // AllocateOutcome / proto AllocateSlotOutcome into 3 buckets;
  // the specific failure reason is logged at the call site, not propagated.
  enum class PutEntryOutcome { kFailed, kSucceeded, kAlreadyExists };

 private:
  // BatchExists, or with `lease` false BatchContains.
  std::vector<bool> ExistsInPool(const std::vector<std::string>& keys, bool lease);
  // Whether this node's lookups lease what they find: not in the master mode.
  bool LookupsLease() const;
  PoolClientConfig config_;
  std::shared_ptr<PoolPlatform> platform_;
  std::atomic<bool> initialized_{false};

  // Sample every instrumented component on this node — each registered storage
  // backend, plus the transfer engine — and ship the result.  With a master it
  // is registered as a MasterClient metrics provider and runs on that client's
  // metrics thread; without one it runs on local_metrics_thread_ below.  Either
  // way it is a tick, never a data-plane path.
  //
  // There is no per-component code here and no place to add any: a component is
  // a MetricSource, the labels that identify it come from Tier() plus the
  // registry instance name, and MetricPublisher does the differencing. That makes a new backend
  // or a new transfer engine visible in Grafana without touching this file.
  void PublishComponentMetrics();

  // What a master derives from this node's heartbeats -- per-tier capacity,
  // live key counts, logical-tier eligibility, the client count -- published
  // directly when there is no master to derive it.  Same metric names and
  // labels as the master emits, so the same panels read either deployment.
  void PublishNodeStateGauges();

  // Creates at zero every counter the data path writes directly (the
  // per-traffic byte counters, ranged install failures), once, before any
  // traffic.  Those are written on the event itself, so without this a series
  // would be born holding its first event and rate()/increase() would never
  // see it.
  void SeedEventCounters();

  // Holds the delta baselines for every component published above, keyed by
  // (component, metric, labels).  Touched once per tick; the counters
  // themselves live in the components.
  MetricPublisher metric_publisher_;

  std::unique_ptr<MasterClient> master_client_;

  // Where this node's metrics go.  Points at master_client_ when this node has
  // a master, otherwise at config_.metric_sink (a PrometheusMetricSink owned by
  // whoever built this client), and is null when neither exists — the case
  // where metrics are measured and discarded.  Never owns.
  MetricSink* metric_sink_ = nullptr;

  // Drives PublishComponentMetrics() when there is no MasterClient whose
  // metrics thread could.  Started by Init only when metric_sink_ is set and
  // master_client_ is not; joined by Shutdown before the components it samples
  // are torn down.  Interval comes from UMBP_METRICS_REPORT_INTERVAL_MS, the
  // same knob the master-backed path uses, so the two tick alike.
  void LocalMetricsLoop();
  void StartLocalMetricsReporting();
  void StopLocalMetricsReporting();

  std::thread local_metrics_thread_;
  std::atomic<bool> local_metrics_running_{false};
  std::mutex local_metrics_mu_;
  std::condition_variable local_metrics_cv_;
  uint64_t local_metrics_interval_ms_ = 1000;

  // ---- the periodic activity summary ------------------------------------
  // One INFO line per window saying what this process offloaded, loaded,
  // evicted, promoted and demoted.  Deliberately NOT tied to the metrics tick
  // above: that one exists only when there is somewhere to publish (a master,
  // or a local Prometheus endpoint), and the deployments where this summary
  // earns its keep are exactly the ones with neither.  It therefore runs in
  // every deployment, on its own much slower timer.
  //
  // Cadence: UMBP_SUMMARY_INTERVAL_MS, default 60000, 0 disables.  Joined by
  // Shutdown before the backends it samples are destroyed, with a final render
  // so a short run still reports what it did.
  void ActivitySummaryLoop();
  void StartActivitySummary();
  void StopActivitySummary();
  // Reads every backend's cumulative counters plus the pool's transition
  // totals.  Cheap and lock-light — SampleMetrics() is relaxed atomic loads —
  // but still a tick, never a data-plane path.
  ActivitySnapshot CollectActivitySnapshot() const;
  void EmitActivitySummary(double window_seconds);

  ActivitySummary activity_summary_;
  std::thread summary_thread_;
  std::atomic<bool> summary_running_{false};
  std::mutex summary_mu_;
  std::condition_variable summary_cv_;
  uint64_t summary_interval_ms_ = 60000;
  std::chrono::steady_clock::time_point summary_last_;

  // Every storage medium live on this node.  Owned here because PoolClient is
  // the natural lifetime anchor for the per-process IO engine + backend pools.
  // MasterClient borrows it for heartbeat aggregation; default_pool_ borrows it
  // for logical placement and peer/local dispatch.
  BackendRegistry registry_;
  std::shared_ptr<KvIndexerReporter> kv_indexer_;

  // The implicit default logical pool. It borrows registry_, owns placement
  // state and policy, and is the dispatch surface for local and peer RPC paths.
  std::unique_ptr<PeerPool> default_pool_;
  std::unique_ptr<benchmark::WorkloadTraceRecorder> workload_recorder_;

  // Legacy default tier, cached from the first configured backend. Read by
  // re-cache paths that do not yet carry a PoolPolicy decision.
  TierType medium_ = TierType::DRAM;

  std::unique_ptr<PeerServiceServer> peer_service_;

  // The one byte-moving path (design doc §4).  PoolClient owns the engine;
  // backends receive it narrowed to MemoryRegistrar at Init, so they can
  // publish endpoints but cannot transfer.
  //
  // `peers_` (below) is the control-plane half of talking to another node —
  // the gRPC stub.  `peer_directory_` is the TRANSPORT half, and it is a
  // non-owning pointer to the sub-engine that implements PeerDirectory, not to
  // a concrete engine type: adding a second remote transport means implementing
  // that interface, not editing this file.  Null when this node has no remote
  // transport configured, in which case only local transfers are servicable.
  std::unique_ptr<TransferEngine> transfer_engine_;
  PeerDirectory* peer_directory_ = nullptr;

  // Lazy peer connections (one per remote node).  Purely control plane since
  // Phase 6: the peer's engine desc and buffer descriptors moved into
  // MoriIoEngine, which is the layer that uses them.
  struct PeerConnection {
    std::string node_id;
    std::string peer_address;
    std::unique_ptr<void, void (*)(void*)> peer_stub{nullptr, +[](void*) {}};
    // Guards first-contact connection setup (stub creation + engine/buffer-desc
    // hydration via GetPeerInfo) in EnsurePeerServiceConnection.
    std::mutex conn_mutex;
  };
  std::mutex peers_mutex_;
  std::unordered_map<std::string, std::unique_ptr<PeerConnection>> peers_;

  // Caller MUST NOT hold peers_mutex_; this helper acquires it.
  PeerConnection& GetOrConnectPeer(const std::string& node_id, const std::string& peer_address);

  bool EnsurePeerServiceConnection(PeerConnection& peer);

  // Endpoint for a caller-supplied buffer, plus the offset of `ptr` within it:
  // the registered region when RegisterMemory pinned it (zero copy, ref covers
  // the whole region), otherwise a plain host-bytes ref at offset 0 that the
  // engine will stage through its own bounce buffer.
  //
  // One ref instead of the old optional<MemoryDesc> + use_staging + staging
  // offset triple, because whether a transfer needs staging is the transfer
  // layer's decision, not the client's.
  std::pair<TransferRef, uint64_t> UserBufferRef(void* ptr, size_t size) const;
  TransferRef LocalUserBytes(void* ptr, size_t size) const;
  int PreferredNumaNodeFor(void* ptr, size_t size) const;
  int SourceDeviceFor(const void* ptr, size_t size) const;
  // The NUMA node a write's source lives on: its GPU's, or the node its registered
  // host region was placed on; -1 when unknown.
  int SourceNumaHint(const void* src, size_t size) const;
  std::unordered_map<int, int> gpu_to_numa_;

  // Zero-copy registered memory regions, kept sorted by `base`.
  //
  // Sorted because a ranged call looks one up PER RANGE, and a layer-wise
  // reader carries thousands of ranges against a caller that registered one
  // buffer per layer -- a linear scan makes that quadratic.  Shared, because
  // those lookups are reads and every rank on the node shares this client.
  struct RegisteredRegion {
    void* base;
    size_t size;
    TransferRef ref;
    // This registration made the host region addressable from a GPU, and so
    // must take that back when it ends.
    bool host_gather = false;
  };
  // Whether caller host memory is made GPU-addressable so the UALink fabric
  // can carry it.
  bool FabricHostEndpoints() const;
  // The fabric is the only transport: no arena and no RDMA to fall back on.
  bool FabricStrict() const;
  // Whether a range is registered memory the fabric carries directly, with no
  // bounce or assembly copy on this node.
  bool RangeGoesDirect(const void* ptr, size_t size) const;
  // Whether a range is registered, fabric-exportable HBM, which a GPU on
  // another tray can read or write with no copy on this one.
  bool RangeIsExportable(const void* ptr, size_t size) const;
  std::atomic<uint64_t> owner_pull_bytes_{0};
  std::atomic<uint64_t> owner_push_bytes_{0};
  BytesHookForTest put_tamper_;  // SetPutTamperForTest
  BytesHookForTest get_tamper_;  // SetGetTamperForTest
  mutable std::shared_mutex registered_mem_mutex_;
  std::vector<RegisteredRegion> registered_regions_;

  // The region covering [ptr, ptr+size), or null.  Caller holds
  // registered_mem_mutex_; the returned pointer is valid only under that lock.
  // Exposed separately from FindRegisteredMemory so a batch can take the lock
  // once and then resolve every range under it.
  const RegisteredRegion* FindRegisteredRegionLocked(const void* ptr, size_t size) const;

  // The registered ref covering [ptr, ptr+size) plus the offset of ptr within
  // it, or nullopt when the region was never registered.
  std::optional<std::pair<TransferRef, size_t>> FindRegisteredMemory(const void* ptr,
                                                                     size_t size) const;

  // Single-attempt outcome from a peer call; mapped to PutEntryOutcome
  // by the caller (Partition / Allocate).
  enum class PutAttemptOutcome { kSuccess, kSuccessAlreadyExists, kRetry, kFatal };

  // `checksum`: the object's ObjectChecksum, checked at commit and stored.
  PutAttemptOutcome ExecuteLocalPut(const std::string& key, const void* src, size_t size,
                                    TierType tier, const std::string& logical_tier = {},
                                    std::optional<uint32_t> checksum = {});

  // ---- End-to-end checksums (PoolClientConfig::verify_crc) ----
  //
  // The ObjectChecksum of a caller's object given as its pieces in object
  // order; a piece in GPU memory is copied through pinned host memory first
  // (device_checksum.h).  Empty when checksums are off, or when a GPU piece
  // cannot be read: the object then goes without one.
  std::optional<uint32_t> CallerChecksum(
      const std::string& key, const std::vector<std::pair<const void*, size_t>>& pieces) const;
  // CallerChecksum of each whole contiguous object, in parallel.
  std::vector<std::optional<uint32_t>> CallerChecksums(const std::vector<std::string>& keys,
                                                       const std::vector<const void*>& srcs,
                                                       const std::vector<size_t>& sizes) const;

  // Resolve `keys` through the PeerPool. On return holders[i] is the
  // backend that owns keys[i] (nullptr when nothing here does) and, when it is
  // non-null, resolutions[i] is that backend's entry.  Both are sized to
  // keys.size(); `candidates` selects which indices are asked about, so a
  // caller can skip entries it has already rejected.
  //
  // `resolutions` may be null for a caller that only needs to know WHETHER a
  // key is here -- an Exists does, and materializing an entry per key costs it
  // a pages vector and a descs vector it never reads (measured 6-15%).
  //
  // One pool batch preserves placement/read-order, tier touches, and promotion
  // semantics while avoiding one resolve call per key.
  // `dst_is_device` answers, for an ORIGINAL key index, whether that key's
  // destination is device memory -- the only place a file ref can be read.
  // Empty (the default) means the caller cannot consume a file ref at all, so
  // none is requested and every key resolves onto staged pages.
  //
  // Each hit's bytes stay put while its resolutions[i].hold lives.  `busy`
  // receives the candidates a staged medium left for a later call while
  // serving others; without it, or when nothing was served, they are misses.
  // `extents` (parallel to `keys`, or null) lets a staging medium publish only
  // what each reader touches (ResolvedEntry::covered_offset / covered_size).
  void ResolveLocalBatch(const std::vector<std::string>& keys,
                         const std::vector<size_t>& candidates,
                         std::vector<MediumBackend*>* holders,
                         std::vector<ResolvedEntry>* resolutions,
                         const std::function<bool(size_t)>& dst_is_device = {},
                         std::vector<size_t>* busy = nullptr,
                         const std::vector<ObjectExtent>* extents = nullptr);

  // One TransferItem per page between a caller buffer and `backend`'s own
  // buffers.  `to_backend` is Put (user -> pages), false is Get (pages -> user).
  // False when the backend publishes no in-process endpoint for a referenced
  // buffer — that medium cannot serve the access here, and the caller routes
  // elsewhere rather than reporting a miss.
  bool BuildLocalPageTransfers(MediumBackend* backend, const std::vector<PageLocation>& pages,
                               uint64_t page_size, void* user, size_t size, bool to_backend,
                               std::vector<TransferItem>* items);

  // ---- ranged I/O internals ----

  // The route-first arm of BatchGetRanges: one BatchRouteGet over every key,
  // before anything is served.  `route_sink` is the optional phase timer.
  // False means the routing RPC failed.
  bool RouteAllRangesUpFront(const std::vector<std::string>& keys, double* route_sink,
                             std::vector<std::optional<RouteGetResult>>* preroutes);

  // Routes for the keys BatchGetRanges' local phase missed, parallel to
  // `missed`.  Issues the RPC under local_first; under the route-first arm it
  // projects phase 0's `preroutes` instead, so that arm costs one routing RPC
  // rather than two.  False means the routing RPC failed.
  bool RouteMissedRanges(const std::vector<std::string>& route_keys,
                         const std::vector<size_t>& missed,
                         const std::vector<std::optional<RouteGetResult>>& preroutes,
                         double* route_sink, std::vector<std::optional<RouteGetResult>>* routes);

  // The ranged counterpart of BuildLocalPageTransfers, and the only place the
  // object-range -> page-range mapping lives.  Emits one TransferItem per
  // (range x page) intersection; the engines coalesce adjacent ones back into
  // single copies while planning, so a range spanning N contiguous pages costs
  // one copy, not N.  Every item carries `tag` = the caller's key index, so a
  // partial failure comes back per key rather than failing the batch.
  //
  // Appends to `items`; returns false if the medium publishes no endpoint for a
  // referenced buffer, or a range falls outside the stored object.
  //
  // `classify_sink`, when non-null, accumulates the seconds spent classifying
  // the caller's range pointers.  That cost scales with ranges rather than
  // keys, so it is reported as its own phase; null makes it inert.
  bool BuildLocalRangeTransfers(MediumBackend* backend, const std::vector<PageLocation>& pages,
                                uint64_t page_size, uint64_t stored_size,
                                const std::vector<ObjectRange>& ranges, bool to_backend, size_t tag,
                                std::vector<TransferItem>* items, double* classify_sink = nullptr);

  // The file-ref counterpart of BuildLocalRangeTransfers, for a medium that
  // published a range of its own storage instead of staged pages.
  bool BuildLocalFileRangeTransfers(const TransferRef& file_ref,
                                    const std::vector<ObjectRange>& ranges, size_t tag,
                                    std::vector<TransferItem>* items);

  // Copy between one contiguous host object and a set of caller ranges, through
  // the transfer engine so a device-resident caller buffer is handled by
  // HbmCopyEngine rather than memcpy'd.  Used for the scratch arena, which is
  // not a medium and so has no PageLocations to map.
  bool CopyContiguousToRanges(const void* src, size_t object_size,
                              const std::vector<ObjectRange>& ranges);
  // Same, but for a source the backend already described.  A medium slot is
  // NOT necessarily host memory -- an HBM pool's BufferRef carries a device
  // pointer -- so it has to keep the ref's loc/device rather than be re-wrapped
  // as host bytes, or the engine picks the wrong copy direction.
  bool CopyContiguousToRanges(const TransferRef& src, uint64_t src_base, size_t object_size,
                              const std::vector<ObjectRange>& ranges);

  // Item builders for ranged <-> contiguous copies.  They append to `items`
  // instead of transferring, so a caller with MANY objects can issue ONE
  // Transfer for all of them.
  //
  // This is the difference between the local and remote ranged paths, and it
  // was worth ~65% of remote transfer time: ExecuteLocalPutRangesBatch
  // accumulates every request's items and transfers once, while the remote
  // arena loop used to copy per key -- one blocking transfer, one kernel
  // launch and one hipStreamSynchronize EACH.  Measured on an
  // 8-rank embedded deployment: 369 transfers carrying 369 segments, 14.5 us
  // apiece, of which only ~5 us was the copy.
  //
  // `tag` is the caller's key index; a failure comes back through
  // Transfer's failed_tags so one bad object does not fail the batch.
  // `dst` is a REF plus a base offset rather than a raw pointer so the arena
  // caller can name the whole registered arena once instead of one ref per
  // slice; see BuildContiguousToRangesItems for what that costs when it does
  // not happen.
  bool BuildRangesToContiguousItems(const std::vector<ObjectRange>& ranges, const TransferRef& dst,
                                    uint64_t dst_base, size_t object_size, size_t tag,
                                    std::vector<TransferItem>* items);
  bool BuildContiguousToRangesItems(const TransferRef& src, uint64_t src_base, size_t object_size,
                                    const std::vector<ObjectRange>& ranges, size_t tag,
                                    std::vector<TransferItem>* items);

  // One locally-routed ranged put.  `result_index` is the caller's key index,
  // which is what gets written back into the results vector.
  struct LocalRangeWriteRequest {
    size_t result_index = 0;
    const std::string* key = nullptr;
    size_t object_size = 0;
    std::vector<ObjectRange> ranges;
    TierType tier = TierType::UNKNOWN;
    std::string logical_tier;
    std::optional<uint32_t> checksum;  // as BatchPutItem::checksum
  };

  // Allocate a slot per request, write the ranges straight into its pages, and
  // commit.  No assembly buffer: the ranges are written where they belong.
  //
  // Batched across keys deliberately.  Every request's items go into ONE
  // transfer, so a batch of GPU-sourced puts becomes a single gather kernel
  // instead of one per key — the difference the kernel exists to make.  Slots
  // are held allocated across the transfer and committed or aborted per key
  // afterwards, keyed off the engine's failed tags.
  //
  // Ranges must already have been validated as tiling their object.
  //
  // `committed_bytes`, when non-null, accumulates the bytes this call actually
  // wrote.  Deliberately not derivable from `results`: a key already present in
  // the medium reports success without moving anything, and crediting it would
  // inflate the bandwidth histogram.
  //
  // `sinks`, when non-null, attributes the call's time to phases; see
  // RangedPhaseSinks.  Its members are independently nullable too, and a null
  // one costs nothing -- that is what keeps this off the hot path when the
  // ranged debug switch is off.
  void ExecuteLocalPutRangesBatch(const std::vector<LocalRangeWriteRequest>& requests,
                                  std::vector<bool>* results, double* committed_bytes = nullptr,
                                  const RangedPhaseSinks* sinks = nullptr);
  // After a successful remote DRAM fetch, if cache_remote_fetches is enabled and
  // the admission gate admits the block, enqueue it for asynchronous install into
  // this node's local DRAM tier (see ReCacheWorkerLoop). The install (DRAM
  // Allocate + copy + Commit→KvEvent::ADD publish) happens OFF the Get critical
  // path so it does not add latency to concurrent Gets. Idempotent
  // (kSuccessAlreadyExists) and best-effort: the queue is bounded and drops on
  // full; failure does not affect the returned Get result.
  // `checksum`: what the read was checked against, which the install's commit
  // checks the copied bytes against in turn.
  void MaybeReCacheAfterRemote(const std::string& key, const void* src, size_t size,
                               std::optional<uint32_t> checksum = {});

  // After a remote RANGED read served `fetched_bytes` of `object_size`, queue a
  // background pull of the WHOLE object into this node's medium, so the next
  // read of the key is a local hit instead of another trip to the peer.
  //
  // Why this exists at all: a ranged read holds only the caller's spans, so
  // MaybeReCacheAfterRemote — which installs the buffer it is handed — has
  // nothing legal to install.  Locality has to be rebuilt from the peer.
  //
  // Skipped when this call already covered the object (`fetched_bytes ==
  // object_size`): the whole-object reader would otherwise pull every object
  // twice, once for itself and once for a cache it just filled.
  //
  // Best-effort in every direction: gated by cache_remote_range_fetches = whole_and_partial and the
  // re-cache admission policy, deduplicated against both the queue and this
  // node's medium, bounded, and silent on failure.  It never runs on, and never
  // blocks, the read that scheduled it.  True if a pull was queued.
  bool MaybePrefetchWholeObject(const std::string& key, size_t object_size,
                                const RouteGetResult& route);
  // Queues the pull with no admission check; false if not queued.
  bool QueueWholeObjectPull(const std::string& key, size_t object_size,
                            const RouteGetResult& route);
  // The other half of the same decision: the arena slice already holds the
  // whole object (the caller's ranges tiled it in order), so locality costs one
  // local copy instead of a second trip to the peer.  Synchronous because the
  // slice is live only until the next sub-batch reuses it.  Mutually exclusive
  // with MaybePrefetchWholeObject — exactly one runs per fetched key.  True if
  // this call committed the object.
  bool MaybeInstallCompleteArenaObject(const std::string& key, const void* arena_slice,
                                       size_t object_size, std::optional<uint32_t> checksum = {});
  // The mode this node runs with; see CacheRemoteRangeFetches.
  CacheRemoteRangeFetches CacheRemoteRangeFetchesMode() const;
  // The two locality paths are gated separately, because they do not cost the
  // same thing.
  //
  // Landing the object in this node's medium when it is ALREADY IN HAND -- the
  // arena slice is the whole object, or the peer can write straight into a slot
  // -- costs nothing on the wire, only capacity.  Every mode but none keeps it.
  bool CanInstallLocally() const;
  // Fetching the object a SECOND time in the background costs up to one extra
  // copy of it on the wire.  Only whole_and_partial does that, sized by the re-cache
  // admission policy.
  bool LocalityPrefetchAdmits(size_t object_size) const;
  // Background worker that drains recache_queue_ and performs the DRAM install
  // via ExecuteLocalPut. Started in Init (when cache_remote_fetches), stopped in
  // Shutdown before peer_alloc_ is torn down.
  void ReCacheWorkerLoop();

  // Async re-cache install queue. MaybeReCacheAfterRemote copies the block bytes
  // into a job here (the source buffer is not owned past the Get return), and the
  // worker thread installs it. Bounded to keep memory + publish churn in check.
  // Two shapes share one queue and one worker so they also share its lifecycle,
  // its bound and its drain-on-shutdown:
  //   bytes != nullptr  -> install this buffer (MaybeReCacheAfterRemote)
  //   bytes == nullptr  -> pull the object from `route` first
  //                        (MaybePrefetchWholeObject)
  struct ReCacheJob {
    struct BufferDeleter {
      std::shared_ptr<PoolPlatform> platform;
      HostBufferHandle buffer;
      void operator()(char*) {
        if (platform) platform->FreeHost(buffer);
      }
    };
    std::string key;
    std::unique_ptr<char[], BufferDeleter> bytes{nullptr, BufferDeleter{}};
    size_t size = 0;
    std::optional<RouteGetResult> route;
    std::optional<uint32_t> checksum;  // of `bytes`, from the read that fetched them
  };
  // Pull whole objects from their peers straight into freshly allocated local
  // slots and commit them.  Peer pages and medium pages are both registered
  // host memory, so this is RDMA with no bounce buffer and no memcpy — unlike
  // the ReCacheJob path, which has to carry a heap copy of the bytes.
  //
  // BATCHED deliberately, and it has to be.  Per key the fixed cost is a peer
  // resolve RPC plus an RDMA submit/wait; done one at a time on this single
  // worker thread that cost is paid once per key, and for small objects it
  // dominates the bytes so thoroughly that the worker cannot keep up with the
  // reader — the prefetch then loses more races than it wins and the whole
  // feature turns negative.  Batching amortises the resolve over every key
  // routed to the same peer and gives the engine one large scatter-gather to
  // post.
  //
  // Best-effort per key: already-local keys are dropped before allocating (the
  // alternative wastes a whole object of wire), and any key whose allocation or
  // transfer fails is aborted without affecting the others.
  void FetchWholeObjectsIntoMedium(std::vector<ReCacheJob>& jobs);

  std::deque<ReCacheJob> recache_queue_;
  std::mutex recache_mutex_;
  // Keys with a whole-object pull already queued or running.  A layer-wise
  // reader names the same key once per layer group, so without this every group
  // that misses locally would queue another pull of bytes already in flight.
  std::unordered_set<std::string> prefetch_inflight_;

  // One caller-owned ranged scratch buffer, split into equal shards that are
  // leased independently.  Only the remote half of a ranged operation takes a
  // shard — keys served by this node's own medium never touch an arena and stay
  // fully concurrent.
  //
  // Separate GET and PUT arenas, so a remote ranged GET and a remote ranged PUT
  // run concurrently — the load/offload overlap sglang's direct linker wants.
  //
  // Why shards and not one lock: every rank on a node shares one standalone
  // server process, hence one PoolClient and one arena.  With a single mutex TP8
  // made 7 of 8 remote ranged GETs wait, measured at 84–87% of call time (`lock=`
  // in the UMBP_RANGED_CALL_DEBUG summary).  Shards split the SAME allocation, so
  // a larger count means smaller shards and more arena rounds per call — raise
  // UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES alongside it.
  class ScratchArena {
   public:
    // Non-owning: the buffer belongs to the caller (DistributedClient).  A shard
    // count of 0 or 1 keeps the original single-arena behaviour.
    void Reset(void* base, size_t bytes, size_t shards, int numa_node = -1);
    size_t ShardBytes() const { return shard_bytes_; }
    char* Base() const { return base_; }
    size_t Bytes() const { return bytes_; }
    // The node the buffer was placed on; -1 when it was not placed by node.
    int NumaNode() const { return numa_node_; }

    // Holds a shard for its lifetime and gives it back on destruction, so every
    // early exit out of an arena loop releases it.
    class Lease {
     public:
      Lease() = default;
      Lease(ScratchArena* owner, size_t index, size_t count, char* base)
          : owner_(owner), index_(index), count_(count), base_(base) {}
      Lease(const Lease&) = delete;
      Lease& operator=(const Lease&) = delete;
      Lease(Lease&& other) noexcept { *this = std::move(other); }
      Lease& operator=(Lease&& other) noexcept {
        if (this != &other) {
          if (owner_ != nullptr) owner_->Release(index_, count_);
          owner_ = other.owner_;
          index_ = other.index_;
          count_ = other.count_;
          base_ = other.base_;
          other.owner_ = nullptr;
          other.base_ = nullptr;
        }
        return *this;
      }
      ~Lease() {
        if (owner_ != nullptr) owner_->Release(index_, count_);
      }
      char* base() const { return base_; }

     private:
      ScratchArena* owner_ = nullptr;
      size_t index_ = 0;
      size_t count_ = 0;
      char* base_ = nullptr;
    };

    // Blocks until a shard is free, and until no AcquireAll is queued.  Empty
    // lease if Reset never got a usable buffer; the caller rejects that upstream.
    Lease Acquire();

    // Blocks until EVERY shard is free, then leases the whole buffer.  Sharding
    // must not shrink what a call can serve, so a call needing more than a shard
    // takes the arena exclusively rather than failing.
    Lease AcquireAll();

   private:
    void Release(size_t index, size_t count);
    // Drop an admitted waiter from the arrival queue.
    void Forget(uint64_t ticket);

    std::mutex mutex_;
    std::condition_variable cv_;
    // One arrival-ordered queue of everything not yet admitted, which is what
    // makes both directions starvation-free:
    //   * a shard waiter enters once no EXCLUSIVE waiter arrived ahead of it
    //     and a shard is free -- so consecutive shard waiters still run
    //     concurrently, which is the whole point of sharding;
    //   * an exclusive waiter enters once it is the oldest waiter of EITHER
    //     kind and every shard is free.
    // Each is then blocked only by arrivals older than itself, and those are
    // finite, so neither side can be passed over indefinitely.  Recording only
    // one of the two kinds gets this wrong in whichever direction is left
    // invisible.  An uncontended Acquire never touches the queue.
    uint64_t next_ticket_ = 0;
    std::deque<std::pair<uint64_t, bool>> waiters_;  // (ticket, is_exclusive)
    std::vector<char*> bases_;
    // Not vector<bool>: this is written under the mutex and read by index, and
    // the proxy-reference specialisation buys nothing at these sizes.
    std::vector<uint8_t> busy_;
    size_t shard_bytes_ = 0;
    char* base_ = nullptr;
    size_t bytes_ = 0;
    int numa_node_ = -1;
  };

  // PoolClientConfig::ranged_{get,put}_scratch, held by pointer because an
  // arena owns a mutex.
  std::vector<std::unique_ptr<ScratchArena>> ranged_get_scratch_;
  std::vector<std::unique_ptr<ScratchArena>> ranged_put_scratch_;
  // The arena a remote ranged call stages through, given its first caller
  // buffer: the one on that buffer's NUMA node, else the first; null when the
  // direction has none.  Its RDMA leg then uses that node's NICs, and the copy
  // between the arena and a GPU stays on the GPU's socket.
  ScratchArena* RangedArenaFor(bool get, const void* caller_buffer);
  std::condition_variable recache_cv_;
  std::thread recache_worker_;
  bool recache_stop_ = false;
  size_t recache_queue_max_ = 1024;

  // Outcome counts for the local-tier admission path, reported by the periodic
  // activity summary.  These replaced per-key DEBUG lines at each of these
  // sites: every one of them is a best-effort give-up that leaves the read it
  // was helping perfectly correct, so the only way to see one was to turn on a
  // level that prints a line per key and changes the timing of the thing being
  // measured.  Relaxed atomics — read once per summary window, sampled from
  // another thread, never correctness state.
  struct ReCacheCounters {
    std::atomic<uint64_t> admitted{0};
    std::atomic<uint64_t> rejected{0};
    std::atomic<uint64_t> queue_full{0};
    std::atomic<uint64_t> alloc_failed{0};
    std::atomic<uint64_t> installed{0};
    std::atomic<uint64_t> already_present{0};
    std::atomic<uint64_t> install_failed{0};
    std::atomic<uint64_t> prefetched{0};
    std::atomic<uint64_t> fragmented{0};
  };
  ReCacheCounters recache_stats_;

  // ---- Remote single-flight (config_.remote_single_flight) ----
  // One whole-object pull per key per node.  The first BatchGetRanges that would
  // pull a remote key into a local slot leads: it registers an episode, pulls,
  // commits and then finishes the episode.  A concurrent call that wants the
  // same key joins instead, waits for the episode AFTER its own work is done
  // (so it never holds an arena lease or an unfinished episode of its own while
  // waiting), and then reads the key again, locally if the leader's commit
  // landed.
  struct RemoteFetchEpisode {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
  };
  using LedEpisodes = std::vector<std::pair<std::string, std::shared_ptr<RemoteFetchEpisode>>>;
  // Caller key indices a BatchGetRanges call left for ServeRangedFollowers,
  // with the episode each waits on (null: already local, nothing to wait for).
  struct RangedFollowers {
    std::vector<size_t> indices;
    std::vector<std::shared_ptr<RemoteFetchEpisode>> episodes;
  };
  struct SingleFlightCounters {
    std::atomic<uint64_t> lead{0};
    std::atomic<uint64_t> joined{0};
    std::atomic<uint64_t> already_local{0};
    std::atomic<uint64_t> served_local{0};
    std::atomic<uint64_t> refetched{0};
    std::atomic<uint64_t> timed_out{0};
  };
  std::mutex remote_inflight_mutex_;
  std::unordered_map<std::string, std::shared_ptr<RemoteFetchEpisode>> remote_inflight_;
  SingleFlightCounters single_flight_stats_;

  // See RangedReadActivity.  Accumulated per call and added once.
  struct RangedReadCounters {
    std::atomic<uint64_t> local_whole{0};
    std::atomic<uint64_t> local_partial{0};
    std::atomic<uint64_t> remote_whole{0};
    std::atomic<uint64_t> remote_partial{0};
    std::atomic<uint64_t> remote_whole_bytes{0};
    std::atomic<uint64_t> remote_partial_bytes{0};
    std::atomic<uint64_t> copied_from_slot{0};
    std::atomic<uint64_t> copied_from_arena{0};
    std::atomic<uint64_t> prefetch_queued{0};
    std::atomic<uint64_t> prefetch_pulled{0};
    std::atomic<uint64_t> prefetch_pulled_bytes{0};
  };
  RangedReadCounters ranged_read_stats_;

  struct BatchPutItem {
    size_t index;
    const std::string* key;
    const void* src;
    size_t size;
    RoutePutResult route;
    // The writer's NUMA node when `src` is a staging copy; -1 lets the slot
    // request derive it from `src`.
    int numa_hint = -1;
    // Set instead of `src` for a ranged write sent straight from the caller's
    // own ranges, which tile the object: no assembly copy on this node.
    const std::vector<ObjectRange>* ranges = nullptr;
    // The writer's ObjectChecksum, taken over the caller's bytes before any
    // copy (an assembly into the arena included); sent with the commit.
    std::optional<uint32_t> checksum;
  };
  // Whether everything this write sends is fabric-exportable HBM.
  bool SourceIsExportable(const BatchPutItem& item) const;
  // One byte range of a stored object, named by the caller.
  struct ByteSpan {
    size_t object_offset = 0;
    size_t size = 0;
  };

  struct BatchGetItem {
    size_t index;
    const std::string* key;
    void* dst;
    size_t size;  // the OBJECT's stored size — what the peer must report
    // Ranged reads move only `spans` and land them packed at `dst`, so the
    // bytes written are the span total rather than the object size.  Both
    // fields default to the whole-object behaviour, which is what plain
    // BatchGet wants and why it needs no changes.
    size_t dst_bytes = 0;                          // 0 => size
    const std::vector<ByteSpan>* spans = nullptr;  // null/empty => whole object
    // Pre-resolved destination, used instead of `dst` when set.  UserBufferRef
    // only knows regions registered through PoolClient::RegisterMemory, so a
    // destination inside a medium backend's own pool — which is RDMA-reachable
    // but was never handed to RegisterMemory — has to be named by the ref the
    // backend publishes.  Locality prefetch writes straight into a medium slot
    // and is the only user.
    const TransferRef* dst_ref = nullptr;
    uint64_t dst_ref_offset = 0;
    // Set with `spans` for a ranged read that lands each span straight in the
    // caller's own range, one destination per span, instead of packed at `dst`.
    const std::vector<void*>* range_dsts = nullptr;
    RouteGetResult route;

    size_t DstBytes() const { return dst_bytes != 0 ? dst_bytes : size; }
    bool Ranged() const { return spans != nullptr && !spans->empty(); }
  };

  // Routing plan for one BatchGet: which keys go to which target.  Pure
  // grouping — no IO is issued here.  Remote reads go through the batched RDMA
  // path (remote_groups, keyed by peer node_id); self-target reads are
  // deferred (collected as indices) so ExecuteBatchGetPlan can place them
  // inside the remote-DRAM in-flight window when overlapping.
  // What a key that no PEER can serve should fall back to.  Route-first has not
  // looked locally yet, so an unroutable or self-routed key still deserves a
  // local read.  Local-first has already asked every medium on this node, so the
  // same key must be dropped -- sending it back would re-resolve a key just
  // proven absent, which is the per-key cost ServeLocalBatchGet exists to avoid.
  enum class LocalFallback { kAllow, kSkip };

  struct BatchGetPlan {
    std::unordered_map<std::string, std::vector<BatchGetItem>> remote_groups;
    std::vector<size_t> local_indices;
  };

  // Pure grouping for one BatchPut (no IO, no local put executed; mirrors
  // BatchGetPlan).  local_items hold full items (not bare indices) so the
  // deferred local memcpy keeps its route tier.
  struct BatchPutPlan {
    std::unordered_map<std::string, std::vector<BatchPutItem>> remote_groups;
    std::vector<BatchPutItem> local_items;
  };

  // Group a BatchPut's routes into a BatchPutPlan; master-side dedup and
  // zero-size skips are projected straight into *results.
  BatchPutPlan PartitionBatchPutTargets(const std::vector<std::string>& keys,
                                        const std::vector<const void*>& srcs,
                                        const std::vector<size_t>& sizes,
                                        const std::vector<std::optional<RoutePutResult>>& routes,
                                        std::vector<PutEntryOutcome>* results,
                                        const std::vector<int>* numa_hints = nullptr,
                                        const std::vector<std::optional<uint32_t>>* checksums =
                                            nullptr);
  // Execute a BatchPutPlan.  Zero-copy submits all peers (not waited), runs the
  // deferred local puts in that window, then waits all + commits; staging runs
  // per peer serially.  Writes per-key outcomes into *results.
  void ExecuteBatchPutPlan(const BatchPutPlan& plan, std::vector<PutEntryOutcome>* results);

  // Group a BatchGet's routes into a BatchGetPlan (no IO issued).  Mirrors
  // PartitionBatchPutTargets, but deliberately does NOT execute local reads:
  // ExecuteBatchGetPlan decides where the local reads run so they can overlap
  // the remote-DRAM RDMA in-flight window.
  BatchGetPlan PartitionBatchGetTargets(const std::vector<std::string>& keys,
                                        const std::vector<void*>& dsts,
                                        const std::vector<size_t>& sizes,
                                        const std::vector<std::optional<RouteGetResult>>& routes,
                                        LocalFallback fallback);

  // Route `indices` of `keys` and scatter the answers into *routes at their
  // ORIGINAL key index, leaving every other slot nullopt -- which is how
  // ComputeBatchBandwidthBytes already reads a missing route, and what lets one
  // partition pass serve both arms.  `exclude_self` is set by the caller that
  // has already tried this node's own media.  False means the RPC failed.
  bool RouteGetsInto(const std::vector<std::string>& keys, const std::vector<size_t>& indices,
                     bool exclude_self, std::vector<std::optional<RouteGetResult>>* routes);

  // ---- local-first get (PoolClientConfig::local_first) ----

  // Serve `indices` from this node's own media in one resolve and one transfer.
  // Hits go into *results; unservable keys are appended to *missed, which may be
  // null when the caller has no fallback left.  Shared by both BatchGet arms.
  void ServeLocalGets(const std::vector<std::string>& keys, const std::vector<void*>& dsts,
                      const std::vector<size_t>& sizes, const std::vector<size_t>& indices,
                      std::vector<bool>* results, std::vector<size_t>* missed);
  // One part of ServeLocalGets; returns the keys left for the next part.
  std::vector<size_t> ServeLocalGetPart(const std::vector<std::string>& keys,
                                        const std::vector<void*>& dsts,
                                        const std::vector<size_t>& sizes,
                                        const std::vector<size_t>& indices,
                                        std::vector<bool>* results, std::vector<size_t>* missed);

  // Whole-batch wrapper for the local-first arm: drops what cannot be served at
  // all, serves the rest, and returns the keys the master still has to route.
  std::vector<size_t> ServeLocalBatchGet(const std::vector<std::string>& keys,
                                         const std::vector<void*>& dsts,
                                         const std::vector<size_t>& sizes,
                                         std::vector<bool>* results);

  // Counter sink that tolerates a node publishing nowhere: with a master the
  // delta accumulates on the MasterClient and rides its flush tick, without one
  // it goes straight into the local metrics server, and with neither it is
  // dropped.
  void CountMetric(std::string name, std::string help, MetricSink::Labels labels, double delta);

  // Placement when there is no master to ask: this node is the only candidate,
  // so every key is routed to it on the medium it serves.  The put paths then
  // proceed exactly as they would for a master-issued self-route.
  void RouteAllPutsLocally(size_t count, std::vector<std::optional<RoutePutResult>>* routes) const;

  // Local/remote bandwidth histograms for one BatchGet.  A method rather than
  // an inline tail because local-first gives the call several exit points.
  void ObserveBatchGetBandwidth(const std::vector<bool>& results, const std::vector<size_t>& sizes,
                                const std::vector<std::optional<RouteGetResult>>& routes,
                                std::chrono::steady_clock::time_point call_start);
  // Execute a BatchGetPlan: local reads and the remote-DRAM submit/wait
  // arrangement.  Zero-copy remote DRAM submits all peers, runs local reads
  // INSIDE that submit..wait gap (so they overlap the DRAM wire), then waits
  // all peers.  Staging (non-zero-copy) runs per peer serially (submit ->
  // wait).  Reads the plan; writes per-key outcomes into *results.
  // `recache_remote=false` suppresses the asynchronous re-cache of remotely
  // fetched blocks.
  void ExecuteBatchGetPlan(const BatchGetPlan& plan, const std::vector<std::string>& keys,
                           const std::vector<void*>& dsts, const std::vector<size_t>& sizes,
                           std::vector<bool>* results, bool recache_remote = true);

  // The remote half of ExecuteBatchGetPlan: submit every peer, then wait every
  // peer.  Split out for the ranged path, whose plan has no local half by
  // construction (BatchGetRanges filters unroutable and self-routed keys out
  // before building it), so threading the keys/dsts/sizes the local half needs
  // would only pass three vectors nothing reads.
  // `in_flight_window`, when set, runs after every peer has been posted and
  // before any of them is waited on -- which is where local reads belong, so
  // they overlap the wire instead of following it.  A ranged plan has no local
  // half by construction and passes nothing.
  // `checksums`, when set (sized like `results`), gets each key's stored
  // checksum: for a read that landed the whole object, the one it was checked
  // against, which an install of those bytes commits with.
  void ExecuteRemoteBatchGetPlan(const BatchGetPlan& plan, std::vector<bool>* results,
                                 bool recache_remote,
                                 const std::function<void()>& in_flight_window = {},
                                 std::vector<std::optional<uint32_t>>* checksums = nullptr);
  // One place to say "this key was fetched but did not become local".  Every
  // way that can happen -- no slot, a slot that cannot be addressed as one run,
  // a refused commit, a background pull that never landed -- reports here, so
  // the counter measures the feature rather than one branch of it.
  void NoteRangedInstallFailure(size_t count = 1);

  // One key's share of one arena round: the spans to fetch, where they land in
  // the slice, and the caller buffers they are copied out to.  A key needs more
  // than one when its spans do not all fit at once.
  struct RangeFetchUnit {
    size_t original = 0;  // caller key index
    size_t object_size = 0;
    std::optional<RouteGetResult> route;
    std::vector<ByteSpan> spans;
    std::vector<ObjectRange> packed;  // caller pointer + slice-relative offset
    size_t bytes = 0;                 // == sum of spans
    // The slice is byte-for-byte the whole object, which happens when the
    // caller's ranges tile it in ascending order and it all fits in one unit.
    // The whole-object reader (one call for every layer) hits this; the
    // layer-wise reader never does.
    bool holds_whole_object = false;
  };

  // Serve whole-object ranged reads out of a fresh medium slot instead of the
  // arena.  Their span layout already equals the object, so the peer can write
  // straight into the slot: one copy instead of two, the arena stays free for
  // the readers that actually need it, and the arena mutex is never taken.
  // Committing the slot afterwards is the local install, for nothing.
  //
  // Returns the units it could not take -- no slot to be had, or a slot that is
  // not one contiguous run -- for the arena path to serve the ordinary way.
  // That fallback is decided here, on a cheap local allocation, and never after
  // a failed transfer: a transfer does not fail because of where it was
  // pointed, and retrying it elsewhere would only double the latency of a
  // failure the caller treats as fatal.
  // `remote_bytes` accumulates what this path pulled over the wire.  It has to
  // be reported here rather than by the arena loop, because a batch whose units
  // are all slot-served never reaches that loop -- and that is exactly the
  // shape this path exists to make fast, so leaving it out would blank the
  // bandwidth metric precisely where it matters.
  std::vector<RangeFetchUnit> ServeWholeObjectUnitsFromMedium(
      const std::vector<std::string>& keys, std::vector<RangeFetchUnit> units,
      std::unordered_map<size_t, bool>* unit_ok, double* remote_bytes);

  // `followers` null disables single-flight for the call (the follower re-read).
  std::vector<bool> BatchGetRangesImpl(const std::vector<std::string>& keys,
                                       const std::vector<std::vector<void*>>& dsts,
                                       const std::vector<std::vector<size_t>>& sizes,
                                       const std::vector<std::vector<size_t>>& src_offsets,
                                       RangedFollowers* followers);
  // Splits whole-object units into leaders (kept, episode registered in `led`)
  // and keys another call is pulling or that are already local (moved to
  // `followers` and out of `units` / `unit_ok`).
  void ClaimRemoteFetches(const std::vector<std::string>& keys, std::vector<RangeFetchUnit>* units,
                          std::unordered_map<size_t, bool>* unit_ok, LedEpisodes* led,
                          RangedFollowers* followers);
  void FinishRemoteEpisodes(LedEpisodes* led);
  void ServeRangedFollowers(const std::vector<std::string>& keys,
                            const std::vector<std::vector<void*>>& dsts,
                            const std::vector<std::vector<size_t>>& sizes,
                            const std::vector<std::vector<size_t>>& src_offsets,
                            const RangedFollowers& followers, std::vector<bool>* results);

  // Remote-only sibling of PartitionBatchGetTargets for ranged reads.  Each key
  // contributes one item carrying its arena slice, its span list, and the span
  // total.  Spans are passed by pointer rather than by value: the caller
  // already owns them for the whole call, and copying one small vector per key
  // per sub-batch is a heap allocation per key that buys nothing.  Both the
  // pointees and `keys` must outlive the returned plan.
  BatchGetPlan PartitionBatchGetRangeTargets(
      const std::vector<std::string>& keys, const std::vector<void*>& arena_slices,
      const std::vector<size_t>& object_sizes, const std::vector<size_t>& packed_bytes,
      const std::vector<const std::vector<ByteSpan>*>& spans,
      const std::vector<std::optional<RouteGetResult>>& routes);

  struct RemotePutEntry {
    size_t result_index;
    const BatchPutItem* item;
    SlotPlan plan;
    uint64_t slot_id;
    bool failed = false;
  };

  struct RemoteGetEntry {
    size_t result_index;
    const BatchGetItem* item;
    SlotPlan plan;
    // Which copy the peer resolved (0 = unstamped, nothing to check).
    uint64_t generation = 0;
    bool failed = false;
    // The object's stored checksum, as the resolve returned it.
    std::optional<uint32_t> checksum;
    // What landed did not match `checksum` (it was `landed_checksum`);
    // reported in ValidateReads.  `stale`: the peer then said the copy had
    // been replaced under the read, which explains the mismatch.
    bool checksum_mismatch = false;
    uint32_t landed_checksum = 0;
    bool stale = false;
  };

  bool AllocateRemotePutEntries(const std::vector<BatchPutItem>& items,
                                ::umbp::UMBPPeer::Stub* stub, std::vector<RemotePutEntry>* entries,
                                std::vector<uint64_t>* abort_slots,
                                std::vector<PutEntryOutcome>* results);
  // Build one TransferItem per page, tagged with the entry index.  Whether an
  // item ends up zero-copy or staged, and how items group into wire transfers,
  // are both the engine's business now — this only names endpoints.
  bool BuildRemotePutTransfers(std::vector<RemotePutEntry>& entries, const std::string& node_id,
                               std::vector<TransferItem>* items);
  void FinalizeRemotePutEntries(std::vector<RemotePutEntry>& entries,
                                std::vector<uint64_t>& abort_slots,
                                std::vector<PutEntryOutcome>* results,
                                ::umbp::UMBPPeer::Stub* stub);

  bool PrepareRemoteGetEntries(const std::vector<BatchGetItem>& items, PeerConnection& peer,
                               ::umbp::UMBPPeer::Stub* stub, std::vector<RemoteGetEntry>* entries,
                               std::vector<bool>* results);
  bool BuildRemoteGetTransfers(std::vector<RemoteGetEntry>& entries, const std::string& node_id,
                               std::vector<TransferItem>* items);
  void FinalizeRemoteGetEntries(std::vector<RemoteGetEntry>& entries, std::vector<bool>* results,
                                bool recache_remote);
  // Check-after-read: the peer's read lease is only a timer and may lapse
  // while the RDMA read runs, so ask it whether each copy read is still the one
  // it resolved.  Marks entries whose copy changed (or that cannot be
  // confirmed) failed, so they become misses instead of another key's bytes.
  void ValidateRemoteGetEntries(PeerConnection& peer, std::vector<RemoteGetEntry>& entries);

  // ---- End-to-end checksums, the reader's half ----
  //
  // A read that lands the whole object in object order -- a plain get, or a
  // ranged one whose single span is the object -- can check it, and does.  Any
  // other ranged read cannot, so it asks the owner to check its copy first.
  static bool LandsWholeObject(const BatchGetItem& item);
  // Check each landed whole-object entry against its checksum.  A mismatch is
  // failed (a miss) and flagged, for ValidateRemoteGetEntries to report.
  void CheckLandedRemoteGets(std::vector<RemoteGetEntry>& entries);
  // After ValidateRemoteGetEntries: log and count the mismatches it did not
  // explain as a copy replaced under the read.
  void NoteRemoteChecksumMismatches(const std::vector<RemoteGetEntry>& entries);
  // Ask each holder to check the copies of `indices` that a local ranged read
  // is about to take part of; one withdrawn or gone loses its holder, so the
  // read looks for the key elsewhere.
  void VerifyLocalCopiesForRangedRead(const std::vector<std::string>& keys,
                                      const std::vector<size_t>& indices,
                                      std::vector<MediumBackend*>* holders,
                                      std::vector<ResolvedEntry>* resolutions);
  // Count the reader's checks: result = ok | mismatch | unverified (the object
  // has no checksum, or the landed bytes could not be read), traffic = local |
  // remote.  A put's check is the owner's, counted there.
  void CountReadChecksums(const char* result, const char* traffic, double n);

  // One posted-but-not-yet-waited remote read for a single peer; the scheduler
  // waits it later.  The lifetime contract that used to live here — statuses
  // sized once and never moved, drained by the destructor — moved into the
  // engine's TransferHandle, which is where the raw TransferStatus* the RDMA
  // backend holds actually live.
  // Asks the owner to copy these keys' ranges straight into the caller's
  // exportable HBM. True when the batch was settled that way (results
  // written); false when owner push does not apply and the caller should
  // resolve and pull as usual.
  bool TryOwnerPush(const std::vector<BatchGetItem>& items, ::umbp::UMBPPeer::Stub* stub,
                    std::vector<bool>* results);
  // Remote ranged reads that land straight in the caller's ranges. Returns the
  // subset of `missed` it did not take, for the arena path.
  std::vector<size_t> GetRangesDirect(const std::vector<std::string>& keys,
                                      const std::vector<std::vector<void*>>& dsts,
                                      const std::vector<std::vector<size_t>>& sizes,
                                      const std::vector<std::vector<size_t>>& src_offsets,
                                      const std::vector<size_t>& missed,
                                      const std::vector<std::optional<RouteGetResult>>& preroutes,
                                      std::vector<bool>* results, double* remote_bytes);

  struct RemoteGetInFlight {
    PeerConnection* peer = nullptr;
    std::vector<RemoteGetEntry> entries;
    std::unique_ptr<TransferHandle> handle;
    bool drained = false;
  };

  // Submit half: GetOrConnectPeer + EnsurePeerServiceConnection +
  // PrepareRemoteGetEntries + BuildRemoteGetTransfers + engine Plan/Submit (NOT
  // waited).  Returns the in-flight handle, or nullptr if nothing is in flight
  // (peer unreachable / resolve / build failure — failed keys already written
  // to *results).
  //
  // There is no longer a permit_staging flag: a batch whose dst is unregistered
  // is staged INSIDE the engine's Submit and comes back already settled, so a
  // submit-all loop over several peers cannot deadlock on the bounce pool and a
  // batch that mixes registered and unregistered buffers is no longer a
  // contract violation — it just works.
  std::unique_ptr<RemoteGetInFlight> SubmitRemoteBatchGet(const std::vector<BatchGetItem>& items,
                                                          std::vector<bool>* results);
  // Wait half: wait the handle (never breaks early), map per-plan failure back
  // to per-key (per-item AND), then FinalizeRemoteGetEntries.
  void WaitRemoteBatchGet(RemoteGetInFlight& inflight, std::vector<bool>* results,
                          bool recache_remote);

  // Put's counterpart.  Also carries the slot lifecycle: `entries` /
  // `abort_slots` feed FinalizeRemotePutEntries and `stub` issues its
  // commit/abort RPCs.
  struct RemotePutInFlight {
    PeerConnection* peer = nullptr;
    ::umbp::UMBPPeer::Stub* stub = nullptr;
    std::vector<RemotePutEntry> entries;
    // Malformed slots from Allocate (not in `entries`); Finalize appends
    // entry.failed slots and aborts the union (peer Abort is idempotent).
    std::vector<uint64_t> abort_slots;
    std::unique_ptr<TransferHandle> handle;
    bool drained = false;
  };

  // Submit half: allocate + build + engine Plan/Submit (NOT waited).  Returns
  // the in-flight, or nullptr if nothing is posted — in which case any
  // allocated slots are aborted and the keys written kFailed here.  Entries
  // that fail during build but still post ride in the in-flight and are aborted
  // by FinalizeRemotePutEntries at wait time (no early abort, avoids
  // double-abort).
  std::unique_ptr<RemotePutInFlight> SubmitRemoteBatchPut(const std::vector<BatchPutItem>& items,
                                                          std::vector<PutEntryOutcome>* results);
  // Wait half: wait the handle, map per-plan failure back to per-key, then
  // FinalizeRemotePutEntries (commit survivors, abort failures + malformed
  // slots).
  void WaitRemoteBatchPut(RemotePutInFlight& inflight, std::vector<PutEntryOutcome>* results);
};

}  // namespace mori::umbp
