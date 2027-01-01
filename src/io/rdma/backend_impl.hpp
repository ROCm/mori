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

#include <infiniband/verbs.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "mori/application/topology/topology.hpp"
#include "mori/application/transport/tcp/tcp.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/io/backend.hpp"
#include "mori/io/common.hpp"
#include "mori/io/engine.hpp"
#include "src/io/rdma/common.hpp"
#include "src/io/rdma/executor.hpp"

namespace mori {
namespace io {

class RdmaAsyncEventMonitor;

namespace internal {

// Placeholder written into engine_desc.port when an RDMA backend request is
// rerouted to XGMI-only mode because this host has no active RDMA device.
inline constexpr uint16_t kXgmiOnlyFallbackPlaceholderPort = 1;

}  // namespace internal

void ValidateRdmaTransferConfig(const RdmaBackendConfig& config);
// Applies the MORI_IO_* env overrides to beConfig, then validates the result.
RdmaBackendConfig ResolveRdmaBackendConfig(const RdmaBackendConfig& beConfig);
bool UsesInlineOnly(const RdmaBackendConfig& config);
int ResolveRequestedNics(const RdmaBackendConfig& config, const TopoKey& local,
                         const TopoKey& remote);
std::vector<int> BuildDesiredQpCounts(int totalQp, int numRanks);
EpPairVec InterleaveEndpointsByLocalDevice(const EpPairVec& eps,
                                           const std::vector<int>& localDevOrder,
                                           const std::vector<int>& wantPerRank);

// Connections a fence cut, as parallel lists of QP numbers: the fencing engine's
// (`localQpns`) and the fenced peer's (`peerQpns`).
// Why a peer's connections are cut, for the status of the transfers failed and the logs.
enum class CutCause { kFence, kDeregistration };

struct CutConnections {
  std::vector<uint32_t> localQpns;
  std::vector<uint32_t> peerQpns;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                           RdmaManager                                          */
/* ---------------------------------------------------------------------------------------------- */
class RdmaManager {
 public:
  using SnapshotVector = std::vector<std::shared_ptr<EndpointRuntime>>;

  RdmaManager(const RdmaBackendConfig cfg, application::RdmaContext* ctx);
  ~RdmaManager();

  application::RdmaEndpointConfig GetRdmaEndpointConfig(int devId);

  // Topology APIs
  std::vector<std::pair<int, int>> Search(TopoKey, int requestedNics = -1);

  // Local memory management APIs
  std::optional<application::RdmaMemoryRegion> GetLocalMemory(int ldevId, MemoryUniqueId);
  application::RdmaMemoryRegion RegisterLocalMemory(int ldevId, const MemoryDesc& desc);
  void DeregisterLocalMemory(int ldevId, const MemoryDesc& desc);
  void DeregisterLocalMemory(const MemoryDesc& desc);
  // Takes endpoints out of endpointsById_, so the poll loop and the async event handler no
  // longer see them, ahead of their destruction.
  void RemoveEndpoints(const SnapshotVector& runtimes);
  // Register and deregister a buffer this engine uses itself on `devId`, under the same lock
  // as user memory, so the two never touch the device's region table at once.
  application::RdmaMemoryRegion RegisterLocalBuffer(int devId, void* buf, size_t size);
  void DeregisterLocalBuffer(int devId, void* buf);

  // Remote memory management APIs
  std::optional<application::RdmaMemoryRegion> GetRemoteMemory(EngineKey, int remRdmaDevId,
                                                               MemoryUniqueId);
  // Bumped by every fence of the peer, which drops its cached memory regions. Read it
  // before asking the peer for a region and pass it to RegisterRemoteMemory, which then
  // caches the reply only if no fence came in between.
  uint64_t RemoteMemoryEpoch(const EngineKey&) const;
  void RegisterRemoteMemory(EngineKey, int remRdmaDevId, MemoryUniqueId,
                            application::RdmaMemoryRegion, uint64_t epoch);
  void DeregisterRemoteMemory(EngineKey, int remRdmaDevId, MemoryUniqueId);

  // Endpoint management APIs
  int CountEndpoint(EngineKey, TopoKeyPair);
  EpPairVec GetAllEndpoint(EngineKey, TopoKeyPair);
  // GetAllEndpoint without the endpoints whose QP has been reported failed: an RC QP
  // in the error state never carries traffic again, so it must not count or be reused.
  EpPairVec GetLiveEndpoints(EngineKey, TopoKeyPair);
  application::RdmaEndpoint CreateEndpoint(int devId);
  // `releaseFailures`: the QP failed before it was destroyed, so what was recorded against
  // it goes too, and a new QP given its number starts clean.
  bool DestroyEndpointNoThrow(int devId, const application::RdmaEndpoint& ep,
                              bool releaseFailures = false) noexcept;
  // The remote end of an endpoint as the handshake gave it, for metrics.
  struct RemoteNic {
    std::string hostname;
    std::string ibdev;  // empty from a peer that does not send it
    std::string netdev;
  };
  EndpointId ConnectEndpoint(EngineKey remoteKey, int ldevId, application::RdmaEndpoint local,
                             int rdevId, application::RdmaEndpointHandle remote, TopoKeyPair key,
                             int weight, const RemoteNic& remoteNic = {});
  std::shared_ptr<EndpointRuntime> GetEndpointRuntime(EndpointId id);
  void SnapshotEndpointRuntimes(SnapshotVector& result);
  // Monotonic generation counter bumped whenever the endpoint set changes.
  // Lets hot pollers skip the locked snapshot rebuild when nothing changed.
  uint64_t EndpointsEpoch() const noexcept {
    return endpointsEpoch_.load(std::memory_order_acquire);
  }

  application::RdmaDeviceContext* GetRdmaDeviceContext(int devId);
  size_t NumAvailDevices() const { return availDevices.size(); }
  bool HasIonicDevice() const;

  // Fails every in-flight transfer on the endpoints implicated by a fatal verbs
  // async event, and marks them degraded so later submissions fail fast instead
  // of queueing onto a dead QP. Returns the number of transfers this call moved
  // to a failed state.
  int FailInFlightTransfers(const QpErrorEvent& event);
  // The same for one endpoint whose CQ fails to be polled: no completion will end them.
  // False, with nothing done, if its QP cannot be moved to Error.
  bool RetireEndpointWithFailedCq(const EpPair& ep, int pollResult);

  // Takes every connection to `remoteKey` out of service. Each QP is moved to
  // Error so the peer can no longer write through it, then removed from the route
  // table so no new session picks it up, and its in-flight transfers are failed.
  // The endpoints it cut are handed to the caller in `released`, to be destroyed once the
  // peer is unfenced; until then they stay, QP objects included. Registered memory is
  // left untouched, so the peer can reconnect through the normal handshake.
  //
  // The peer also stays fenced: ConnectEndpoint refuses it, in either direction,
  // until UnfenceRemoteEngine. Cutting the QPs alone is not enough, because a peer
  // that notices its connection died would rebuild one and keep writing; whatever
  // it still had queued for the abandoned transfer would then land in memory that
  // may already belong to someone else.
  // `cause` only words the status of the failed transfers and the logs.
  FenceResult FenceRemoteEngine(const EngineKey& remoteKey, SnapshotVector* released,
                                CutCause cause = CutCause::kFence);

  // Lets a fenced peer connect again. The caller decides when that is safe, which is
  // once nothing the peer still has queued can reach buffers that were handed out.
  // Returns whether the peer was fenced, and fills `cut` with the connections the
  // fences since the last unfence cut, for the peer to retire its ends of them.
  bool UnfenceRemoteEngine(const EngineKey& remoteKey, CutConnections* cut);
  // Whether connections with `remoteKey` are currently refused. Callers use it to
  // refuse early; ConnectEndpoint still enforces it under the lock.
  bool IsPeerFenced(const EngineKey& remoteKey) const;
  // `remoteKey` unfenced this engine after cutting `cut`, given in our terms (`localQpns`
  // are ours). Marks our ends failed: an idle QP would otherwise look live until its next
  // transfer failed after the transport's retries. Endpoints built since are not in
  // `cut`, so they stay. Returns how many were marked.
  int RetireEndpointsCutByPeer(const EngineKey& remoteKey, const CutConnections& cut);

  /* -------------------------------- Peer failure -------------------------------- */
  // Takes the oldest recorded failure; polled by an application thread.
  bool PopPeerFailure(PeerFailureEvent* out);
  // QPs this engine created and has not destroyed yet.
  size_t NumQps() const { return numQps_.load(std::memory_order_relaxed); }
  // Drops the queued failures of `remote`. Returns how many.
  size_t DropPeerFailures(const EngineKey& remote);
  // False once a failure covering this QP is observed; a slow QP stays alive.
  bool IsQpAlive(int devId, uint32_t qpNum) const;
  bool NeedsQpReplacement(int devId, uint32_t qpNum) const;
  // Records IBV_WC_RETRY_EXC_ERR: the only place peer death is observable.
  void RecordPeerUnreachable(const EpPair& ep, const char* statusText);
  // Records any other error completion: the QP is in ERR, but no event is raised.
  void RecordQpFailed(const EpPair& ep);
  // Name of an available device; availDevices is fixed, so this takes no lock.
  std::string DeviceName(int devId) const;
  std::string DeviceNetdev(int devId) const;
  // Session admission only: never reject part-way through posting a transfer.
  bool RejectIfPortDown(const EpPairVec& eps, TransferStatus* status);

 private:
  application::RdmaDeviceContext* GetOrCreateDeviceContext(int devId);
  // Held across destroying QPs and CQs; see RdmaAsyncEventMonitor::HoldEvents. Empty
  // when the monitor is off. Taken before mu, never under it.
  std::unique_lock<std::mutex> HoldAsyncEvents();

 private:
  RdmaBackendConfig config;
  mutable std::shared_mutex mu;

  application::RdmaContext* ctx;
  application::ActiveDevicePortList availDevices;
  std::vector<std::string> availNetdevs_;  // per availDevices entry
  std::vector<application::RdmaDeviceContext*> deviceCtxs;

  MemoryTable mTable;
  std::unordered_map<EngineKey, RemoteEngineMeta> remotes;
  std::atomic<EndpointId> nextEndpointId_{1};
  std::unordered_map<EndpointId, std::shared_ptr<EndpointRuntime>> endpointsById_;
  std::atomic<uint64_t> endpointsEpoch_{0};
  // Peers fenced and not yet unfenced: the one record of it, which both ConnectEndpoint
  // and the notification path consult. Guarded by `mu`, like `remotes`, so the fence and
  // the check in ConnectEndpoint cannot interleave.
  std::unordered_set<EngineKey> fencedPeers_;
  // Endpoints a fence took out of the route table but could not move to Error. They
  // are no longer in rTable, so only this keeps a later fence from reporting the peer
  // cut off; every fence retries them, and unfencing keeps them, since the peer can
  // still write through them. Guarded by `mu`.
  std::unordered_map<EngineKey, EpPairVec> uncutEndpoints_;
  // Connections cut by fences since the peer was last unfenced. Guarded by `mu`.
  std::unordered_map<EngineKey, CutConnections> cutConnections_;
  // Per peer, the number of fences so far: see RemoteMemoryEpoch. Guarded by `mu`.
  std::unordered_map<EngineKey, uint64_t> remoteMemoryEpochs_;

  std::unique_ptr<application::TopoSystem> topo{nullptr};
  std::atomic<uint32_t> roundRobinCounter{0};

  // Self-synchronizing, so not guarded by `mu`; its writer threads join first.
  PeerFailureTracker peerFailures_;
  std::atomic<size_t> numQps_{0};
  bool portDownFailFast_{true};
  std::unique_ptr<std::atomic<bool>[]> portDown_;
  std::unique_ptr<std::atomic<uint64_t>[]> portRejected_;

  // Declared last so it is the first member destroyed, and explicitly reset at
  // the top of ~RdmaManager: the monitor thread calls into peerFailures_.
  std::unique_ptr<RdmaAsyncEventMonitor> asyncEventMonitor_;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                      Notification Manager                                      */
/* ---------------------------------------------------------------------------------------------- */
class NotifManager {
 public:
  NotifManager(RdmaManager*, const RdmaBackendConfig&);
  ~NotifManager();

  void RegisterEndpoint(const std::shared_ptr<EndpointRuntime>& rt);

  void RegisterDevice(int devId);

  bool PopInboundTransferStatus(const EngineKey&, TransferUniqueId, TransferStatus*);

  // Stops polling a fenced endpoint and taking its notifications. Its notification buffer
  // stays until ReleaseEndpoint: the poll loop may still be in its last pass over it.
  void UnregisterEndpoint(const EndpointRuntime& rt);
  // Frees the notification buffer of an endpoint UnregisterEndpoint took out.
  void ReleaseEndpoint(const EndpointRuntime& rt);

  // Forgets the notifications of `remote` counted so far; called when it is fenced. While
  // it stays fenced (RdmaManager::IsPeerFenced) its notifications are dropped. A peer that
  // restarts numbers its transfers from zero again, and an old count must not report one
  // of its new transfers complete.
  void ForgetNotifications(const EngineKey& remote);

  void MainLoop();
  void Start();
  void Shutdown();

 private:
  struct FlushDrainStats {
    uint64_t count{0};
    uint32_t firstQpNum{0};

    void Record(uint32_t qpNum) {
      if (count == 0) firstQpNum = qpNum;
      count++;
    }

    bool Empty() const { return count == 0; }
  };

  struct FlushRoundStats {
    uint64_t total{0};
    uint32_t endpointCount{0};
    EndpointId sampleEndpointId{0};
    uint32_t sampleQpNum{0};

    void Merge(EndpointId eid, const FlushDrainStats& drain) {
      if (drain.Empty()) return;
      if (total == 0) {
        sampleEndpointId = eid;
        sampleQpNum = drain.firstQpNum;
      }
      total += drain.count;
      endpointCount++;
    }

    bool Empty() const { return total == 0; }
  };

  FlushDrainStats ProcessOneCqe(const std::shared_ptr<EndpointRuntime>& rt);
  void EmitFlushSummaryIfNeeded(const FlushRoundStats& roundStats);

 private:
  RdmaBackendConfig config;
  mutable std::mutex mu;

  int epfd{-1};
  std::atomic<bool> running{false};
  std::thread thd;
  RdmaManager* rdma;

  // Notification context
 private:
  struct QpNotifContext {
    application::RdmaMemoryRegion mr;
    void* buf;
  };

  std::unordered_map<EndpointId, std::shared_ptr<EndpointRuntime>> registeredRuntimes_;
  std::unordered_map<EndpointId, QpNotifContext> notifCtxById_;
  std::unordered_map<EngineKey, std::unordered_map<TransferUniqueId, int>> notifPool;

  std::unordered_map<TransferStatus*, int> localNotif;

  // Accessed only by the single NotifManager poll loop thread to rate-limit
  // repeated summaries for the same consecutive flush episode.
  uint64_t flushSummaryStreak_{0};
};

/* ---------------------------------------------------------------------------------------------- */
/*                                       Control Plane Serer                                      */
/* ---------------------------------------------------------------------------------------------- */
class ControlPlaneServer {
 public:
  ControlPlaneServer(const std::string& key, const std::string& host, int port,
                     const RdmaBackendConfig& config, RdmaManager*, NotifManager*);
  ~ControlPlaneServer();

  std::optional<uint16_t> GetListenPort() const {
    if (!ctx) return std::nullopt;
    return static_cast<uint16_t>(ctx->GetPort());
  }

  // Remote engine meta management
  void RegisterRemoteEngine(const EngineDesc&);
  // Returns the description the key was registered with, if it was.
  std::optional<EngineDesc> DeregisterRemoteEngine(const EngineDesc&);
  std::optional<int> TryGetRemoteEnginePort(const EngineKey&) const;

  // Endpoint management
  void BuildRdmaConn(EngineKey, TopoKeyPair, int nicRank);

  // Tells `ekey` this engine has unfenced it, and which of its connections were cut.
  // Returns at once: a sender thread, started on first use, delivers it best effort, so
  // an unreachable peer holds up only that thread, for at most half a second, and is then
  // logged. A notice still waiting absorbs a later one to the same peer;
  // those left at Shutdown are dropped.
  void NotifyUnfenced(const EngineKey& ekey, const CutConnections& cut) noexcept;
  // The same notice to an engine being deregistered, so that, if it is still up, it stops
  // using the connections this engine cut, including any it never used. Sent to the
  // address it was registered with, which the control plane forgets before it goes.
  void NotifyDeregistered(const EngineDesc& rdesc, const CutConnections& cut) noexcept;
  // Called with the sender's key, and the connections it cut in our terms (`localQpns`
  // are ours), when a peer reports it has unfenced or deregistered this engine. Set
  // before Start().
  void SetUnfencedHandler(std::function<void(const EngineKey&, const CutConnections&)> handler) {
    onUnfenced = std::move(handler);
  }

  // MemoryRegion management
  void RegisterMemory(MemoryDesc&);
  void DeregisterMemory(const MemoryDesc&);
  // The MR of registered local memory on devId, registered on first use; nullopt once the
  // memory is deregistered.
  std::optional<application::RdmaMemoryRegion> LocalMemoryRegion(int devId, MemoryUniqueId);
  application::RdmaMemoryRegion AskRemoteMemoryRegion(EngineKey, int rdevId, MemoryUniqueId);

  // Server management
  void MainLoop();
  void Start();
  void Shutdown();

 private:
  void AcceptRemoteEngineConn();
  void HandleControlPlaneProtocol(int fd);
  void DropConnection(int fd) noexcept;
  // A notice of cut connections waiting for the sender thread.
  struct CutNotice {
    EngineKey ekey;
    CutConnections cut;
    // Where to send it; empty to look the engine up when sending.
    std::string host;
    int port{0};
  };
  void QueueCutNotice(CutNotice notice) noexcept;
  void SendUnfenced(const CutNotice& notice) noexcept;
  void UnfencedSenderLoop();

 private:
  EngineKey myEngKey;
  RdmaBackendConfig config{};

  mutable std::mutex mu;

  int epfd{-1};
  std::atomic<bool> running{false};
  std::unique_ptr<application::TCPContext> ctx{nullptr};
  std::unordered_map<int, application::TCPEndpointHandle> eps;
  std::thread thd;

  RdmaManager* rdma{nullptr};
  NotifManager* notif{nullptr};
  std::unordered_map<EngineKey, EngineDesc> engines;
  // Not under `mu`: LocalMemoryRegion holds it through an ibv_reg_mr, and transfers take `mu`.
  std::mutex memsMu;
  std::unordered_map<MemoryUniqueId, MemoryDesc> mems;
  std::function<void(const EngineKey&, const CutConnections&)> onUnfenced;

  // Unfenced notices waiting for the sender thread, oldest first.
  std::mutex unfencedMu_;
  std::condition_variable unfencedCv_;
  std::vector<CutNotice> unfencedPending_;
  bool unfencedStop_{false};
  std::thread unfencedThd_;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                       RdmaBackendSession                                       */
/* ---------------------------------------------------------------------------------------------- */
class RdmaBackendSession : public BackendSession {
 public:
  RdmaBackendSession() = default;
  RdmaBackendSession(const RdmaBackendConfig& config,
                     std::vector<application::RdmaMemoryRegion> localMrPerEp,
                     std::vector<application::RdmaMemoryRegion> remoteMrPerEp, const EpPairVec& eps,
                     Executor* executor, RdmaManager* rdma,
                     MemoryLocationType localLoc = MemoryLocationType::CPU);
  ~RdmaBackendSession() = default;

  void ReadWrite(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
                 TransferUniqueId id, bool isRead);

  void BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                      const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                      bool isRead);

  bool Alive() const;
  bool NeedsQpReplacement() const;

 private:
  RdmaBackendConfig config{};
  std::vector<application::RdmaMemoryRegion> localMrPerEp{};
  std::vector<application::RdmaMemoryRegion> remoteMrPerEp{};
  EpPairVec eps{};
  Executor* executor{nullptr};
  // Source of QP liveness for Alive(). Null on a default-constructed session,
  // which reports alive because nothing is known to have failed.
  RdmaManager* rdma_{nullptr};
  MemoryLocationType localLoc_{MemoryLocationType::CPU};
  std::shared_ptr<std::atomic<bool>> warnedChunkedWorkerFallback_{
      std::make_shared<std::atomic<bool>>(false)};
};

/* ---------------------------------------------------------------------------------------------- */
/*                                           RdmaBackend                                          */
/* ---------------------------------------------------------------------------------------------- */

class RdmaBackend : public Backend {
 public:
  RdmaBackend(EngineKey, const IOEngineConfig&, const RdmaBackendConfig&);
  ~RdmaBackend();

  static bool HasActiveDevices();

  std::optional<uint16_t> GetListenPort() const {
    if (!server) return std::nullopt;
    return server->GetListenPort();
  }

  void RegisterRemoteEngine(const EngineDesc&) override;
  void DeregisterRemoteEngine(const EngineDesc&) override;
  void RegisterMemory(MemoryDesc& desc) override;
  void DeregisterMemory(const MemoryDesc& desc) override;
  void ReadWrite(const MemoryDesc& localDest, size_t localOffset, const MemoryDesc& remoteSrc,
                 size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id,
                 bool isRead) override;
  void BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                      const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                      const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                      bool isRead) override;
  BackendSession* CreateSession(const MemoryDesc& local, const MemoryDesc& remote) override;
  bool PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                TransferStatus* status) override;
  bool PopPeerFailure(PeerFailureEvent* out) override;
  // QPs created and not yet destroyed, for tests and logs.
  size_t NumQps() const { return rdma ? rdma->NumQps() : 0; }
  // Sessions kept for the transfers that bring none of their own, for tests.
  size_t NumCachedSessions() const {
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    return sessionCache.size();
  }
  FenceResult FenceRemoteEngine(const EngineKey& remote) override;
  bool UnfenceRemoteEngine(const EngineKey& remote) override;
  bool CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const override;

 private:
  // With paceQpReplacement, building QPs in place of failed ones is refused with
  // QpReplacementBackoff while PaceQpReplacement says to wait.
  void CreateSession(const MemoryDesc& local, const MemoryDesc& remote, RdmaBackendSession& sess,
                     bool paceQpReplacement = false);
  // Session cache helpers
  struct SessionCacheKey {
    EngineKey remoteEngineKey;  // use remote memory's engine key
    MemoryUniqueId localMemId;
    MemoryUniqueId remoteMemId;
    bool operator==(const SessionCacheKey& o) const {
      return remoteEngineKey == o.remoteEngineKey && localMemId == o.localMemId &&
             remoteMemId == o.remoteMemId;
    }
  };
  struct SessionCacheKeyHash {
    std::size_t operator()(const SessionCacheKey& k) const noexcept {
      auto hash_combine = [](std::size_t& seed, std::size_t v) {
        // 64-bit variant of boost::hash_combine / splitmix64 inspired
        seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
      };
      std::size_t seed = 0;
      hash_combine(seed, std::hash<std::string>()(k.remoteEngineKey));
      hash_combine(seed, std::hash<uint64_t>()(k.localMemId));
      hash_combine(seed, std::hash<uint64_t>()(k.remoteMemId));
      return seed;
    }
  };
  struct ConnBuildKey {
    EngineKey remoteEngineKey;
    TopoKeyPair topo;
    bool operator==(const ConnBuildKey& o) const {
      return remoteEngineKey == o.remoteEngineKey && topo == o.topo;
    }
  };
  struct ConnBuildKeyHash {
    std::size_t operator()(const ConnBuildKey& k) const noexcept {
      std::size_t topoHash = std::hash<TopoKeyPair>{}(k.topo);
      std::size_t engineHash = std::hash<std::string>{}(k.remoteEngineKey);
      return topoHash ^ (engineHash + 0x9e3779b97f4a7c15ULL + (topoHash << 6) + (topoHash >> 2));
    }
  };
  struct QpReplacementPacing {
    std::chrono::steady_clock::time_point lastAt{};
    std::chrono::milliseconds interval{0};
  };
  // Records a replacement of failed QPs to `key` and returns how long the next one waits;
  // with `enforce`, throws QpReplacementBackoff instead while the last one says to wait.
  std::chrono::milliseconds PaceQpReplacement(const ConnBuildKey& key, bool enforce);
  // `remote` unfenced this engine: the QP failures toward it were its fence, so replacing
  // them need not wait out the pacing or a pending retry.
  void ForgetQpReplacementBackoff(const EngineKey& remote);
  // FenceRemoteEngine and UnfenceRemoteEngine with fenceMu_ held. An unfence for a
  // deregistration sends its notice to `deregistered`, whose address the control plane
  // has already forgotten.
  FenceResult FenceLocked(const EngineKey& remote, CutCause cause = CutCause::kFence);
  bool UnfenceLocked(const EngineKey& remote, const EngineDesc* deregistered);
  // Shared, since another thread may drop or replace the cached session meanwhile.
  std::shared_ptr<RdmaBackendSession> GetOrCreateSessionCached(const MemoryDesc& local,
                                                               const MemoryDesc& remote);
  void InvalidateSessionsForMemory(MemoryUniqueId id);
  std::shared_ptr<std::mutex> GetConnBuildLock(const EngineKey& remoteEngineKey,
                                               const TopoKeyPair& topo);

 private:
  EngineKey myEngKey;
  RdmaBackendConfig config;
  std::unique_ptr<RdmaManager> rdma{nullptr};
  std::unique_ptr<NotifManager> notif{nullptr};
  std::unique_ptr<ControlPlaneServer> server{nullptr};
  std::unique_ptr<Executor> executor{nullptr};
  // session cache
  std::unordered_map<SessionCacheKey, std::shared_ptr<RdmaBackendSession>, SessionCacheKeyHash>
      sessionCache;
  // After an attempt to replace a failed session failed (the peer may be gone, or the
  // replacement backed off), when to try again. Guarded by sessionCacheMu.
  std::unordered_map<ConnBuildKey, std::chrono::steady_clock::time_point, ConnBuildKeyHash>
      replaceRetryAt;
  mutable std::mutex sessionCacheMu;
  std::mutex connBuildMapMu_;
  std::unordered_map<ConnBuildKey, std::shared_ptr<std::mutex>, ConnBuildKeyHash> connBuildMu_;
  // Failed QPs stay allocated, so QPs that fail again soon after being replaced, as on a
  // path that stays down, are replaced at a growing interval. Guarded by connBuildMapMu_.
  std::unordered_map<ConnBuildKey, QpReplacementPacing, ConnBuildKeyHash> qpReplacementPacing_;
  // One fence or unfence at a time, start to end: an unfence between the steps of a fence
  // would let the peer back in while the fence goes on to treat it as fenced. Nothing taken
  // under it may wait on the network.
  std::mutex fenceMu_;

  // Keys registered as remote engines, for the fence to tell a known peer. Not the control
  // plane's table: its lock is held across connects, which a fence must not wait out.
  bool IsRegistered(const EngineKey& remote) const;
  mutable std::mutex registeredKeysMu_;
  std::unordered_set<EngineKey> registeredKeys_;

  // What fences of a peer cut: its endpoints and the sessions taken out of the cache.
  //
  // Kept while the peer is fenced. Every MORI QP starts at PSN 0, and a destroyed QP's
  // number goes to the next QP at once, so a QP of the peer that never sent anything
  // would line up with whichever QP took the number, and its write would land. Kept, the
  // numbers stay taken.
  //
  // Destroyed by a reaper thread once the peer is unfenced and the delay has passed.
  // Nothing new reaches them by then: the fence closed each endpoint's ledger, which
  // waits out posts already under way and refuses the rest, and the unfence took them
  // out of the poll loop. The delay covers what is left: a notification send that passed
  // admission just before the fence, the poll loop's last pass, a caller still returning
  // from a session it took before the fence, and a WR of the peer still retrying on its
  // side of a cut QP.
  struct FencedRelease {
    std::chrono::steady_clock::time_point at;
    CutCause cause{CutCause::kFence};
    RdmaManager::SnapshotVector endpoints;
    std::vector<std::shared_ptr<RdmaBackendSession>> sessions;
  };
  // Guarded by fenceMu_.
  std::unordered_map<EngineKey, FencedRelease> heldUntilUnfence_;
  void ScheduleRelease(FencedRelease release);
  void ReleaseLoop();
  std::chrono::milliseconds fenceReleaseDelay_{10000};
  std::mutex releaseMu_;
  std::condition_variable releaseCv_;
  std::deque<FencedRelease> releases_;
  bool releaseStop_{false};
  std::thread releaseThd_;
};

}  // namespace io
}  // namespace mori
