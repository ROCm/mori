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

#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mori/io/backend.hpp"
#include "mori/io/common.hpp"
#include "mori/io/engine.hpp"
#include "src/io/xgmi/fence_gate.hpp"
#include "src/io/xgmi/hip_resource_pool.hpp"

namespace mori {
namespace io {

/* ---------------------------------------------------------------------------------------------- */
/*                                        XgmiBackendSession                                      */
/* ---------------------------------------------------------------------------------------------- */
class XgmiBackend;

// One registration of a remote engine, shared by the sessions to it. Deregistering the
// engine marks it, and its sessions then refuse transfers: the IPC mappings of its memory
// they point at are closed.
struct XgmiPeerState {
  // Shared by a session while it issues a transfer or is being created, exclusive to the
  // deregistration, which so waits them out.
  std::shared_mutex mu;
  bool deregistered{false};
  // Whether a session to it was ever asked for, so that a mapping of its memory may be open.
  std::atomic<bool> used{false};

  // This engine's own gate, closed while it fences the peer: its transfers with the peer's
  // memory may write into its own, too.
  xgmi::GatePage ownGate;
  // The gate the peer closes when it fences this engine, and its id. Null if it hands out
  // none: its MORI is older, or it cannot be reached. Guarded by mu.
  std::shared_ptr<xgmi::GatePage> peerGate;
  xgmi::GateId peerGateId{};

  // The caller holds mu.
  bool Fenced() const { return ownGate.Closed() || (peerGate && peerGate->Closed()); }
};

// A transfer counted in on its peer's gates. It is counted out once the GPU is known to have
// finished it, and never when that cannot be known, so that a fence does not take it for done.
class XgmiAdmission {
 public:
  // Counts a transfer in on both gates. Null, with nothing counted, when one is closed. The
  // caller holds peer->mu.
  static std::shared_ptr<XgmiAdmission> Enter(const std::shared_ptr<XgmiPeerState>& peer);

  void Finished() {
    if (finished_.exchange(true)) return;
    if (peerGate_) peerGate_->Leave();
    peer_->ownGate.Leave();
  }
  bool IsFinished() const { return finished_.load(); }
  const std::shared_ptr<XgmiPeerState>& Peer() const { return peer_; }
  // Whether one of the gates it was counted in on is closed.
  bool Fenced() const { return peer_->ownGate.Closed() || (peerGate_ && peerGate_->Closed()); }

 private:
  explicit XgmiAdmission(std::shared_ptr<XgmiPeerState> peer)
      : peer_(std::move(peer)), peerGate_(peer_->peerGate) {}

  std::shared_ptr<XgmiPeerState> peer_;
  std::shared_ptr<xgmi::GatePage> peerGate_;  // the peer's, as of when it was counted in
  std::atomic<bool> finished_{false};
};

// Sees transfers finish that the application is not polling, so that the fence of a peer whose
// application is stuck still gets its answer. Looks at them only now and then unless a gate of
// theirs is closed. Every transfer passes through here, so what the application does see finish
// costs it no more than a short lock on submission and on completion.
class XgmiInFlightMonitor {
  struct Entry;

 public:
  // A transfer's place here. Must live as long as the `poll` it was added with.
  class Ticket {
    friend class XgmiInFlightMonitor;
    std::list<Entry>::iterator entry;
    bool listed{false};
  };

  XgmiInFlightMonitor() = default;
  ~XgmiInFlightMonitor();
  XgmiInFlightMonitor(const XgmiInFlightMonitor&) = delete;
  XgmiInFlightMonitor& operator=(const XgmiInFlightMonitor&) = delete;

  // `poll` looks once whether the GPU has finished the transfer, and counts it out if so. False
  // when that will never be known, so that there is no use in looking again.
  void Add(std::shared_ptr<XgmiAdmission> admission, std::function<bool()> poll, Ticket* ticket);
  // The transfer need not be looked at any more. May drop the last reference to its `poll`.
  void Remove(Ticket* ticket);
  // Looks at every transfer of `peer` now. Whether there are any it would look at again.
  bool Poll(const XgmiPeerState* peer);

 private:
  struct Entry {
    std::shared_ptr<XgmiAdmission> admission;
    std::function<bool()> poll;
    Ticket* ticket;
    bool swept{false};  // was here at an earlier sweep
  };
  void Run();
  // Polls the entries `which` selects and moves those that are over to `over`, for the caller to
  // destroy once it has released mu_, which it holds.
  void PollLocked(const std::function<bool(const Entry&)>& which, std::list<Entry>* over);

  std::mutex mu_;
  std::condition_variable cv_;
  std::list<Entry> entries_;
  bool asleep_{false};  // the thread waits to be notified of an entry
  bool stop_{false};
  std::thread thread_;  // started by the first Add
};

// What fences go by. Belongs to the engine, and is handed on when its XGMI backend is removed
// and created again: peers keep the mappings and gates they have. So it can fence without a
// backend, too.
struct XgmiFenceRecord {
  // Reads MORI_IO_XGMI_FENCE_TIMEOUT_MS.
  XgmiFenceRecord();

  // Closes the ways between this engine and `remote`, and waits for the transfers under way.
  FenceResult Fence(const EngineKey& remote);
  // Opens them. False if `remote` was not fenced.
  bool Unfence(const EngineKey& remote);
  // Takes note of a peer that is registered with this engine, which is `myPid` on the given
  // node. Returns whether the peer is on that node, too.
  bool NotePeer(const EngineDesc& peer, const std::string& myNodeId, const std::string& myHostname,
                int myPid);

  // An incarnation of a peer. One without a gate id knows no gates.
  struct Incarnation {
    uint64_t number{0};  // EngineDesc::incarnation
    std::optional<xgmi::GateId> id;
  };

  xgmi::GateServer gateServer;  // has its own lock
  // Whether this engine ever exported memory: an IPC handle or, within the process, the direct
  // pointer. Deregistering memory does not revoke an IPC mapping.
  std::atomic<bool> exportedMemory{false};
  // Whether it ever registered GPU memory, with an XGMI backend or without. Peers of its own
  // process need no more than the pointer.
  std::atomic<bool> gpuMemory{false};
  std::chrono::milliseconds fenceTimeout{1000};

  // Guards everything below, and is also the backend's lock for its remoteEngines.
  std::mutex mu;
  // The peers of the current backend.
  std::unordered_map<EngineKey, std::shared_ptr<XgmiPeerState>> peerStates;
  // Whether each peer it ever registered sat on this node. Deregistering a peer does not
  // revoke a mapping either.
  std::unordered_map<EngineKey, bool> peerOnThisNodeSeen;
  // Peers that were, at some time, engines of this process.
  std::unordered_set<EngineKey> peersInThisProcess;
  // The incarnations of each peer ever registered on this node.
  std::unordered_map<EngineKey, std::vector<Incarnation>> peerIncarnationsSeen;
  std::unordered_set<EngineKey> fencedPeers;
  // Peers deregistered while this engine's own transfers with them were in flight, or not known
  // to have finished.
  std::unordered_map<EngineKey, std::vector<std::shared_ptr<XgmiPeerState>>> retiring;
  // Gates this engine has gone through, and the incarnations of the engines that handed them
  // out. It must not copy to those without a gate after that: they count on it.
  std::set<xgmi::GateId> gatesUsed;
  std::unordered_set<uint64_t> gatedIncarnations;
};

class XgmiBackendSession : public BackendSession {
 public:
  XgmiBackendSession() = default;
  XgmiBackendSession(const XgmiBackendConfig& config, void* localAddr, void* remoteAddr,
                     int localDevice, int remoteDevice, bool isIpcSession, XgmiBackend* backend,
                     StreamPool* streamPool, EventPool* eventPool,
                     std::shared_ptr<XgmiPeerState> peer = nullptr);
  ~XgmiBackendSession() = default;

  void ReadWrite(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
                 TransferUniqueId id, bool isRead) override;

  void BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                      const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                      bool isRead) override;

  // Strided entries go as 2D copies, the rest as in BatchReadWrite, all on one stream.
  void BatchReadWriteStrided(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                             const SizeVec& sizes, const SizeVec& rows, const SizeVec& localPitches,
                             const SizeVec& remotePitches, TransferStatus* status,
                             TransferUniqueId id, bool isRead);

  bool Alive() const override;

  struct Rect {
    size_t localOff, remoteOff, sz, rows, localPitch, remotePitch;
  };

  // The remote GPU is not visible to this process: its memory is IPC-mapped on localDevice and
  // remoteDevice is set to localDevice. It is still another GPU's memory.
  bool hiddenRemote{false};

 private:
  void IssueBatch(const SizeVec& localOffsets, const SizeVec& remoteOffsets, const SizeVec& sizes,
                  std::vector<Rect> rects, TransferStatus* status, TransferUniqueId id,
                  bool isRead);

  XgmiBackendConfig config{};
  void* localAddr{nullptr};
  void* remoteAddr{nullptr};
  int localDevice{-1};
  int remoteDevice{-1};
  bool isIpcSession{false};
  XgmiBackend* backend{nullptr};
  StreamPool* streamPool{nullptr};
  EventPool* eventPool{nullptr};
  // Null for a session within this engine, which is never deregistered.
  std::shared_ptr<XgmiPeerState> peer;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                           XgmiBackend                                          */
/* ---------------------------------------------------------------------------------------------- */

class XgmiBackend : public Backend {
 public:
  // `record` is that of the engine's earlier XGMI backends, if it had any.
  XgmiBackend(EngineKey, const IOEngineConfig&, const XgmiBackendConfig&,
              std::shared_ptr<XgmiFenceRecord> record = nullptr);
  ~XgmiBackend();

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
  void BatchReadWriteStrided(const MemoryDesc& localDest, const SizeVec& localOffsets,
                             const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                             const SizeVec& sizes, const SizeVec& rows, const SizeVec& localPitches,
                             const SizeVec& remotePitches, TransferStatus* status,
                             TransferUniqueId id, bool isRead) override;
  BackendSession* CreateSession(const MemoryDesc& local, const MemoryDesc& remote) override;
  bool PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                TransferStatus* status) override;
  // A same-node peer writes through its own IPC mapping of our memory, which HIP gives the
  // exporter no way to revoke. So its transfers go through a gate that this closes; see
  // fence_gate.hpp. Waits up to MORI_IO_XGMI_FENCE_TIMEOUT_MS for those in flight, and reports
  // the peer as not cut off if they are still not known to have finished, or if it uses no gate.
  FenceResult FenceRemoteEngine(const EngineKey& remote) override;
  bool UnfenceRemoteEngine(const EngineKey& remote) override;
  DescBlob GetEngineDescBlob() const override;
  XgmiInFlightMonitor& InFlight() { return inFlight_; }
  bool CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const override;

  bool IsP2PAccessible(int srcDevice, int dstDevice) const;
  void LoadScatterGatherModule(const std::string& hsacoPath);
  hipFunction_t GetScatterGatherFunc(int deviceId);

  struct ScatterGatherBuffer {
    // Bound retained storage to 192 KiB on each side per active stream.
    static constexpr size_t kMaxSegments = 8192;
    ~ScatterGatherBuffer();
    // Allocates on first use. False if there is no device buffer to use.
    bool Init();
    // The pinned area, or nullptr while its previous upload is still pending.
    size_t* AcquireHost();

    std::mutex mu;
    size_t* host{nullptr};
    size_t* device{nullptr};
    hipEvent_t uploaded{nullptr};
    bool initialized{false};
    bool hostUsable{false};
  };
  ScatterGatherBuffer& GetScatterGatherBuffer(hipStream_t stream);

 private:
  void InitializeP2PAccess();
  std::optional<int> ResolveVisibleDeviceId(const MemoryDesc& desc) const;
  std::optional<int> LookupVisibleDevice(const std::string& busId) const;
  bool IsTopologyEligible(int localDeviceId, const std::string& remoteBusId) const;
  void BuildTopologyMap();
  bool IsSameProcessEngine(const EngineKey& engineKey) const;
  bool IsSameNodeEngine(const EngineKey& engineKey) const;
  void* GetRemappedAddress(const MemoryDesc& desc, int localDeviceId);

  struct SessionCacheKey {
    EngineKey remoteEngineKey;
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
        seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
      };
      std::size_t seed = 0;
      hash_combine(seed, std::hash<std::string>()(k.remoteEngineKey));
      hash_combine(seed, std::hash<uint64_t>()(k.localMemId));
      hash_combine(seed, std::hash<uint64_t>()(k.remoteMemId));
      return seed;
    }
  };
  // Shared: a transfer may still be running on a session the cache has dropped.
  std::shared_ptr<XgmiBackendSession> GetOrCreateSessionCached(const MemoryDesc& local,
                                                               const MemoryDesc& remote);
  void InvalidateSessionsForMemory(MemoryUniqueId id);
  // The state of the engine's current registration, made on first use. Null for this
  // engine; a dead one for an engine deregistered and not registered again, or whose gate was
  // not to be had.
  std::shared_ptr<XgmiPeerState> PeerStateFor(const EngineKey& engineKey);
  // Why there is no session to that engine.
  const char* NoSessionText(const EngineKey& engineKey) const;
  // Held through a deregistration and a registration of `key`: it is not registered again, so no
  // new mapping of its memory is opened, while the old ones are being closed. Of one key only, as
  // a registration may have to wait for the peer.
  std::unique_lock<std::mutex> LockLifecycle(const EngineKey& key);
  // Gets the gate of a peer on this node before anything of it is mapped.
  void AttachToPeer(const EngineDesc& desc);
  // Waits for the copies of `states` that are not counted on a gate, as long as a fence would.
  // False if some are not known to have finished. No new ones may start.
  bool DrainUngated(const std::vector<std::shared_ptr<XgmiPeerState>>& states);
  // Forgets what `key` left in record_->retiring once it has finished. The caller holds
  // LockLifecycle(key) and remoteEnginesMu, and is not about to add to it.
  void SweepRetiring(const EngineKey& key);
  // Whether `local` is this engine's. A transfer only goes through the gate of the engine that
  // the remote side belongs to.
  bool IsOwn(const MemoryDesc& local) const;
  // Whether the peer's current gate, if any, guards `remote`. Not when it was registered by
  // another engine that had the key. The caller holds peer->mu.
  bool GateGuards(const std::shared_ptr<XgmiPeerState>& peer, const MemoryDesc& remote) const;

 private:
  EngineKey myEngKey;
  std::string myNodeId;
  std::string myHostname;
  XgmiBackendConfig config;

  std::unique_ptr<StreamPool> streamPool;
  std::unique_ptr<EventPool> eventPool;

  int numDevices{0};
  std::vector<std::vector<bool>> p2pMatrix;
  std::unordered_map<std::string, int> localDeviceByBusId;
  std::unordered_map<std::string, uint64_t> gpuTopoByBusId;  // normalized bus ID -> XGMI hive ID
  // normalized bus ID -> bus IDs of GPUs KFD allows P2P DMA to
  std::unordered_map<std::string, std::unordered_set<std::string>> gpuPeersByBusId;

  struct IpcHandleEntry {
    hipIpcMemHandle_t handle;
    void* remappedAddr{nullptr};
    size_t size{0};
  };
  struct IpcCacheKey {
    EngineKey engineKey;
    MemoryUniqueId memId;
    int deviceId;
    bool operator==(const IpcCacheKey& o) const {
      return engineKey == o.engineKey && memId == o.memId && deviceId == o.deviceId;
    }
  };
  struct IpcCacheKeyHash {
    std::size_t operator()(const IpcCacheKey& k) const noexcept {
      std::size_t seed = 0;
      auto hash_combine = [](std::size_t& value, std::size_t next) {
        value ^= next + 0x9e3779b97f4a7c15ULL + (value << 6) + (value >> 2);
      };
      hash_combine(seed, std::hash<std::string>()(k.engineKey));
      hash_combine(seed, std::hash<uint64_t>()(k.memId));
      hash_combine(seed, std::hash<int>()(k.deviceId));
      return seed;
    }
  };
  mutable std::shared_mutex ipcMutex;
  std::unordered_map<MemoryUniqueId, hipIpcMemHandle_t> localIpcHandles;
  std::unordered_map<IpcCacheKey, IpcHandleEntry, IpcCacheKeyHash> remoteIpcHandles;

  struct CachedSession {
    std::shared_ptr<XgmiBackendSession> session;
    // The remote memory's IPC handle the session was made with. Another handle under the same
    // key and memory id is another process's memory.
    std::array<char, kIpcHandleSize> remoteIpcHandle{};
  };
  std::unordered_map<SessionCacheKey, CachedSession, SessionCacheKeyHash> sessionCache;
  std::mutex sessionCacheMu;

  std::unordered_map<EngineKey, EngineDesc> remoteEngines;
  const std::shared_ptr<XgmiFenceRecord> record_;
  std::mutex& remoteEnginesMu;                                 // that of record_
  std::mutex peerLifecycleMapMu_;                              // guards the map, not its locks
  std::unordered_map<EngineKey, std::mutex> peerLifecycleMu_;  // see LockLifecycle
  // Peers that must be reached some other way, as they did not hand out their gate. Guarded by
  // remoteEnginesMu.
  std::unordered_set<EngineKey> gateLost_;
  XgmiInFlightMonitor inFlight_;
  int myPid{0};
  // Guards lazy module loading and the buffer map. Each buffer has its own submission lock.
  std::mutex scatterGatherMu_;
  std::string scatterGatherHsacoPath_;
  std::vector<hipModule_t> scatterGatherModules_;
  std::vector<hipFunction_t> scatterGatherFuncs_;
  std::unordered_map<hipStream_t, ScatterGatherBuffer> scatterGatherBuffers_;
};

}  // namespace io
}  // namespace mori
