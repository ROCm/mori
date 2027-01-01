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
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

#include "mori/io/backend.hpp"
#include "mori/io/common.hpp"
#include "mori/io/engine.hpp"
#include "src/io/xgmi/hip_resource_pool.hpp"
#include "src/io/xgmi/sdma_copy.hpp"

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
  // HIP does not know about these, so closing a mapping does not wait for them by itself.
  xgmi::SdmaInFlight sdmaInFlight;
};

// A run of a batch, contiguous on both sides, as offsets.
struct MergedSeg {
  size_t localOff;
  size_t remoteOff;
  size_t sz;
};

// Who can copy a session's transfers with SDMA.
struct XgmiSdmaPaths {
  std::shared_ptr<const xgmi::SdmaRoute> direct;  // the local GPU; null with SDMA copies off
  std::string error;                              // why `direct` is null
  // With relays on: the other GPUs (HIP devices) that map both ends, the remote one included.
  std::vector<int> helpers;
};

class XgmiBackendSession : public BackendSession {
 public:
  XgmiBackendSession() = default;
  XgmiBackendSession(const XgmiBackendConfig& config, void* localAddr, void* remoteAddr,
                     int localDevice, int remoteDevice, bool isIpcSession, XgmiBackend* backend,
                     StreamPool* streamPool, EventPool* eventPool,
                     std::shared_ptr<XgmiPeerState> peer = nullptr, XgmiSdmaPaths sdma = {});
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
  friend class XgmiBackend;  // BatchReadWriteTogether

  // Sends `segments` (offsets, merged) to the SDMA engines if the config asks for it. True when
  // `status` is settled or armed; false when the transfer is to be made another way.
  bool TrySdma(const std::vector<MergedSeg>& segments, TransferStatus* status, TransferUniqueId id,
               bool isRead);
  xgmi::CopySegment Addresses(const MergedSeg& segment, bool isRead) const;
  // Posts `copies`, the first `relayed` of them through relays, and arms `status`. False, with
  // `*error`, when nothing is in flight.
  bool IssueSdma(const std::vector<xgmi::RoutedCopy>& copies, size_t relayed,
                 TransferStatus* status, TransferUniqueId id, bool isRead, std::string* error);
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
  XgmiSdmaPaths sdma;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                           XgmiBackend                                          */
/* ---------------------------------------------------------------------------------------------- */

class XgmiBackend : public Backend {
 public:
  XgmiBackend(EngineKey, const IOEngineConfig&, const XgmiBackendConfig&);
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
  bool PlansBatches() const override { return config.sdmaRelay; }
  void BatchReadWriteTogether(const std::vector<BatchTransfer>& transfers, bool isRead) override;
  void BatchReadWriteStrided(const MemoryDesc& localDest, const SizeVec& localOffsets,
                             const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                             const SizeVec& sizes, const SizeVec& rows, const SizeVec& localPitches,
                             const SizeVec& remotePitches, TransferStatus* status,
                             TransferUniqueId id, bool isRead) override;
  BackendSession* CreateSession(const MemoryDesc& local, const MemoryDesc& remote) override;
  bool PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                TransferStatus* status) override;
  // Cannot fence: a same-node peer writes through its own IPC mapping of our memory, which
  // HIP gives the exporter no way to revoke. Reports such a peer as not cut off.
  FenceResult FenceRemoteEngine(const EngineKey& remote) override;
  bool CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const override;

  bool IsP2PAccessible(int srcDevice, int dstDevice) const;
  void LoadScatterGatherModule(const std::string& hsacoPath);
  hipFunction_t GetScatterGatherFunc(int deviceId);
  // Logs a reason for not using SDMA once.
  void WarnSdmaFallback(const std::string& reason);
  // The copies with both ends in this engine, which is no peer and has no peer state.
  xgmi::SdmaInFlight& OwnSdmaInFlight() { return ownSdmaInFlight_; }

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
  XgmiSdmaPaths SdmaPathsFor(const MemoryDesc& local, void* localAddr, const MemoryDesc& remote,
                             void* remoteAddr);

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
  // engine; a dead one for an engine deregistered and not registered again.
  std::shared_ptr<XgmiPeerState> PeerStateFor(const EngineKey& engineKey);
  bool IsDeregistered(const EngineKey& engineKey) const;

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
  std::vector<std::string> busIdOfDevice;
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
  std::unordered_map<EngineKey, std::shared_ptr<XgmiPeerState>> peerStates_;  // remoteEnginesMu
  xgmi::SdmaInFlight ownSdmaInFlight_;
  mutable std::mutex remoteEnginesMu;
  // Held through a deregistration and a registration: the key is not registered again, so
  // no new mapping of its memory is opened, while the old ones are being closed.
  std::mutex peerLifecycleMu_;
  // For FenceRemoteEngine, which must not forget: whether this engine ever registered GPU
  // memory (exported over IPC, or reachable by a peer in this process through a direct
  // pointer), and whether each peer it ever registered sat on this node. Deregistering a
  // peer or its memory does not revoke an IPC mapping the peer may still hold.
  std::atomic<bool> exportedMemory_{false};
  std::unordered_map<EngineKey, bool> peerOnThisNodeSeen_;  // guarded by remoteEnginesMu
  int myPid{0};
  // Guards lazy module loading and the buffer map. Each buffer has its own submission lock.
  std::mutex scatterGatherMu_;
  std::string scatterGatherHsacoPath_;
  std::vector<hipModule_t> scatterGatherModules_;
  std::vector<hipFunction_t> scatterGatherFuncs_;
  std::unordered_map<hipStream_t, ScatterGatherBuffer> scatterGatherBuffers_;
  std::mutex loggedReasonsMu_;
  std::unordered_set<std::string> loggedReasons_;  // SDMA fallbacks and failed IPC exports
  bool FirstTime(const std::string& reason);
};

}  // namespace io
}  // namespace mori
