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
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "mori/application/transport/tcp/tcp.hpp"
#include "mori/io/backend.hpp"
#include "mori/io/common.hpp"

namespace mori {
namespace io {

struct IOEngineConfig {
  // Out of band TCP network configuration
  std::string host;
  uint16_t port;
};

class IOEngine;

// This is a low latency session between a pair of memory descriptor, it caches
// necessary meta data to avoid the overhead of
class IOEngineSession {
 public:
  ~IOEngineSession() = default;

  TransferUniqueId AllocateTransferUniqueId();
  void Read(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
            TransferUniqueId id);
  void Write(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
             TransferUniqueId id);

  // Fabric batches require disjoint destination intervals across the entire batch:
  // local intervals for reads, remote intervals for writes. Sources may overlap.
  void BatchRead(const SizeVec& localOffsets, const SizeVec& remoteOffsets, const SizeVec& sizes,
                 TransferStatus* status, TransferUniqueId id);
  void BatchWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets, const SizeVec& sizes,
                  TransferStatus* status, TransferUniqueId id);
  bool Alive();

  friend class IOEngine;

 protected:
  IOEngineSession() = default;

  IOEngine* engine{nullptr};
  std::shared_ptr<BackendSession> backendSess{nullptr};
};

struct XgmiFenceRecord;  // see src/io/xgmi/backend_impl.hpp

class IOEngine {
 public:
  IOEngine(EngineKey, IOEngineConfig);
  ~IOEngine();

  void CreateBackend(BackendType, const BackendConfig&);
  void RemoveBackend(BackendType);

  EngineDesc GetEngineDesc() const;

  // Registering a key already registered for another process (another incarnation, see
  // EngineDesc::incarnation) deregisters that one first, as DeregisterRemoteEngine does: a
  // peer that restarted under its key gets new connections, not the old process's.
  // Registering the description the key has again changes nothing. Deregistering with the
  // description of a process the key was since registered over is ignored, so a late
  // cleanup of the old process leaves the new one alone. Registrations and deregistrations
  // of one key run one at a time.
  void RegisterRemoteEngine(const EngineDesc&);
  void DeregisterRemoteEngine(const EngineDesc&);

  // Every backend gets the memory, ones created later included. Peers reach memory registered
  // before a backend over RDMA only: XGMI, FABRIC and OFI put their handle in the returned desc.
  MemoryDesc RegisterMemory(void* data, size_t size, int device, MemoryLocationType loc);
  // Adopt the owner's FABRIC token for an already imported local VA. The caller
  // keeps that mapping and its owner alive through DeregisterMemory + drain.
  MemoryDesc RegisterFabricMemory(void* data, size_t size, int device, const MemoryDesc& exported);
  void DeregisterMemory(const MemoryDesc& desc);

  TransferUniqueId AllocateTransferUniqueId();
  void Read(const MemoryDesc& localDest, size_t localOffset, const MemoryDesc& remoteSrc,
            size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id);
  void Write(const MemoryDesc& localSrc, size_t localOffset, const MemoryDesc& remoteDest,
             size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id);

  // Fabric batches require disjoint destination intervals across the entire batch:
  // local intervals for reads, remote intervals for writes. Sources may overlap.
  void BatchRead(const MemDescVec& localDest, const BatchSizeVec& localOffsets,
                 const MemDescVec& remoteSrc, const BatchSizeVec& remoteOffsets,
                 const BatchSizeVec& sizes, TransferStatusPtrVec& status, TransferUniqueIdVec& ids);
  void BatchWrite(const MemDescVec& localSrc, const BatchSizeVec& localOffsets,
                  const MemDescVec& remoteDest, const BatchSizeVec& remoteOffsets,
                  const BatchSizeVec& sizes, TransferStatusPtrVec& status,
                  TransferUniqueIdVec& ids);
  // BatchRead where entry j of batch i is rows[i][j] rows of sizes[i][j] bytes, rows
  // localPitches[i][j] bytes apart locally and remotePitches[i][j] remotely.
  void BatchReadStrided(const MemDescVec& localDest, const BatchSizeVec& localOffsets,
                        const MemDescVec& remoteSrc, const BatchSizeVec& remoteOffsets,
                        const BatchSizeVec& sizes, const BatchSizeVec& rows,
                        const BatchSizeVec& localPitches, const BatchSizeVec& remotePitches,
                        TransferStatusPtrVec& status, TransferUniqueIdVec& ids);
  // Take the transfer status of an inbound op
  bool PopInboundTransferStatus(EngineKey remote, TransferUniqueId id, TransferStatus* status);
  // Takes the oldest pending peer failure across all backends. False means
  // nothing has been observed to fail, not that peers are healthy.
  bool PopPeerFailure(PeerFailureEvent* out);
  // Cuts `remote` off from this engine's memory: afterwards none of its connections
  // can deliver another write, so buffers it was targeting may be reused. Unlike
  // DeregisterRemoteEngine this drops the live connections, not just the address
  // book entry. The peer can come back only by building new connections.
  // Safe to call for an unknown peer; the result then reports nothing fenced. It is still
  // not ok while a path that cannot be cut may reach this engine's memory: a fabric import, or
  // an OFI key, which any peer may hold.
  // Over XGMI the transfers of a peer on this node go through a gate the fence closes. Those
  // in flight are waited for, up to MORI_IO_XGMI_FENCE_TIMEOUT_MS (they complete, unlike over
  // RDMA). It is not ok while the peer may still have one in flight, e.g. when it is stopped, or
  // if it does not use the gate. Fence it again later: the peer stays fenced, and is cut off
  // once it has resumed and finished them, or once its process is gone.
  FenceResult FenceRemoteEngine(const EngineKey& remote);
  // Lets a fenced peer connect again. Until then it is refused, in either direction,
  // so a peer that noticed its connection die cannot quietly rebuild it and land
  // writes it still had queued. Call it once nothing the peer has in flight can reach
  // buffers that were handed out. Returns whether the peer was fenced.
  // The peer is told which of its QPs the fence killed, so it rebuilds them on its next
  // transfer, even ones it has not used since, instead of pacing their replacement (up to
  // 60 s after repeated fences). That is best effort and waits at most the control-plane
  // timeout for an unreachable peer. QPs a fence could not kill are tried again by the
  // next fence.
  bool UnfenceRemoteEngine(const EngineKey& remote);
  // Wait for all statuses with failure-wins precedence. Empty input succeeds.
  StatusCode WaitAll(const std::vector<TransferStatus*>& statuses, int timeoutMs = -1);

  std::optional<IOEngineSession> CreateSession(const MemoryDesc& local, const MemoryDesc& remote);
  void LoadScatterGatherModule(const std::string& hsacoPath);
  void LoadFabricCopyModule(const std::string& hsacoPath);

 private:
  struct RouteCacheKey {
    EngineKey remoteEngineKey;
    MemoryLocationType localLoc;
    MemoryLocationType remoteLoc;
    int localDeviceId;
    int remoteDeviceId;
    // Per-memory ids: routing can differ for the same engine/device pair when a
    // buffer is fabric-exportable (FABRIC) vs not (RDMA), and RdmaBackend
    // CanHandle is memory-agnostic, so the key must distinguish memories.
    MemoryUniqueId localId;
    MemoryUniqueId remoteId;

    bool operator==(const RouteCacheKey& rhs) const noexcept {
      return remoteEngineKey == rhs.remoteEngineKey && localLoc == rhs.localLoc &&
             remoteLoc == rhs.remoteLoc && localDeviceId == rhs.localDeviceId &&
             remoteDeviceId == rhs.remoteDeviceId && localId == rhs.localId &&
             remoteId == rhs.remoteId;
    }
  };

  struct RouteCacheKeyHash {
    std::size_t operator()(const RouteCacheKey& key) const noexcept {
      std::size_t seed = 0;
      auto hashCombine = [](std::size_t& s, std::size_t v) {
        s ^= v + 0x9e3779b97f4a7c15ULL + (s << 6) + (s >> 2);
      };
      hashCombine(seed, std::hash<std::string>{}(key.remoteEngineKey));
      hashCombine(seed, std::hash<int>{}(static_cast<int>(key.localLoc)));
      hashCombine(seed, std::hash<int>{}(static_cast<int>(key.remoteLoc)));
      hashCombine(seed, std::hash<int>{}(key.localDeviceId));
      hashCombine(seed, std::hash<int>{}(key.remoteDeviceId));
      hashCombine(seed, std::hash<MemoryUniqueId>{}(key.localId));
      hashCombine(seed, std::hash<MemoryUniqueId>{}(key.remoteId));
      return seed;
    }
  };

  Backend* SelectBackend(const MemoryDesc& local, const MemoryDesc& remote);
  // CreateBackend with backendsMu_ held exclusive.
  void CreateBackendLocked(BackendType type, const BackendConfig& beConfig);
  void CreateSimBackend(BackendType requested, const BackendConfig& beConfig);
  bool SupportsXgmiBackendByP2P() const;
  void EnsureXgmiBackendCreatedIfSupported();
  void CaptureBackendDesc(BackendType type);
  // Holds a key's registration lock, and drops the key's entry when it lets go of it and
  // no other thread holds or waits for it.
  class RegistrationGuard {
   public:
    RegistrationGuard(IOEngine* engine, const EngineKey& key);
    ~RegistrationGuard();
    RegistrationGuard(const RegistrationGuard&) = delete;
    RegistrationGuard& operator=(const RegistrationGuard&) = delete;

   private:
    IOEngine* engine_;
    EngineKey key_;
    std::shared_ptr<std::mutex> mu_;
  };
  // DeregisterRemoteEngine with the key's registration lock and backendsMu_ held.
  void DeregisterRemoteEngineLocked(const EngineDesc& remote);
  void InvalidateRouteCache();
  void UpdateRouteCache(const RouteCacheKey& key, BackendType backendType);
  std::optional<BackendType> QueryRouteCache(const RouteCacheKey& key) const;

 public:
  IOEngineConfig config;
  EngineDesc desc;

 private:
  std::atomic<uint32_t> nextTransferUid{0};
  std::atomic<uint32_t> nextMemUid{0};
  std::unordered_map<BackendType, std::unique_ptr<Backend>> backends;
  // Outlives the XGMI backend, so that one created after it was removed still knows its peers.
  std::shared_ptr<XgmiFenceRecord> xgmiFenceRecord_;
  std::atomic<bool> registeredGpuMemory_{false};
  // The caller holds backendsMu_.
  void NoteGpuMemory();
  // Engines of this process registered before there was a record. They need no IPC handle to copy
  // to this engine's GPU memory. Guarded by remoteEnginesMu_.
  std::vector<EngineDesc> localPeersBeforeXgmi_;
  void EnsureXgmiFenceRecord();
  // The record if its backend was removed, else null.
  XgmiFenceRecord* OrphanedXgmiFenceRecord() const;
  // Exclusive where `backends`, a kernel module or `desc` changes; shared by every other
  // engine call, transfers and Pop* polls included. Session calls skip it: a session must
  // not outlive its backend. Readers are preferred (glibc), so a steady stream of
  // overlapping connection builds can hold off CreateBackend and the module loads.
  mutable std::shared_mutex backendsMu_;
  // The memory registered, so a backend created later gets it too. Changed under a shared
  // backendsMu_ and memsMu_, read by CreateBackend under an exclusive backendsMu_.
  std::mutex memsMu_;
  std::unordered_map<MemoryUniqueId, MemoryDesc> mems_;
  // The engines registered, to tell a key registered again for another process.
  std::mutex remoteEnginesMu_;
  std::unordered_map<EngineKey, EngineDesc> remoteEngines_;
  // One per key with a registration or deregistration under way, held through it; taken
  // before backendsMu_. Under remoteEnginesMu_.
  std::unordered_map<EngineKey, std::shared_ptr<std::mutex>> registrationMu_;
  mutable std::shared_mutex routeCacheMu;
  std::unordered_map<RouteCacheKey, BackendType, RouteCacheKeyHash> routeCache;
};

}  // namespace io
}  // namespace mori
