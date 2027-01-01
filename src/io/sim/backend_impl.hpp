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
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mori/application/transport/tcp/tcp.hpp"
#include "mori/io/backend.hpp"
#include "mori/io/common.hpp"
#include "mori/io/engine.hpp"
#include "mori/utils/sim_links.hpp"

namespace mori {
namespace io {

// Hardware-free stand-ins for the RDMA / TCP / XGMI backends (MORI_IO_SIM_ENABLE=1).
// Registration, routing, sessions, the TCP control plane and notifications run
// for real; only the data movement is replaced by a modelled delay.
namespace sim {

bool IsEnabled();
// The type a backend request is simulated as; MORI_IO_SIM_BACKEND remaps it.
BackendType ResolveBackendType(BackendType requested);
std::string BackendTypeName(BackendType type);

struct LinkProfile {
  double bytesPerNs{1.0};  // GB/s
  std::chrono::nanoseconds latency{0};
  std::chrono::nanoseconds perSegment{0};
  std::chrono::nanoseconds perOp{0};  // link occupancy per transfer call
  // perOp and perSegment are the caller's time in batch_write, not the link's: a transfer takes
  // max(post, wire) + latency.
  bool postOnHost{false};
  bool calibrated{false};      // from a catalog entry
  bool bandwidthGiven{false};  // by a catalog entry or a variable, not a guess
  std::string source;          // the entry, or why there is none
  // The RDMA config a catalog entry was measured with; -1 when the entry does not say.
  int measuredQpPerTransfer{-1};
  int measuredNumWorkerThreads{-1};
};

// The catalog entry for MORI_IO_SIM_GPU (XGMI) or MORI_IO_SIM_NIC (RDMA, TCP), else uncalibrated
// guesses, then the per-value MORI_IO_SIM_<BACKEND>_* variables. The catalog is read from the
// files in MORI_IO_SIM_CATALOG (comma-separated); a later entry for the same backend and
// hardware replaces an earlier one.
LinkProfile LoadLinkProfile(BackendType type);
// The profile a backend of this type would get now, for tools: bw_gbps, latency_us,
// per_segment_ns, per_op_us.
std::map<std::string, double> ProfileValues(BackendType type);

// Writes the link model's place of this process's memory into its descriptor, for the peers.
void PlaceMemory(MemoryDesc& desc);

// With post_on_host, the calling thread sleeps at the end of the scope until it would have posted
// its work requests on hardware.
struct PostTimeScope {
  ~PostTimeScope();
};

}  // namespace sim

class SimBackend;

class SimBackendSession : public BackendSession {
 public:
  SimBackendSession(SimBackend* backend, const MemoryDesc& local, const MemoryDesc& remote)
      : backend_(backend), local_(local), remote_(remote) {}

  void ReadWrite(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
                 TransferUniqueId id, bool isRead) override;
  void BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                      const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                      bool isRead) override;
  bool Alive() const override;

 private:
  SimBackend* backend_;
  MemoryDesc local_;
  MemoryDesc remote_;
};

class SimBackend : public Backend {
 public:
  SimBackend(BackendType type, const EngineDesc& self, const IOEngineConfig& engConfig,
             bool enableNotification);
  ~SimBackend() override;

  BackendType Type() const { return type_; }
  const sim::LinkProfile& Profile() const { return profile_; }
  std::optional<uint16_t> GetListenPort() const;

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
  // Cuts the peer's control-plane connections, the stand-in for its QPs, and fails transfers
  // in flight toward it. XGMI has nothing to cut and, as XgmiBackend, reports a same-node peer
  // as not cut off.
  FenceResult FenceRemoteEngine(const EngineKey& remote) override;
  bool UnfenceRemoteEngine(const EngineKey& remote) override;
  bool CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const override;

  void Submit(const MemoryDesc& local, const SizeVec& localOffsets, const MemoryDesc& remote,
              const SizeVec& remoteOffsets, const SizeVec& sizes, TransferStatus* status,
              TransferUniqueId id, bool isRead);
  bool PeerAlive(const EngineKey& remote) const;

 private:
  struct Peer {
    EngineDesc desc;
    std::mutex mu;  // serializes this peer's control-plane socket
    std::optional<application::TCPEndpointHandle> ep;
    // Bumped under `mu` by each new connection; a transfer submitted on an earlier one fails
    // on completion, as one on a QP that has since been replaced.
    uint64_t connGen{0};
    std::atomic<bool> dead{false};
    std::unordered_map<MemoryUniqueId, size_t> verifiedMems;
    // Bumped under `mu` by each fence; a transfer submitted before it fails on completion.
    std::atomic<uint64_t> fenceEpoch{0};
    std::atomic<int> inFlight{0};
  };

  struct Completion {
    std::chrono::steady_clock::time_point deadline;
    uint64_t seq;
    TransferStatus* status;
    TransferUniqueId id;
    std::shared_ptr<Peer> peer;  // null for XGMI, which has no control plane
    uint64_t fenceEpoch{0};
    uint64_t connGen{0};
    // On links that others use too (SimLinks::Begin): the end of the bytes can still move.
    uint64_t shared{0};
    std::chrono::steady_clock::time_point linkEnd{};
    std::chrono::nanoseconds latency{0};
    bool operator>(const Completion& o) const {
      return deadline != o.deadline ? deadline > o.deadline : seq > o.seq;
    }
  };

  bool HasControlPlane() const { return type_ != BackendType::XGMI; }
  bool IsFenced(const EngineKey& remote) const;
  bool IsSameNode(const EngineKey& remote) const;
  std::shared_ptr<Peer> GetPeer(const EngineKey& remote) const;
  // The current Peer for `remote` and the earlier ones still alive: a peer deregistered or
  // replaced while its transfers were in flight keeps their connection until they complete.
  std::vector<std::shared_ptr<Peer>> PeerIncarnations(const EngineKey& remote) const;
  // Keeps `peer`, which is leaving peers_, reachable by a fence. Called under peersMu_.
  void RetirePeerLocked(const EngineKey& remote, const std::shared_ptr<Peer>& peer);
  // Connects and checks the remote memory once, as RdmaBackend does when it builds QPs and MRs.
  void EnsurePeerReady(const std::shared_ptr<Peer>& peer, const MemoryDesc& remote);
  bool PeerSocketClosedLocked(Peer& peer);
  void MarkPeerDead(Peer& peer, const std::string& detail);
  // The connection to `peer` broke (the peer closed it, or a write failed): report it and
  // drop it, so the next transfer connects again. Only a peer nothing listens for is dead.
  void DropPeerConnectionLocked(Peer& peer, const std::string& detail);
  void ReportPeerUnreachable(const Peer& peer, const std::string& detail);
  // GB/s of a transfer between these two: the profile's, but not above what the links give.
  // Infinite when nothing limits it.
  double Bandwidth(const MemoryDesc& local, const MemoryDesc& remote, bool isRead);
  // The deadline of a transfer, and its part in the shared links.
  Completion ReserveLink(const MemoryDesc& local, const MemoryDesc& remote, bool isRead,
                         size_t bytes, size_t segments);
  // Of a transfer that is due: true when the links hold it longer; its deadline is the new one.
  bool Later(Completion& c) const;

  void TimerLoop();
  void Complete(Completion& c);

  void ServerLoop();
  bool HandleServerMessage(int fd);
  void DropServerConn(int fd) noexcept;

 private:
  BackendType type_;
  EngineDesc self_;
  bool enableNotification_;
  sim::LinkProfile profile_;
  double timeScale_{1.0};
  int trafficClass_{-1};

  mutable std::mutex peersMu_;
  std::unordered_map<EngineKey, std::shared_ptr<Peer>> peers_;
  std::unordered_map<EngineKey, std::vector<std::weak_ptr<Peer>>> retiredPeers_;  // peersMu_
  std::unordered_set<EngineKey> fencedPeers_;  // guarded by peersMu_
  // As XgmiBackend: never forgotten, since deregistering does not revoke an IPC mapping.
  std::unordered_map<EngineKey, bool> peerOnThisNodeSeen_;  // guarded by peersMu_
  std::atomic<bool> exportedMemory_{false};

  std::mutex memsMu_;
  std::unordered_map<MemoryUniqueId, MemoryDesc> mems_;

  std::shared_ptr<SimLinks> links_;  // null without MORI_SIM_LINK_LIB
  std::atomic<unsigned> warnedMisses_{0};

  // Transfers queue on a link in order. The link: over RDMA the NIC of the local memory, each
  // direction on its own; over XGMI from one GPU to the other; over TCP the NIC of the host, each
  // direction on its own.
  using Link = std::tuple<bool, std::string, std::string>;
  Link LinkOf(const MemoryDesc& local, const MemoryDesc& remote, bool isRead) const;
  std::mutex linkMu_;
  std::map<Link, std::chrono::steady_clock::time_point> linkFreeAt_;

  std::mutex timerMu_;
  std::condition_variable timerCv_;
  std::priority_queue<Completion, std::vector<Completion>, std::greater<Completion>> timerQ_;
  uint64_t timerSeq_{0};
  bool stopping_{false};
  std::thread timerThd_;

  std::mutex notifMu_;
  std::unordered_map<EngineKey, std::unordered_map<TransferUniqueId, int>> notifPool_;

  std::mutex failuresMu_;
  std::deque<PeerFailureEvent> failures_;

  std::unique_ptr<application::TCPContext> ctx_;
  int epfd_{-1};
  std::atomic<bool> serverRunning_{false};
  std::unordered_map<int, application::TCPEndpointHandle> serverConns_;
  // Which engine each accepted connection belongs to, learned from its first message, so a
  // fence can shut it down from the caller's thread. The server thread owns serverConns_.
  std::mutex serverConnKeysMu_;
  std::unordered_map<int, EngineKey> serverConnKeys_;
  std::thread serverThd_;
};

}  // namespace io
}  // namespace mori
