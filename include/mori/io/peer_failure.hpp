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

// Peer liveness signalling. Kept free of the verbs, msgpack and transport headers
// so consumers and their tests need not pull in the IO data plane.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace mori {
namespace io {

// Why a peer became unusable. Distinct from StatusCode, which describes the fate
// of one transfer: this describes the link, and can be raised with none pending.
// A passive receiver sees none of these: a WRITE target posts nothing to time out.
enum class PeerFailureReason : uint32_t {
  UNKNOWN = 0,
  // Peer did not ack within the HCA's retry budget (IBV_WC_RETRY_EXC_ERR), seen only when sending.
  PEER_UNREACHABLE = 1,
  // Local QP is unrecoverable (IBV_EVENT_QP_FATAL / QP_REQ_ERR / QP_ACCESS_ERR).
  LOCAL_QP_ERROR = 2,
  // Local port went down (IBV_EVENT_PORT_ERR); cleared once it comes back up.
  LOCAL_PORT_DOWN = 3,
  // Local HCA raised a fatal error (IBV_EVENT_DEVICE_FATAL).
  LOCAL_DEVICE_FATAL = 4,
  // Local CQ is in an error state (IBV_EVENT_CQ_ERR); only QPs sharing it are affected.
  LOCAL_CQ_ERROR = 5,
};

// Asynchronous notification that a peer, or the resource reaching it, has failed.
// Raised independently of any in-flight transfer, so no timeout is needed.
struct PeerFailureEvent {
  // EngineKey of the attributed peer. Empty when the event is not QP-scoped.
  std::string remoteEngineKey;
  PeerFailureReason reason{PeerFailureReason::UNKNOWN};
  // QP number the event arrived on, unique only within deviceName; 0 if not QP-scoped.
  uint32_t qpNum{0};
  // Local port the event concerns; 0 when the port is not known.
  uint32_t portNum{0};
  // RDMA device the event was observed on, e.g. "mlx5_0".
  std::string deviceName;
  // Human-readable detail for logs and error propagation.
  std::string detail;
};

// Outcome of IOEngine::FenceRemoteEngine: whether a peer can still write into
// this engine's registered memory. A WRITE target never learns that a transfer
// was abandoned, so the only way to make its buffers safe to reuse is to cut the
// peer's queue pairs on the receiving side.
struct FenceResult {
  // False when no backend could revoke the peer's access. Nothing was fenced.
  bool supported{false};
  // Connections to the peer that were taken out of service.
  int endpointsFenced{0};
  // Connections that could not be taken out of service. While any remain, the peer
  // can still write, so the caller must not hand its buffers to anyone else.
  int endpointsFailed{0};
  // Local transfers toward the peer that were failed because their QP was cut.
  int transfersFailed{0};
  // Whether this engine knows the key: it holds or once held a connection with the peer,
  // or has the peer registered. A key it does not know is most likely not the peer's,
  // which then is not fenced at all.
  bool peerKnown{false};
  std::string message;

  // True only when the peer provably can no longer write into this engine. Fencing a
  // known peer this engine has no connection to is ok: there is nothing to cut. A key it
  // does not know is not ok, though it is still fenced. A known key can still be the
  // wrong peer's, e.g. another rank's: a caller that cannot rule that out must also
  // expect endpointsFenced > 0.
  bool Ok() const { return supported && peerKnown && endpointsFailed == 0; }
};

// Fence result for a backend that has a path from `remote` into this engine and no way
// to cut it: reported as one failed endpoint, so the combined result is not ok.
inline FenceResult UncutPath(const std::string& remote, const std::string& transport,
                             const std::string& why) {
  FenceResult result;
  result.supported = true;
  result.endpointsFailed = 1;
  result.peerKnown = true;
  result.message = "peer " + remote + " can still write over " + transport + ": " + why;
  return result;
}

// Which resource a failure invalidates; each covers a different set of sessions.
enum class FailureScope : uint32_t {
  kQp = 0,
  kPort = 1,
  kDevice = 2,
  kCq = 3,
};

// A failure as submitted: the event a consumer sees, plus how to scope it.
struct PeerFailureReport {
  PeerFailureEvent event;
  FailureScope scope{FailureScope::kQp};
  // Opaque ibv_cq* for kCq reports. void* keeps this header verbs-free.
  const void* cqHandle{nullptr};
  // IBV_EVENT_PORT_ACTIVE: clears the matching port failure instead of adding one.
  bool recovery{false};
};

// Invoked on the async-event monitor thread. Must not block or re-enter the
// engine; record the event so an application thread can pick it up later.
using PeerFailureCallback = std::function<void(const PeerFailureReport&)>;

// Records asynchronous peer failures and answers QP liveness; thread-safe. A QP
// is dead only once a failure covering it is observed, so silence means alive.
class PeerFailureTracker {
 public:
  // Bound on unclaimed failures. Overflow drops the newest and counts it, since
  // the oldest events are the diagnostic ones.
  static constexpr size_t kMaxPending = 1024;

  // Identity of a local QP. QP numbers are per device, so a bare qpn would alias.
  struct QpKey {
    std::string deviceName;
    uint32_t qpNum{0};

    bool operator==(const QpKey& rhs) const {
      return qpNum == rhs.qpNum && deviceName == rhs.deviceName;
    }
  };

  // Ties a QP to its peer, port and CQ, so a failure of any of them resolves here.
  void RegisterQp(const QpKey& qp, std::string remoteEngineKey, uint32_t portNum,
                  const void* cqHandle);
  // Drops a QP association. Any recorded failure for it is retained, so a
  // pending event stays drainable after the endpoint is gone.
  void ForgetQp(const QpKey& qp);
  // For a QP that was destroyed after it failed: drops it with what was recorded against
  // it, and against its CQ once no other QP uses that CQ, so a new QP given its number is
  // not condemned. Pending events stay drainable.
  void ReleaseQp(const QpKey& qp);

  // Records a failure, or clears one on recovery. Repeats fold into the first.
  void Report(const PeerFailureReport& report);

  // Marks a QP dead after an error completion put it in ERR, without queuing an
  // event: the transfer that hit the error already reports it. Kept apart from
  // Report's records, so a later Report for the same QP still queues its event.
  void MarkQpFailed(const QpKey& qp);

  // Takes the oldest pending failure. False when none is pending.
  bool Pop(PeerFailureEvent* out);
  // Drops the pending failures attributed to `remoteEngineKey`, e.g. once that engine was
  // deregistered, and queues no later failure of the QPs registered for it now. Returns
  // how many it dropped.
  size_t DropPending(const std::string& remoteEngineKey);

  // False once this QP, or the port, CQ or device it uses, has been seen to fail.
  bool IsQpAlive(const QpKey& qp) const;
  // Port down is temporary; replacing its QP cannot repair the port.
  bool NeedsQpReplacement(const QpKey& qp) const;

  // Number of failures dropped because the pending queue was full.
  uint64_t Dropped() const;

  // Pending, not-yet-drained failure count. For tests and diagnostics.
  size_t PendingCount() const;

 private:
  struct PortKey {
    std::string deviceName;
    uint32_t portNum{0};

    bool operator==(const PortKey& rhs) const {
      return portNum == rhs.portNum && deviceName == rhs.deviceName;
    }
  };

  struct CqKey {
    std::string deviceName;
    const void* cqHandle{nullptr};

    bool operator==(const CqKey& rhs) const {
      return cqHandle == rhs.cqHandle && deviceName == rhs.deviceName;
    }
  };

  // Mixes in the device name so same-numbered resources on other NICs differ.
  static size_t MixHash(size_t seed, size_t value) {
    return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
  }

  struct QpKeyHash {
    size_t operator()(const QpKey& key) const {
      return MixHash(std::hash<std::string>()(key.deviceName), key.qpNum);
    }
  };

  struct PortKeyHash {
    size_t operator()(const PortKey& key) const {
      return MixHash(std::hash<std::string>()(key.deviceName), key.portNum);
    }
  };

  struct CqKeyHash {
    size_t operator()(const CqKey& key) const {
      return MixHash(std::hash<std::string>()(key.deviceName),
                     std::hash<const void*>()(key.cqHandle));
    }
  };

  struct QpOwner {
    std::string remoteEngineKey;
    uint32_t portNum{0};
    const void* cqHandle{nullptr};
  };

  // Appends to the queue, dropping and counting on overflow. Caller holds mu_.
  void Enqueue(PeerFailureEvent event);
  bool NeedsQpReplacementLocked(const QpKey& qp) const;

  mutable std::mutex mu_;
  std::unordered_map<QpKey, QpOwner, QpKeyHash> qpOwners_;
  std::unordered_set<QpKey, QpKeyHash> failedQps_;
  std::unordered_set<QpKey, QpKeyHash> erroredQps_;
  std::unordered_set<PortKey, PortKeyHash> failedPorts_;
  std::unordered_set<CqKey, CqKeyHash> failedCqs_;
  std::unordered_set<std::string> failedDevices_;
  std::deque<PeerFailureEvent> pending_;
  uint64_t dropped_{0};
};

}  // namespace io
}  // namespace mori
