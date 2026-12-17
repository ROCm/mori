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
#include <algorithm>
#include <utility>

#include "mori/io/peer_failure.hpp"

namespace mori {
namespace io {

void PeerFailureTracker::RegisterQp(const QpKey& qp, std::string remoteEngineKey, uint32_t portNum,
                                    const void* cqHandle) {
  std::lock_guard<std::mutex> lock(mu_);
  qpOwners_[qp] = QpOwner{std::move(remoteEngineKey), portNum, cqHandle};
}

void PeerFailureTracker::ForgetQp(const QpKey& qp) {
  std::lock_guard<std::mutex> lock(mu_);
  qpOwners_.erase(qp);
}

void PeerFailureTracker::ReleaseQp(const QpKey& qp) {
  std::lock_guard<std::mutex> lock(mu_);
  failedQps_.erase(qp);
  erroredQps_.erase(qp);
  auto it = qpOwners_.find(qp);
  if (it == qpOwners_.end()) return;
  const void* cq = it->second.cqHandle;
  qpOwners_.erase(it);
  if (cq == nullptr) return;
  for (const auto& [other, owner] : qpOwners_) {
    if (other.deviceName == qp.deviceName && owner.cqHandle == cq) return;
  }
  failedCqs_.erase(CqKey{qp.deviceName, cq});
}

void PeerFailureTracker::Enqueue(PeerFailureEvent event) {
  if (pending_.size() >= kMaxPending) {
    dropped_++;
    return;
  }
  pending_.push_back(std::move(event));
}

void PeerFailureTracker::Report(const PeerFailureReport& report) {
  PeerFailureEvent event = report.event;
  std::lock_guard<std::mutex> lock(mu_);

  if (report.recovery) {
    // Withdraws only the port's verdict; a QP in the error state does not heal.
    failedPorts_.erase(PortKey{event.deviceName, event.portNum});
    return;
  }

  bool firstForResource = false;
  switch (report.scope) {
    case FailureScope::kQp: {
      QpKey key{event.deviceName, event.qpNum};
      firstForResource = failedQps_.insert(key).second;
      auto it = qpOwners_.find(key);
      if (it != qpOwners_.end()) {
        // The reporter's attribution wins; the registry only fills in the gaps.
        if (event.remoteEngineKey.empty()) event.remoteEngineKey = it->second.remoteEngineKey;
        if (event.portNum == 0) event.portNum = it->second.portNum;
      }
      break;
    }
    case FailureScope::kPort:
      firstForResource = failedPorts_.insert(PortKey{event.deviceName, event.portNum}).second;
      break;
    case FailureScope::kDevice:
      firstForResource = failedDevices_.insert(event.deviceName).second;
      break;
    case FailureScope::kCq:
      firstForResource = failedCqs_.insert(CqKey{event.deviceName, report.cqHandle}).second;
      break;
  }

  // Repeats add nothing, and a CQE burst would fill the queue with one failure.
  if (!firstForResource) return;
  Enqueue(std::move(event));
}

void PeerFailureTracker::MarkQpFailed(const QpKey& qp) {
  std::lock_guard<std::mutex> lock(mu_);
  erroredQps_.insert(qp);
}

bool PeerFailureTracker::Pop(PeerFailureEvent* out) {
  if (out == nullptr) return false;
  std::lock_guard<std::mutex> lock(mu_);
  if (pending_.empty()) return false;
  *out = std::move(pending_.front());
  pending_.pop_front();
  return true;
}

size_t PeerFailureTracker::DropPending(const std::string& remoteEngineKey) {
  std::lock_guard<std::mutex> lock(mu_);
  // A failure of one of the engine's QPs reported from here on is as stale as those dropped
  // below, e.g. a completion its poller had not read yet. Report folds a repeat for a QP
  // into its first, so record these QPs as reported; ReleaseQp clears that with the QP.
  for (const auto& [qp, owner] : qpOwners_) {
    if (owner.remoteEngineKey == remoteEngineKey) failedQps_.insert(qp);
  }
  const size_t before = pending_.size();
  pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                [&](const PeerFailureEvent& event) {
                                  return event.remoteEngineKey == remoteEngineKey;
                                }),
                 pending_.end());
  return before - pending_.size();
}

bool PeerFailureTracker::IsQpAlive(const QpKey& qp) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (NeedsQpReplacementLocked(qp)) return false;
  auto it = qpOwners_.find(qp);
  return it == qpOwners_.end() ||
         failedPorts_.count(PortKey{qp.deviceName, it->second.portNum}) == 0;
}

bool PeerFailureTracker::NeedsQpReplacement(const QpKey& qp) const {
  std::lock_guard<std::mutex> lock(mu_);
  return NeedsQpReplacementLocked(qp);
}

bool PeerFailureTracker::NeedsQpReplacementLocked(const QpKey& qp) const {
  if (failedQps_.count(qp) != 0 || erroredQps_.count(qp) != 0) return true;
  // Device-wide, so it applies whether or not this QP was ever registered.
  if (failedDevices_.count(qp.deviceName) != 0) return true;

  // An unregistered QP has no port or CQ, so nothing else here can condemn it.
  auto it = qpOwners_.find(qp);
  if (it == qpOwners_.end()) return false;
  if (it->second.cqHandle != nullptr &&
      failedCqs_.count(CqKey{qp.deviceName, it->second.cqHandle}) != 0) {
    return true;
  }
  return false;
}

uint64_t PeerFailureTracker::Dropped() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dropped_;
}

size_t PeerFailureTracker::PendingCount() const {
  std::lock_guard<std::mutex> lock(mu_);
  return pending_.size();
}

}  // namespace io
}  // namespace mori
