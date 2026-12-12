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
#include "umbp/distributed/master/lease_forwarder.h"

#include <algorithm>
#include <exception>
#include <iterator>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/grpc_limits.h"

namespace mori::umbp {

namespace {
// A drop is logged the first time and then once per this many dropped keys.
constexpr uint64_t kDropLogEvery = 65536;
}  // namespace

LeaseForwarder::LeaseForwarder(LeaseKeysDispatcher* dispatcher, PeerResolver resolver,
                               size_t max_pending_keys, std::chrono::milliseconds failure_backoff)
    : dispatcher_(dispatcher),
      resolver_(std::move(resolver)),
      max_pending_keys_(max_pending_keys),
      failure_backoff_(failure_backoff) {}

LeaseForwarder::~LeaseForwarder() { Stop(); }

void LeaseForwarder::Start() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (running_) return;
  running_ = true;
  thread_ = std::thread(&LeaseForwarder::Loop, this);
}

void LeaseForwarder::Stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return;
    running_ = false;
  }
  cv_.notify_one();
  if (thread_.joinable()) thread_.join();
  std::unordered_map<std::string, Pending> dropped;
  std::lock_guard<std::mutex> lock(mutex_);
  dropped.swap(pending_);  // freed after the lock, as the loop frees its batches
  pending_keys_ = 0;
}

void LeaseForwarder::Forget(const std::string& node_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  backoff_until_.erase(node_id);
}

bool LeaseForwarder::BackedOffLocked(const std::string& node_id) {
  auto it = backoff_until_.find(node_id);
  if (it == backoff_until_.end()) return false;
  if (std::chrono::steady_clock::now() < it->second) return true;
  backoff_until_.erase(it);  // ran out: try it again
  return false;
}

bool LeaseForwarder::Enqueue(const std::string& node_id, const std::vector<std::string>& keys,
                             std::chrono::milliseconds ttl) {
  if (keys.empty() || ttl.count() <= 0) return true;
  uint64_t dropped = 0;
  uint64_t dropped_total = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& pending = pending_[node_id];
    pending.ttl = std::max(pending.ttl, ttl);
    for (const auto& key : keys) {
      if (pending.queued.count(key) != 0) continue;
      if (pending_keys_ >= max_pending_keys_) {
        ++dropped;
        continue;
      }
      pending.queued.insert(key);
      pending.keys.push_back(key);
      ++pending_keys_;
    }
    if (pending.keys.empty()) pending_.erase(node_id);
    const uint64_t before = dropped_keys_;
    dropped_keys_ += dropped;
    if (dropped > 0 && (before == 0 || before / kDropLogEvery != dropped_keys_ / kDropLogEvery)) {
      dropped_total = dropped_keys_;
    }
  }
  if (dropped_total > 0) {
    MORI_UMBP_WARN(
        "[LeaseForwarder] queue full ({} keys): dropped lookup leases for {} keys to {}, {} "
        "dropped in all; peers are slower than lookups",
        max_pending_keys_, dropped, node_id, dropped_total);
  }
  if (dropped == static_cast<uint64_t>(keys.size())) return false;
  cv_.notify_one();
  return dropped == 0;
}

uint64_t LeaseForwarder::DroppedKeys() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dropped_keys_;
}

void LeaseForwarder::Loop() {
  while (true) {
    // Declared first, so it is freed (its key sets with it) after every lock
    // below is released.
    std::unordered_map<std::string, Pending> batch;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return !running_ || !pending_.empty(); });
      if (!running_) return;
      // Take the whole queue, so lookups queue the next batch while this one
      // is sent.  A node that does not answer holds the others up by one
      // deadline, and is then backed off.
      batch.swap(pending_);
      pending_keys_ = 0;
    }

    // One address lookup for the whole batch, off the lookups' path.
    std::unordered_map<std::string, std::string> peers;
    try {
      if (resolver_) peers = resolver_();
    } catch (const std::exception& e) {
      MORI_UMBP_WARN("[LeaseForwarder] no peer addresses ({}); dropping this batch", e.what());
    }

    for (auto& [node_id, pending] : batch) {
      if (dispatcher_ == nullptr) break;
      auto peer = peers.find(node_id);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        // A stopping master does not wait out one deadline per node.
        if (!running_) return;
        if (peer == peers.end() || peer->second.empty()) {
          dropped_keys_ += pending.keys.size();  // gone, or the store failed
          continue;
        }
        if (BackedOffLocked(node_id)) {
          dropped_keys_ += pending.keys.size();
          continue;
        }
      }
      // Chunked to the shared gRPC message limit, as EvictKey is.
      LeaseDispatchResult result = LeaseDispatchResult::kOk;
      size_t sent = 0;
      size_t delivered = 0;  // keys in chunks the node took
      while (sent < pending.keys.size() && result == LeaseDispatchResult::kOk) {
        delivered = sent;
        const size_t take = GrpcMaxItemsPerBatch(pending.keys, sent);
        std::vector<std::string> chunk(std::make_move_iterator(pending.keys.begin() + sent),
                                       std::make_move_iterator(pending.keys.begin() + sent + take));
        sent += take;
        result =
            dispatcher_->DispatchLeaseKeys(node_id, peer->second, std::move(chunk), pending.ttl);
      }
      if (result == LeaseDispatchResult::kOk) continue;
      std::lock_guard<std::mutex> lock(mutex_);
      backoff_until_[node_id] = std::chrono::steady_clock::now() + failure_backoff_;
      dropped_keys_ += pending.keys.size() - delivered;
      // A peer too old to know LeaseKeys says so on every try: not worth a
      // warning each time.
      if (result == LeaseDispatchResult::kUnimplemented) {
        MORI_UMBP_DEBUG("[LeaseForwarder] {} ({}) predates LeaseKeys; backing off for {} ms",
                        node_id, peer->second, failure_backoff_.count());
      } else {
        MORI_UMBP_WARN(
            "[LeaseForwarder] LeaseKeys to {} ({}) failed; dropping its leases for {} ms", node_id,
            peer->second, failure_backoff_.count());
      }
    }
  }
}

}  // namespace mori::umbp
