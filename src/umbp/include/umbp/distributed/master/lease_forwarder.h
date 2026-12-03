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

// Passes a lookup's lease on to the nodes that hold the keys.
//
// A client's BatchExists asks the master about the keys it does not hold, and
// reads the ones found shortly after, from their owners.  In the local and
// master_ranked eviction modes an owner evicts by its own order without asking
// the master, so the master's own lease does not keep the key there: the owner
// has to lease it too.  The master tells it with UMBPPeer.LeaseKeys.
//
// The lookup is on the client's scheduling path, so it never waits for that:
// BatchLookup queues the keys here and returns, and one background thread
// sends them, the keys queued for a node coalesced into one request.  The
// queue is bounded; a lease that does not fit is dropped (the read it was for
// still works if the key survives, as before leases), and drops are logged
// at a bounded rate.
//
// One thread sends to every node, so a node that does not answer would hold
// up the rest once per send.  A node whose LeaseKeys fails (or that is too
// old to know it) is backed off for a few seconds instead, its leases
// dropped meanwhile; the backoff ends early when the node registers again
// (Forget).
//
// Nodes are queued by id; their addresses are looked up once per batch sent,
// off the lookup's path (on Redis that view is a store round trip).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mori::umbp {

enum class LeaseDispatchResult {
  kOk,
  kUnimplemented,  // the peer predates LeaseKeys
  kFailed,         // unreachable, too slow, or any other error
};

// Sends one LeaseKeys to one node.  The implementation lives in
// master_server.cpp (MasterPeerStubPool); tests swap in a fake.
class LeaseKeysDispatcher {
 public:
  virtual ~LeaseKeysDispatcher() = default;

  virtual LeaseDispatchResult DispatchLeaseKeys(const std::string& node_id,
                                                const std::string& peer_address,
                                                std::vector<std::string> keys,
                                                std::chrono::milliseconds ttl) = 0;
};

class LeaseForwarder {
 public:
  // node_id -> peer_address of every live node; a node missing from it is
  // sent nothing.  May throw (a store hiccup): the batch is then dropped.
  using PeerResolver = std::function<std::unordered_map<std::string, std::string>()>;

  // Keys waiting to be sent, over all nodes, beyond which a lease is dropped.
  // The batch being sent is not counted, so up to twice this is held.
  static constexpr size_t kDefaultMaxPendingKeys = 256 * 1024;
  // How long a node whose LeaseKeys failed is sent nothing.
  static constexpr std::chrono::milliseconds kDefaultFailureBackoff{5000};

  // `dispatcher` is non-owning and must outlive this.
  LeaseForwarder(LeaseKeysDispatcher* dispatcher, PeerResolver resolver,
                 size_t max_pending_keys = kDefaultMaxPendingKeys,
                 std::chrono::milliseconds failure_backoff = kDefaultFailureBackoff);
  ~LeaseForwarder();

  LeaseForwarder(const LeaseForwarder&) = delete;
  LeaseForwarder& operator=(const LeaseForwarder&) = delete;

  void Start();
  // Sends nothing more; what is still queued is dropped.
  void Stop();

  // Queues a lease of `keys` for `ttl` on `node_id`.  Never blocks on a peer
  // or the store.  Keys already queued for the node are sent once, for the
  // longest ttl asked.  Returns false if any of it found no room.
  bool Enqueue(const std::string& node_id, const std::vector<std::string>& keys,
               std::chrono::milliseconds ttl);

  // Clears what is remembered of `node_id`'s failures: it (re-)registered,
  // perhaps upgraded, or left.
  void Forget(const std::string& node_id);

  // Keys dropped: no room, the node backed off, or no address for it.
  uint64_t DroppedKeys() const;

 private:
  struct Pending {
    std::vector<std::string> keys;
    std::unordered_set<std::string> queued;  // dedup of `keys`
    std::chrono::milliseconds ttl{0};
  };

  void Loop();
  // Whether `node_id` is backed off now.  Forgets a backoff that ran out.
  // Caller holds mutex_.
  bool BackedOffLocked(const std::string& node_id);

  LeaseKeysDispatcher* dispatcher_;
  PeerResolver resolver_;
  const size_t max_pending_keys_;
  const std::chrono::milliseconds failure_backoff_;

  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::unordered_map<std::string, Pending> pending_;  // by node_id
  size_t pending_keys_ = 0;
  // node_id -> end of its backoff, for nodes whose LeaseKeys failed; bounded
  // by the cluster's size.
  std::unordered_map<std::string, std::chrono::steady_clock::time_point> backoff_until_;
  uint64_t dropped_keys_ = 0;
  bool running_ = false;
  std::thread thread_;
};

}  // namespace mori::umbp
