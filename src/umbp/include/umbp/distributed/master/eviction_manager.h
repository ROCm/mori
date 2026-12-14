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
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

class IMasterMetadataStore;
class MasterEvictStrategy;

// Fire-and-forget callback for shipping EvictKey RPCs to a peer.  The
// EvictionManager calls this once per (node_id, peer_address) group of
// victims; master state does not change as a result.  The matching
// REMOVE events arrive on the peer's next heartbeat and that's where
// the index actually shrinks.
//
// Each victim names the medium to free the key from.
//
// The implementation lives in master_server.cpp (MasterPeerStubPool)
// where the gRPC stub plumbing belongs.  Tests can swap in a fake.
class EvictKeyDispatcher {
 public:
  // Victims the peer kept for a lease (a reader's, or a lookup's the master
  // never heard of), each with how long that lease has to run.
  using LeasedKeys = std::vector<std::pair<std::string, std::chrono::milliseconds>>;

  virtual ~EvictKeyDispatcher() = default;

  virtual LeasedKeys DispatchEvictKey(const std::string& node_id, const std::string& peer_address,
                                      std::vector<EvictionVictim> victims) = 0;
};

class EvictionManager {
 public:
  // `dispatcher` is non-owning and may be null — when null the loop
  // logs intent but does not ship EvictKey RPCs (useful for routing-
  // only tests).  Master-server-side construction passes a concrete
  // MasterPeerStubPool here.
  //
  // `strategy` is the victim-selection policy; null installs the default
  // LruMasterEvictStrategy (the single default-fallback site).
  EvictionManager(IMasterMetadataStore& store, const EvictionConfig& config,
                  EvictKeyDispatcher* dispatcher = nullptr,
                  std::unique_ptr<MasterEvictStrategy> strategy = nullptr);
  ~EvictionManager();

  EvictionManager(const EvictionManager&) = delete;
  EvictionManager& operator=(const EvictionManager&) = delete;

  void Start();
  void Stop();

  // A peer-driven node evicts at its own watermarks and asks for candidates
  // (SelectPeerEvictionCandidates); rounds skip it.  In memory only: peers
  // re-assert it on every heartbeat.
  void SetPeerDriven(const std::string& node_id, bool peer_driven);
  bool PeerDriven(const std::string& node_id) const;

  // Whether victims a peer kept for a lease are leased here for the time it
  // reported (on by default).  Off emulates an older master, which picks
  // them again every round.  Set before Start().
  void SetLeaseFeedback(bool enabled) { lease_feedback_ = enabled; }

  // Test seam: one synchronous round.
  void RunOnceForTest() { RunOnce(); }

 private:
  void EvictionLoop();

  // One synchronous eviction pass: detect overloaded node-tiers, ask the
  // strategy for victims, and dispatch EvictKey.  Driven by the Start()
  // background timer loop.
  void RunOnce();

  IMasterMetadataStore& store_;
  EvictionConfig config_;
  EvictKeyDispatcher* dispatcher_;
  std::unique_ptr<MasterEvictStrategy> strategy_;
  std::thread thread_;
  std::atomic<bool> running_{false};
  std::mutex cv_mutex_;
  std::condition_variable cv_;
  bool lease_feedback_ = true;
  mutable std::mutex peer_driven_mutex_;
  std::unordered_set<std::string> peer_driven_;
};

// Server cap on one GetEvictionCandidates reply.
constexpr size_t kMaxPeerEvictionCandidates = 4096;

// `node_id`'s keys on `tier` (and `logical_tier`, if non-empty), least
// recently accessed first, until their sizes cover `bytes` or `max_keys` is
// reached (0: kMaxPeerEvictionCandidates).  Master-leased keys are skipped.
std::vector<EvictionCandidate> SelectPeerEvictionCandidates(
    const IMasterMetadataStore& store, const std::string& node_id, TierType tier,
    const std::string& logical_tier, uint64_t bytes, size_t max_keys,
    std::chrono::system_clock::time_point now);

}  // namespace mori::umbp
