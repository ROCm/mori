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

#include <grpcpp/support/status.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/master/external_kv_reports.h"
#include "umbp/umbp_client.h"

namespace mori::umbp::standalone {

// Lightweight Master identity used only for external-KV reports on behalf of
// one worker attached to a distributed-backed standalone server. It never
// reports storage capacities or owned-KV event bundles.
class ExternalKvIdentityClient {
 public:
  struct Config {
    std::string master_address;
    std::string node_id;
    std::string node_address;
    std::string peer_address;
    std::vector<uint8_t> engine_desc_bytes;
    std::vector<std::string> tags;
    // Called when the master has nothing left of what was reported for the node_id, or for a
    // tier of it.  Others that share the id have to report theirs again.
    std::function<void()> dropped;
  };

  explicit ExternalKvIdentityClient(Config config);
  ~ExternalKvIdentityClient();

  ExternalKvIdentityClient(const ExternalKvIdentityClient&) = delete;
  ExternalKvIdentityClient& operator=(const ExternalKvIdentityClient&) = delete;

  // False only for an incomplete config.  A master that does not answer is asked
  // again until it does.
  bool Start();
  void Stop();
  const std::string& node_id() const { return config_.node_id; }
  void ReportAgain() { reports_.Lost(); }

  bool ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier);
  bool RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier);
  bool RevokeAllExternalKvBlocksAtTier(TierType tier);
  std::vector<IUMBPClient::ExternalKvMatch> MatchExternalKv(const std::vector<std::string>& hashes,
                                                            bool count_as_hit = false);
  std::vector<IUMBPClient::ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& hashes);

 private:
  bool RegisterLocked();
  void UnregisterLocked();
  bool SendHeartbeatOnceLocked();
  void HeartbeatLoop();
  // A call made while the master does not answer would only wait for its
  // deadline; the heartbeat thread finds out when it is back.
  bool Reachable() const { return registered_ && answering_; }
  bool NoteAnswer(const grpc::Status& status);  // of any call; true for OK
  bool Send(const ExternalKvReports::Change& change);

  Config config_;
  std::shared_ptr<void> channel_;
  std::unique_ptr<void, void (*)(void*)> stub_;

  std::mutex rpc_mu_;  // registration, heartbeats and unregistration, one at a time
  std::mutex cv_mu_;
  std::condition_variable cv_;
  std::thread heartbeat_thread_;
  std::atomic<bool> running_{false};
  std::atomic<bool> registered_{false};
  std::atomic<bool> answering_{true};  // the last call got an answer
  uint64_t heartbeat_interval_ms_ = 1000;
  ExternalKvReports reports_;
};

}  // namespace mori::umbp::standalone
