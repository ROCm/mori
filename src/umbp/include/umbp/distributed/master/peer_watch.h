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

#include <grpcpp/grpcpp.h>

#include <chrono>
#include <climits>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp/common/grpc_limits.h"

namespace mori::umbp {

// Finds out at once that a node's process is gone, from the connection to its
// peer service.  The heartbeats it misses say so only after half a minute, and
// until then the master goes on sending the other nodes there: it answers their
// lookups with keys nobody can read any more, and a load that fails can cost an
// engine the request.
//
// A node is gone when that connection broke and cannot be made again, or when it
// broke and another node has registered with the address: then it may have been
// made again, to the next process there.  A ping that is not answered breaks it.  One the master
// never reached, for instance because the network allows only the other direction, is left to its
// heartbeats.  A node taken for gone by mistake learns of it with its next
// heartbeat and reports itself again.
class PeerWatch {
 public:
  // `on_gone` runs on the watch's thread, or in Add().
  explicit PeerWatch(std::function<void(const std::string& node_id)> on_gone)
      : on_gone_(std::move(on_gone)), thread_([this] { Loop(); }) {}
  ~PeerWatch() { Stop(); }
  PeerWatch(const PeerWatch&) = delete;
  PeerWatch& operator=(const PeerWatch&) = delete;

  void Add(const std::string& node_id, const std::string& peer_address) {
    std::vector<std::string> gone;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return;
      DropLocked(node_id);
      for (const auto& [id, peer] : peers_) {
        if (peer->address != peer_address) continue;
        peer->replaced = true;
        if (Gone(*peer)) gone.push_back(id);
      }
      for (const auto& id : gone) DropLocked(id);
      grpc::ChannelArguments args = PeerChannelArgs();
      args.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);     // a connection of its own
      args.SetInt(GRPC_ARG_CLIENT_IDLE_TIMEOUT_MS, INT_MAX);  // which carries no calls
      // An older node ends a connection with nothing but pings.  It is made again,
      // and gRPC doubles the time between them.
      args.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
      args.SetInt(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
      auto* peer = new Peer{
          node_id, peer_address,
          grpc::CreateCustomChannel(peer_address, grpc::InsecureChannelCredentials(), args)};
      peer->state = peer->channel->GetState(/*try_to_connect=*/true);
      peers_[node_id] = peer;
      Wait(peer);
    }
    for (const auto& id : gone) on_gone_(id);
  }

  void Remove(const std::string& node_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    DropLocked(node_id);
  }

  // on_gone does not run after this.
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
    }
    queue_.Shutdown();
    thread_.join();
  }

 private:
  struct Peer {
    std::string node_id;
    std::string address;
    std::shared_ptr<grpc::Channel> channel;
    grpc_connectivity_state state;  // when last looked at
    bool broke = false;
    bool replaced = false;  // another node registered with the address
    bool dropped = false;
  };

  static bool Gone(const Peer& peer) {
    return peer.broke && (peer.replaced || peer.state == GRPC_CHANNEL_TRANSIENT_FAILURE);
  }

  void DropLocked(const std::string& node_id) {
    const auto it = peers_.find(node_id);
    if (it == peers_.end()) return;
    it->second->dropped = true;
    peers_.erase(it);
  }

  // Each peer has one wait in the queue, which owns it, until it is dropped.
  // Waiting is also what makes gRPC read these connections: nothing else does
  // where the server's threads poll for the server alone.
  void Wait(Peer* peer) {
    constexpr auto kLonger = std::chrono::milliseconds(500);  // Stop() waits for it
    peer->channel->NotifyOnStateChange(peer->state, std::chrono::system_clock::now() + kLonger,
                                       &queue_, peer);
  }

  void Loop() {
    void* tag;
    bool changed;
    while (queue_.Next(&tag, &changed)) {
      std::unique_ptr<Peer> peer(static_cast<Peer*>(tag));
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || peer->dropped) continue;
        const auto was =
            std::exchange(peer->state, peer->channel->GetState(/*try_to_connect=*/true));
        // `changed` alone misses what happens just as the wait times out, and the
        // states alone a connection that was made again since.
        peer->broke |= was == GRPC_CHANNEL_READY && (changed || peer->state != GRPC_CHANNEL_READY);
        if (!Gone(*peer)) {
          Wait(peer.release());
          continue;
        }
        peers_.erase(peer->node_id);
      }
      on_gone_(peer->node_id);
    }
  }

  const std::function<void(const std::string&)> on_gone_;
  std::mutex mutex_;  // everything below, and the peers' fields
  bool stopping_ = false;
  std::unordered_map<std::string, Peer*> peers_;
  grpc::CompletionQueue queue_;
  std::thread thread_;
};

}  // namespace mori::umbp
