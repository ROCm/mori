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

#include <grpc/support/time.h>
#include <grpcpp/grpcpp.h>

#include <chrono>

namespace mori::umbp {

// Tells whether a channel has been without a connection at any time since the
// last call of Lost().  Looking at the state now and then is not enough: a call
// reconnects on its own, and whoever looks after that takes the server's
// successor, which knows nothing of its clients, for the server.
class ConnectionWatch {
 public:
  // Lost() is to be called about this often, or more.
  static constexpr std::chrono::milliseconds kPeriod{50};

  explicit ConnectionWatch(grpc::Channel& channel) : channel_(channel) { Watch(); }
  ~ConnectionWatch() {
    queue_.Shutdown();
    void* tag;
    bool changed;
    while (queue_.Next(&tag, &changed)) {
    }
  }
  ConnectionWatch(const ConnectionWatch&) = delete;
  ConnectionWatch& operator=(const ConnectionWatch&) = delete;

  bool Lost() {
    void* tag;
    bool changed, lost = false;
    // Not until now: gRPC rounds that up, and waits a millisecond.
    const auto past = gpr_inf_past(GPR_CLOCK_REALTIME);
    while (queue_.AsyncNext(&tag, &changed, past) == grpc::CompletionQueue::GOT_EVENT) {
      lost |= changed;
    }
    if (lost || std::chrono::steady_clock::now() >= next_) Watch();
    return lost;
  }

 private:
  // Overlaps the next one, so that no moment goes unobserved.
  void Watch() {
    next_ = std::chrono::steady_clock::now() + kPeriod;
    channel_.NotifyOnStateChange(GRPC_CHANNEL_READY, std::chrono::system_clock::now() + 2 * kPeriod,
                                 &queue_, /*tag=*/nullptr);
  }

  grpc::Channel& channel_;
  grpc::CompletionQueue queue_;
  std::chrono::steady_clock::time_point next_;
};

}  // namespace mori::umbp
