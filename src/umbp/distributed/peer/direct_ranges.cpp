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
#include "umbp/distributed/peer/direct_ranges.h"

#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <thread>

namespace mori::umbp {
namespace {

// Whether the host is there and refuses a connection to this port.
bool NobodyListens(const std::string& address) {
  const size_t colon = address.rfind(':');
  if (colon == std::string::npos) return false;
  std::string host = address.substr(0, colon);
  if (host.size() > 2 && host.front() == '[' && host.back() == ']')
    host = host.substr(1, host.size() - 2);
  addrinfo hints{}, *found = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), address.c_str() + colon + 1, &hints, &found) != 0) return false;
  bool refused = false;
  for (const addrinfo* at = found; at != nullptr; at = at->ai_next) {
    const int sock = socket(at->ai_family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (sock < 0) continue;
    int error = connect(sock, at->ai_addr, at->ai_addrlen) == 0 ? 0 : errno;
    pollfd done{sock, POLLOUT, 0};
    socklen_t size = sizeof(error);
    if (error == EINPROGRESS && poll(&done, 1, 1000) == 1)
      getsockopt(sock, SOL_SOCKET, SO_ERROR, &error, &size);
    close(sock);
    refused = error == ECONNREFUSED;
    if (!refused) break;
  }
  freeaddrinfo(found);
  return refused;
}

}  // namespace

bool DirectCopiesEnded(::umbp::UMBPPeer::Stub* stub, const std::string& address,
                       const ::umbp::BatchAbortSlotsRequest& end,
                       std::atomic<int64_t>* closed_since, const std::function<bool()>& give_up) {
  using Clock = std::chrono::steady_clock;
  constexpr auto kAskFor = std::chrono::seconds(60);
  constexpr auto kQueued = std::chrono::seconds(2);
  const auto until = Clock::now() + kAskFor;
  while (!give_up()) {
    ::umbp::BatchAbortSlotsResponse response;
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
    const grpc::Status status = stub->BatchAbortSlots(&context, end, &response);
    if (status.ok()) {
      // It keeps the slot of a copy that it knows no end of itself.
      const auto& gone = response.success();
      return std::all_of(gone.begin(), gone.end(), [](bool slot) { return slot; }) &&
             (end.pushes_up_to() == 0 || response.pushes_ended());
    }
    if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) break;
    if (NobodyListens(address)) {
      const int64_t now = std::chrono::nanoseconds(Clock::now().time_since_epoch()).count();
      int64_t since = 0;
      if (closed_since->compare_exchange_strong(since, now)) since = now;
      std::this_thread::sleep_for(kQueued - std::chrono::nanoseconds(now - since));
      return true;
    }
    if (Clock::now() >= until) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  return false;
}

}  // namespace mori::umbp
