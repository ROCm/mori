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

#include <sys/socket.h>
#include <sys/time.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <string>

namespace mori {
namespace application {

// The variable in ms, or `otherwise` seconds when unset or not a positive number of seconds.
inline int BootstrapEnvMs(const char* name, int otherwise) {
  constexpr int kMaxSecs = std::numeric_limits<int>::max() / 1000;
  int secs = 0;
  if (const char* s = std::getenv(name)) {
    try {
      secs = std::clamp(std::stoi(s), 0, kMaxSecs);
    } catch (...) {
    }
  }
  return (secs > 0 ? secs : otherwise) * 1000;
}

// Budget of each rendezvous step (connect, accept). 300 s: the root can be slow to accept.
inline int BootstrapTimeoutMs() {
  static const int kMs = BootstrapEnvMs("MORI_BOOTSTRAP_TIMEOUT", 300);
  return kMs;
}

// How long an established connection may move no byte. A variable of its own, with a long default:
// between two host collectives a rank may load a model or compile kernels.
inline int BootstrapIoTimeoutMs() {
  static const int kMs = BootstrapEnvMs("MORI_BOOTSTRAP_IO_TIMEOUT", 1800);
  return kMs;
}

// After BootstrapIoTimeoutMs() without progress, a send, recv or accept on fd fails with EAGAIN.
inline void BoundSocketIo(int fd) {
  const int ms = BootstrapIoTimeoutMs();
  const struct timeval tv = {ms / 1000, (ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// Whether the last failed call on a BoundSocketIo() socket ran out of time.
inline bool SocketIoTimedOut() { return errno == EAGAIN || errno == EWOULDBLOCK; }

}  // namespace application
}  // namespace mori
