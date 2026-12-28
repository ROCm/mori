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

#include <signal.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <initializer_list>

namespace mori::umbp {

// Has a process that crashes close its connections first. The kernel does that
// only when the process is gone, which it is once its core is written: half a
// minute for a standalone server on a node with 8 GPUs. Until then its callers wait
// for an answer, and the master keeps sending other nodes there.
//
// The process then ends as it would have, core included. For the main() of a
// process that is a server and nothing else.
inline void HangUpOnCrash() {
  struct sigaction hang_up{};
  hang_up.sa_flags = SA_SIGINFO | SA_RESETHAND;
  hang_up.sa_sigaction = [](int signal, siginfo_t* info, void*) {
    // The lowest free number is taken for each new fd, so this covers them all. What
    // is not a socket is left alone.
    for (int fd = 3; fd < 65536; ++fd) shutdown(fd, SHUT_RDWR);
    // The default is back in place, and ends the process on return. The fault may not
    // happen again by itself; sent like this, the core shows it all the same.
    if (syscall(SYS_rt_tgsigqueueinfo, getpid(), syscall(SYS_gettid), signal, info) != 0)
      raise(signal);
  };
  for (const int signal : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL}) {
    struct sigaction present{};
    if (sigaction(signal, nullptr, &present) == 0 && present.sa_handler == SIG_DFL)
      sigaction(signal, &hang_up, nullptr);
  }
}

}  // namespace mori::umbp
