# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""CPU-only regression for the combined GEM/process-watch wire protocol.

Compiles the actual ipc.cpp without HIP, gRPC or a standalone server. This
checks FD framing only; server process-exit cleanup needs the integration tests.
"""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = r"""
#include "umbp/standalone/ipc.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <fcntl.h>
#include <unistd.h>
#include <cassert>
#include <cstring>
#include <thread>
#include <iostream>
using namespace mori::umbp::standalone;
int main() {
  static_assert(kGpuFdRegistrationVersion != kProcessWatchVersion);
  const uint32_t versions[] = {kFdRegistrationVersion, kGpuFdRegistrationVersion,
    kWatchedFdRegistrationVersion, kProcessWatchVersion, kWatchedGpuFdRegistrationVersion};
  for (auto expected : versions) {
    const bool watch = expected == kProcessWatchVersion;
    const bool gpu = expected == kGpuFdRegistrationVersion || expected == kWatchedGpuFdRegistrationVersion;
    std::string path = "/tmp/umbp-wire-" + std::to_string(getpid()) + ".sock";
    int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    assert(listener >= 0);
    sockaddr_un address{}; address.sun_family = AF_UNIX;
    std::strncpy(address.sun_path, path.c_str(), sizeof(address.sun_path)-1);
    assert(bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    assert(listen(listener, 1) == 0);
    std::thread receiver([&] {
      int connection = accept(listener, nullptr, nullptr); assert(connection >= 0);
      FdRegistrationMessage message; std::string error;
      int fd = RecvFdRegistration(connection, &message, &error);
      assert(fd >= 0);
      assert(message.version == expected);
      assert(message.worker_base == (watch ? 0 : 4096));
      assert(message.size == (watch ? 0 : 8192));
      assert(message.device_id == (gpu ? 7 : -1));
      assert(fcntl(fd, F_GETFD) & FD_CLOEXEC);
      close(fd); assert(SendStatus(connection, 0)); close(connection);
    });
    int fd = open("/dev/null", O_RDONLY | O_CLOEXEC); assert(fd >= 0);
    std::string error;
    uint32_t version = expected == kWatchedGpuFdRegistrationVersion
                       ? kWatchedFdRegistrationVersion : expected;
    assert(SendFdRegistration(path, fd, "wire-test", watch ? 0 : 4096,
      watch ? 0 : 8192, 1000, &error, version, gpu ? 7 : -1) == 0);
    close(fd); receiver.join(); close(listener); unlink(path.c_str());
  }
  std::cout << "PASS: five distinct wire versions, FD ownership and GPU extension\n";
}
"""


@unittest.skipUnless(os.name == "posix" and shutil.which("g++"), "requires Linux g++")
class StandaloneIpcWireTest(unittest.TestCase):
    def test_legacy_and_watched_frames(self):
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "wire.cpp"
            binary = Path(directory) / "wire"
            source.write_text(SOURCE)
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-I",
                    str(root / "src/umbp/include"),
                    str(source),
                    str(root / "src/umbp/standalone/ipc.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
                timeout=60,
            )
            subprocess.run([str(binary)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
