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
// The socket bootstrap with more ranks than fit a short listen queue, all of them on this host.

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#include "mori/application/bootstrap/socket_bootstrap.hpp"

namespace mori {
namespace application {
namespace {

int FreePort() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t len = sizeof(addr);
  const bool ok = bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                  getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0;
  close(fd);
  return ok ? ntohs(addr.sin_port) : 0;
}

// What rank `from` sends rank `to` in `round`.
int32_t Value(int from, int to, int round) { return from * 1000003 + to * 1009 + round; }

// One rank. Each round another one is late, so that the others queue up at it. Returns 0 when
// every value arrived.
int RunRank(const UniqueId& uid, int rank, int ranks, int rounds) {
  SocketBootstrapNetwork net(uid, rank, ranks);
  net.Initialize();
  std::vector<int32_t> send(ranks), recv(ranks), seen(ranks);
  for (int round = 0; round < rounds; ++round) {
    net.Allgather(&round, seen.data(), sizeof(int32_t));
    for (int peer = 0; peer < ranks; ++peer) {
      if (seen[peer] != round) return 1;
      send[peer] = Value(rank, peer, round);
    }
    if (rank == (round * 7 + 13) % ranks) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    net.AllToAll(send.data(), recv.data(), sizeof(int32_t));
    for (int peer = 0; peer < ranks; ++peer) {
      if (recv[peer] != Value(peer, rank, round)) return 2;
    }
  }
  net.Barrier();
  return 0;
}

TEST(SocketBootstrap, AllToAllReachesALateRank) {
  constexpr int kRanks = 64;
  constexpr int kRounds = 20;
  constexpr auto kLimit = std::chrono::seconds(60);
  setenv("MORI_SOCKET_IFNAME", "lo", 1);
  const int port = FreePort();
  ASSERT_GT(port, 0);
  const UniqueId uid = SocketBootstrapNetwork::GenerateUniqueId("127.0.0.1", port);

  std::vector<pid_t> pids;
  for (int rank = 0; rank < kRanks; ++rank) {
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      int rc = 3;
      try {
        rc = RunRank(uid, rank, kRanks, kRounds);
      } catch (...) {
      }
      _exit(rc);
    }
    pids.push_back(pid);
  }

  const auto deadline = std::chrono::steady_clock::now() + kLimit;
  int stuck = 0;
  for (int rank = 0; rank < kRanks; ++rank) {
    int status = 0;
    pid_t done = 0;
    while ((done = waitpid(pids[rank], &status, WNOHANG)) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (done == 0) {
      ++stuck;
      kill(pids[rank], SIGKILL);
      waitpid(pids[rank], &status, 0);
      continue;
    }
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "rank " << rank << " status " << status;
  }
  EXPECT_EQ(stuck, 0) << "ranks still waiting after 60 s";
}

}  // namespace
}  // namespace application
}  // namespace mori
