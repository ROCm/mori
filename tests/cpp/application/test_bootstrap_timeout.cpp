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
// A bootstrap collective with a peer that has stopped taking part fails after
// MORI_BOOTSTRAP_IO_TIMEOUT instead of waiting forever. No GPU and no NIC.
#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mori/application/bootstrap/local_bootstrap.hpp"
#include "mori/application/bootstrap/socket_bootstrap.hpp"

using mori::application::LocalBootstrapNetwork;
using mori::application::SocketBootstrapNetwork;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int kLimitSecs = 2;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

int FreePort() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t len = sizeof(addr);
  bind(fd, reinterpret_cast<sockaddr*>(&addr), len);
  getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
  close(fd);
  return ntohs(addr.sin_port);
}

// Runs body(network, rank) on two connected ranks, one thread each.
void OnTwoRanks(const std::function<void(SocketBootstrapNetwork&, int)>& body) {
  const auto id = SocketBootstrapNetwork::GenerateUniqueId("127.0.0.1", FreePort());
  std::vector<std::thread> ranks;
  for (int rank = 0; rank < 2; ++rank) {
    ranks.emplace_back([&, rank] {
      SocketBootstrapNetwork net(id, rank, 2);
      net.Initialize();
      body(net, rank);
      net.Finalize();
    });
  }
  for (auto& t : ranks) t.join();
}

// Rank 0 calls op; rank 1 stays connected and silent. Returns how long rank 0 took to fail.
double TimeToFail(const std::function<void(SocketBootstrapNetwork&)>& op) {
  std::atomic<bool> done{false};
  double took = -1;
  OnTwoRanks([&](SocketBootstrapNetwork& net, int rank) {
    if (rank == 1) {
      while (!done) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return;
    }
    const auto start = Clock::now();
    EXPECT_THROW(op(net), std::runtime_error);
    took = Seconds(start);
    done = true;
  });
  return took;
}
}  // namespace

TEST(BootstrapTimeout, AllgatherWithASilentPeer) {
  int mine = 7, all[2];
  const double took =
      TimeToFail([&](SocketBootstrapNetwork& net) { net.Allgather(&mine, all, sizeof(int)); });
  EXPECT_GT(took, kLimitSecs * 0.8);
  EXPECT_LT(took, kLimitSecs * 3);
}

TEST(BootstrapTimeout, BarrierWithASilentPeer) {
  const double took = TimeToFail([](SocketBootstrapNetwork& net) { net.Barrier(); });
  EXPECT_GT(took, kLimitSecs * 0.8);
  EXPECT_LT(took, kLimitSecs * 3);
}

// Rank 1 comes after rank 0 has given up. What it sent for that collective must not be taken for a
// part of the next one, so there is no next one on either rank.
TEST(BootstrapTimeout, NoCollectiveAfterAFailedOne) {
  std::atomic<bool> failed{false};
  OnTwoRanks([&](SocketBootstrapNetwork& net, int rank) {
    int mine = 7, all[2];
    if (rank == 1) {
      while (!failed) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    try {  // rank 1 may find what rank 0 had sent before it gave up
      net.Allgather(&mine, all, sizeof(int));
      EXPECT_EQ(rank, 1);
    } catch (const std::runtime_error&) {
    }
    failed = true;
    const auto start = Clock::now();
    EXPECT_THROW(net.Allgather(&mine, all, sizeof(int)), std::runtime_error);
    EXPECT_THROW(net.Barrier(), std::runtime_error);
    EXPECT_LT(Seconds(start), kLimitSecs * 0.5);
  });
}

// Rank 1 never comes, so Initialize() throws.
TEST(BootstrapTimeout, AFailedInitializeClosesItsSockets) {
  auto open = [] {
    int n = 0;
    for (int fd = 0; fd < 1024; ++fd) n += fcntl(fd, F_GETFD) != -1;
    return n;
  };
  const int before = open();
  SocketBootstrapNetwork net(SocketBootstrapNetwork::GenerateUniqueId("127.0.0.1", FreePort()), 0,
                             2);
  EXPECT_THROW(net.Initialize(), std::runtime_error);
  net.Finalize();
  EXPECT_EQ(open(), before);
}

// Signals that interrupt the wait do not end it early.
TEST(BootstrapTimeout, SignalsDoNotEndTheWait) {
  struct sigaction sa = {};
  sa.sa_handler = [](int) {};
  sigaction(SIGUSR1, &sa, nullptr);
  std::atomic<bool> stop{false};
  const double took = TimeToFail([&](SocketBootstrapNetwork& net) {
    const pthread_t self = pthread_self();
    std::thread pest([&] {
      while (!stop) {
        pthread_kill(self, SIGUSR1);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
    struct Join {
      std::atomic<bool>& stop;
      std::thread& t;
      ~Join() {
        stop = true;
        t.join();
      }
    } join{stop, pest};
    net.Barrier();
  });
  EXPECT_GT(took, kLimitSecs * 0.8);
  EXPECT_LT(took, kLimitSecs * 3);
}

TEST(BootstrapTimeout, ALatePeerWithinTheLimit) {
  OnTwoRanks([](SocketBootstrapNetwork& net, int rank) {
    int all[2] = {-1, -1};
    for (int late = 0; late < 2; ++late) {
      if (rank == late) std::this_thread::sleep_for(std::chrono::milliseconds(700));
      int mine = 10 * late + rank;
      net.Allgather(&mine, all, sizeof(int));
      EXPECT_EQ(all[0], 10 * late);
      EXPECT_EQ(all[1], 10 * late + 1);
      net.Barrier();
    }
  });
}

TEST(BootstrapTimeout, FdExchangeWithAMissingPeer) {
  const std::string base = "/tmp/mori_bootstrap_timeout_" + std::to_string(getpid()) + "_";
  LocalBootstrapNetwork net(0, 2, base);
  net.Initialize();
  std::vector<std::vector<int>> fds;
  const auto start = Clock::now();
  EXPECT_FALSE(net.ExchangeFileDescriptors({STDIN_FILENO}, fds));
  EXPECT_GT(Seconds(start), kLimitSecs * 0.8);
  EXPECT_LT(Seconds(start), kLimitSecs * 3);
}

int main(int argc, char** argv) {
  setenv("MORI_BOOTSTRAP_TIMEOUT", std::to_string(kLimitSecs).c_str(), 1);
  setenv("MORI_BOOTSTRAP_IO_TIMEOUT", std::to_string(kLimitSecs).c_str(), 1);
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
