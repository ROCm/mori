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
#include <gtest/gtest.h>

#include <chrono>
#include <string>
#include <unordered_set>

#include "umbp/distributed/unreadable_peers.h"

namespace mori::umbp {
namespace {

using namespace std::chrono_literals;
using Nodes = std::unordered_set<std::string>;

TEST(UnreadablePeersTest, NodeIsLeftOutLongerEveryTimeItFailsAgain) {
  UnreadablePeers peers;
  auto now = UnreadablePeers::Clock::now();
  EXPECT_TRUE(peers.Current(now).empty());
  for (const auto pause : {2s, 4s, 8s, 16s, 32s, 60s, 60s}) {
    peers.Failed("a", now);
    peers.Failed("a", now + 1s);  // the others under way count as one
    EXPECT_EQ(peers.Current(now + pause - 1ms), Nodes{"a"});
    EXPECT_TRUE(peers.Current(now + pause).empty());
    now += pause;
  }
  peers.Failed("b", now);
  peers.Worked("a");
  EXPECT_EQ(peers.Current(now), Nodes{"b"});
  peers.Failed("a", now);
  EXPECT_TRUE(peers.Current(now + 2s).empty());  // starts over
}

// Which can be the fault of a NIC on this side, while others here reach the node.
TEST(UnreadablePeersTest, FailedTransfersTakeTwoInARow) {
  UnreadablePeers peers;
  const auto t = UnreadablePeers::Clock::now();
  EXPECT_FALSE(peers.TransferFailed("a", /*started=*/t, /*now=*/t + 1s));
  EXPECT_TRUE(peers.Current(t + 2s).empty());
  peers.Worked("a");
  EXPECT_FALSE(peers.TransferFailed("a", t + 2s, t + 3s));
  // One broken connection fails all that are under way over it.
  EXPECT_FALSE(peers.TransferFailed("a", t + 2s, t + 3s));
  EXPECT_FALSE(peers.TransferFailed("a", t + 2900ms, t + 4s));
  EXPECT_TRUE(peers.Current(t + 4s).empty());
  EXPECT_TRUE(peers.TransferFailed("a", t + 3s, t + 5s));
  EXPECT_TRUE(peers.TransferFailed("a", t + 4s, t + 6s));
  EXPECT_EQ(peers.Current(t + 6s), Nodes{"a"});
  EXPECT_TRUE(peers.Current(t + 7s).empty());
  // Those from before the pause say nothing new after it, and the next one counts at once.
  EXPECT_FALSE(peers.TransferFailed("a", t + 4s, t + 8s));
  EXPECT_TRUE(peers.TransferFailed("a", t + 8s, t + 9s));
  EXPECT_EQ(peers.Current(t + 12s), Nodes{"a"});
}

TEST(UnreadableKeysTest, KeyIsLeftOutForAWhile) {
  UnreadableKeys keys;
  const auto now = UnreadableKeys::Clock::now();
  EXPECT_FALSE(keys.LeftOut("a", now));
  keys.Failed("a", now);
  keys.Failed("b", now + 4900ms);
  EXPECT_TRUE(keys.LeftOut("a", now + 4900ms));
  EXPECT_FALSE(keys.LeftOut("c", now + 4900ms));
  EXPECT_TRUE(keys.LeftOut("b", now + 9900ms));  // five seconds at least
  EXPECT_FALSE(keys.LeftOut("a", now + 10s));
  EXPECT_FALSE(keys.LeftOut("b", now + 10s));
  keys.Failed("a", now + 60s);
  EXPECT_TRUE(keys.LeftOut("a", now + 64s));
  EXPECT_FALSE(keys.LeftOut("a", now + 90s));
}

}  // namespace
}  // namespace mori::umbp
