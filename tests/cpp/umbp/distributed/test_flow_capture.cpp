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
#include <sys/stat.h>

#include <chrono>
#include <thread>
#include <vector>

#include "flow_capture_test.h"

namespace mori::umbp::flow::test {

TEST(FlowCapture, InvalidConfigurationDoesNotCapture) {
  Capture output;
  output.Set("PATH", "");
  EXPECT_FALSE(Session::StartFromEnv());
  EXPECT_FALSE(Batch(Event::Probe));
  output.Set("PATH", output.path);
  output.Set("MS", "99");
  EXPECT_FALSE(Session::StartFromEnv());
  output.Set("MS", "100");
  output.Set("INSTANCE", "invalid\"\n");
  EXPECT_FALSE(Session::StartFromEnv());
  output.Set("INSTANCE", "P0");
  output.Set("L1_PEERS", "a,b,c,d,e,f,g,h,i");
  EXPECT_FALSE(Session::StartFromEnv());
  output.Set("L1_PEERS", "P0");
  EXPECT_FALSE(Session::StartFromEnv());
  output.Set("L1_PEERS", "D0");
  output.Set("STORE_NODES", "node=a,node=b");
  EXPECT_FALSE(Session::StartFromEnv());
  EXPECT_FALSE(Enabled());
  EXPECT_EQ(access(output.path.c_str(), F_OK), -1);
}

TEST(FlowCapture, PrivateExclusiveFileAndStableAliases) {
  Capture output;
  auto session = Session::StartFromEnv();
  ASSERT_TRUE(session);
  ASSERT_TRUE(Enabled());
  EXPECT_FALSE(Session::StartFromEnv());
  struct stat info{};
  ASSERT_EQ(stat(output.path.c_str(), &info), 0);
  EXPECT_EQ(info.st_mode & 0777, 0600);
  Batch(Event::PeerCopy).Peer(0, {3, 192});
  Batch(Event::PeerCopy).Peer(88, {1, 64});
  Batch(Event::StoreRead).Add("private-node", {4, 256});
  Batch(Event::StoreRead).Add("secret-remote", {1, 32});
  Record(Event::SsdResolve, {4, 2048, 1, 2, 3});
  session.reset();
  EXPECT_FALSE(Enabled());
  const auto rows = output.Read();
  EXPECT_NE(rows.find(R"("phase":"start","peers":["D0"],"nodes":["D0"],"rows":[])"),
            std::string::npos);
  EXPECT_NE(rows.find(R"("phase":"stop")"), std::string::npos);
  EXPECT_NE(rows.find(R"(["peer_copy","D0",3,192,0,0,0])"), std::string::npos);
  EXPECT_NE(rows.find(R"(["peer_copy","other",1,64,0,0,0])"), std::string::npos);
  EXPECT_NE(rows.find(R"(["store_read","D0",4,256,0,0,0])"), std::string::npos);
  EXPECT_NE(rows.find(R"(["store_read","other",1,32,0,0,0])"), std::string::npos);
  EXPECT_NE(rows.find(R"(["ssd_resolve","P0",4,2048,1,2,3])"), std::string::npos);
  EXPECT_EQ(rows.find("private-node"), std::string::npos);
  EXPECT_EQ(rows.find("secret-remote"), std::string::npos);
  EXPECT_FALSE(Session::StartFromEnv());
  EXPECT_EQ(rows, output.Read());
}

TEST(FlowCapture, ConcurrentWritersCumulativeTicksAndLateCompletion) {
  Capture output;
  auto session = Session::StartFromEnv();
  ASSERT_TRUE(session);
  auto late = std::make_unique<Batch>(Event::Probe);
  late->Add({}, {777});
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([] {
      for (int j = 0; j < 1000; ++j) Record(Event::Probe, {1, 0, 1});
    });
  }
  for (auto& worker : workers) worker.join();
  for (int i = 0; i < 100 && output.Read().find("\"tick\"") == std::string::npos; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  session.reset();
  const auto rows = output.Read();
  EXPECT_NE(rows.find("\"tick\""), std::string::npos);
  EXPECT_NE(rows.find(R"("phase":"stop","rows":[["probe","P0",4000,0,4000,0,0]])"),
            std::string::npos);
  Capture fresh;
  session = Session::StartFromEnv();
  ASSERT_TRUE(session);
  late.reset();
  Record(Event::Probe, {1});
  session.reset();
  EXPECT_NE(fresh.Read().find(R"(["probe","P0",1,0,0,0,0])"), std::string::npos);
  EXPECT_EQ(rows, output.Read());
}
}  // namespace mori::umbp::flow::test
