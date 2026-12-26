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
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <string>
#include <utility>

#include "umbp/common/config.h"
#include "umbp/standalone/standalone_process_client.h"

namespace mori::umbp {
namespace {

UMBPConfig StandaloneConfig() {
  UMBPConfig config;
  config.ssd.enabled = false;
  UMBPStandaloneProcessConfig standalone;
  standalone.address = "unix:///tmp/umbp-config-test.sock";
  config.standalone_process = standalone;
  return config;
}

TEST(StorageConfig, HipHostMallocExcludesHugepagesAndNumaNodes) {
  UMBPConfig config;
  config.ssd.enabled = false;
  config.dram.use_hip_host_malloc = true;
  std::string error;
  EXPECT_TRUE(config.ValidateStorageConfig(&error)) << error;
  config.dram.use_hugepages = true;
  EXPECT_FALSE(config.ValidateStorageConfig(&error));
  EXPECT_NE(error.find("use_hip_host_malloc"), std::string::npos);
  config.dram.use_hugepages = false;
  config.dram.numa_nodes = {0};
  EXPECT_FALSE(config.ValidateStorageConfig(&error));
}

TEST(StandaloneConfig, ExistingAttachmentNeedsNoServerPolicy) {
  auto config = StandaloneConfig();
  std::string error;
  EXPECT_TRUE(config.Validate(&error)) << error;
}

TEST(StandaloneConfig, AcceptsPolicyForAutoStartedServer) {
  auto config = StandaloneConfig();
  auto& standalone = *config.standalone_process;
  standalone.auto_start = true;
  config.backend_policy_path = "/tmp/dram-ssd-policy.json";
  config.page_size = 4096;
  std::string error;
  EXPECT_TRUE(config.Validate(&error)) << error;
}

TEST(StandaloneConfig, RejectsPolicyWhenOnlyAttachingToServer) {
  auto config = StandaloneConfig();
  config.backend_policy_path = "/tmp/dram-ssd-policy.json";
  std::string error;
  EXPECT_FALSE(config.Validate(&error));
  EXPECT_NE(error.find("standalone storage settings require auto_start"), std::string::npos);
}

TEST(StandaloneConfig, RejectsZeroPageSizeForServerPolicy) {
  auto config = StandaloneConfig();
  auto& standalone = *config.standalone_process;
  standalone.auto_start = true;
  config.backend_policy_path = "/tmp/dram-ssd-policy.json";
  config.page_size = 0;
  std::string error;
  EXPECT_FALSE(config.Validate(&error));
  EXPECT_EQ(error, "page_size must be > 0 when supplied");
}

// The server reads its SSD band from the environment.  The client unsets
// both watermarks, but it inherited UMBP_SSD_HIGH_WM=0.95.  The server must get
// the band of the client (0.99 / 0.97), not 0.95 / 0.97.
TEST(StandaloneConfig, ServerGetsTheWatermarksOfTheClient) {
  ASSERT_EQ(setenv("UMBP_SSD_HIGH_WM", "0.95", 1), 0);
  UMBPConfig config;
  config.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  config.ssd.high_watermark.reset();
  config.ssd.low_watermark.reset();
  const std::pair<double, double> band{0.99, 0.97};
  ASSERT_EQ(config.ssd.EffectiveWatermarks(), band);
  // ExportServerEnv changes the environment.  Thus a child process calls it, as
  // the client does.
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    standalone::ExportServerEnv(config, "unix:///tmp/umbp-config-test.sock");
    const UMBPConfig server;  // The server reads its config from the environment.
    const bool same = std::getenv("UMBP_SSD_HIGH_WM") == nullptr &&
                      std::getenv("UMBP_SSD_LOW_WM") == nullptr &&
                      server.ssd.EffectiveWatermarks() == band;
    _exit(same ? 0 : 1);
  }
  unsetenv("UMBP_SSD_HIGH_WM");
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "status " << status;
}

TEST(StorageConfig, RejectsConflictingDistributedPolicy) {
  UMBPConfig config;
  config.distributed = UMBPDistributedConfig{};
  config.backend_policy_path = "/tmp/shared.json";
  config.distributed->backend_policy_path = "/tmp/other.json";
  std::string error;
  EXPECT_FALSE(config.ValidateStorageConfig(&error));
  EXPECT_EQ(error, "backend_policy_path conflicts with distributed.backend_policy_path");
}

TEST(StorageConfig, RejectsConflictingDistributedPageSize) {
  UMBPConfig config;
  config.distributed = UMBPDistributedConfig{};
  config.page_size = 4096;
  config.distributed->dram_page_size = 8192;
  std::string error;
  EXPECT_FALSE(config.ValidateStorageConfig(&error));
  EXPECT_EQ(error, "page_size conflicts with distributed.dram_page_size");
}

TEST(StorageConfig, AllowsMatchingSharedAndDistributedSettings) {
  UMBPConfig config;
  config.distributed = UMBPDistributedConfig{};
  config.backend_policy_path = "/tmp/shared.json";
  config.distributed->backend_policy_path = config.backend_policy_path;
  config.page_size = 4096;
  config.distributed->dram_page_size = *config.page_size;
  std::string error;
  EXPECT_TRUE(config.ValidateStorageConfig(&error)) << error;
}

TEST(StorageConfig, DefaultConstructionReadsEnvironment) {
  ASSERT_EQ(setenv("UMBP_SIM_ENABLE", "1", 1), 0);
  ASSERT_EQ(setenv("UMBP_SIM_PROFILE", "/tmp/sim-profile.json", 1), 0);
  ASSERT_EQ(setenv("UMBP_DRAM_CAPACITY", "12345", 1), 0);
  const UMBPConfig config;
  unsetenv("UMBP_SIM_ENABLE");
  unsetenv("UMBP_SIM_PROFILE");
  unsetenv("UMBP_DRAM_CAPACITY");
  EXPECT_TRUE(config.sim.enabled);
  EXPECT_EQ(config.sim.profile_path, "/tmp/sim-profile.json");
  EXPECT_EQ(config.dram.capacity_bytes, 12345u);
  EXPECT_FALSE(UMBPConfig().sim.enabled);
}

}  // namespace
}  // namespace mori::umbp
