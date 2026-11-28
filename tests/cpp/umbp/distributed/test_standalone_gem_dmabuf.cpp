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

// Standalone-process mode with HIP GEM allocator buffers (mori.io.HipGemAllocator). They
// have no IPC handle, so the worker hands the server each buffer's dma-buf over the fd
// socket and the server maps it with hipImportExternalMemory.
//
// Runs a real umbp_standalone_server (UMBP_STANDALONE_BIN) in its own process. Needs a GPU
// and an RDMA NIC whose dma-buf MRs pin memory (the allocator pins each buffer through one;
// MORI_RDMA_DEVICES or MORI_HIP_GEM_PIN_DEVICE pick it). Skips otherwise.
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "umbp/standalone/ipc.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

extern char** environ;

namespace mori::umbp {
namespace {

constexpr size_t kMiB = size_t{1} << 20;

std::string gAddress;
pid_t gServer = -1;
std::string gServerError;  // why the server is not running, if UMBP_STANDALONE_BIN was set

std::vector<uint8_t> Pattern(size_t n, uint32_t seed) {
  std::vector<uint8_t> v(n);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& b : v) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    b = static_cast<uint8_t>(x);
  }
  return v;
}

void Fill(void* base, size_t off, size_t n, uint32_t seed) {
  auto p = Pattern(n, seed);
  ASSERT_EQ(hipMemcpy(static_cast<char*>(base) + off, p.data(), n, hipMemcpyHostToDevice),
            hipSuccess);
}

bool Holds(void* base, size_t off, size_t n, uint32_t seed) {
  std::vector<uint8_t> got(n);
  if (hipMemcpy(got.data(), static_cast<char*>(base) + off, n, hipMemcpyDeviceToHost) != hipSuccess)
    return false;
  return got == Pattern(n, seed);
}

std::unique_ptr<IUMBPClient> Connect() {
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 256 * kMiB;
  cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp;
  sp.address = gAddress;
  sp.startup_timeout_ms = 60000;
  cfg.standalone_process = sp;
  auto client = CreateUMBPClient(cfg);
  EXPECT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);
  return client;
}

void* GemAlloc(size_t size, int device) {
  return mori_hip_gem_malloc(static_cast<ssize_t>(size), device, nullptr);
}

void GemFree(void* ptr, size_t size, int device) {
  mori_hip_gem_free(ptr, static_cast<ssize_t>(size), device, nullptr);
}

class StandaloneGemDmabufTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const char* bin = std::getenv("UMBP_STANDALONE_BIN");
    if (!bin || !bin[0]) return;
    gAddress = "unix:///tmp/umbp_gem_dmabuf_" + std::to_string(getpid()) + ".grpc.sock";
    unlink(standalone::UnixPathFromGrpcAddress(gAddress).c_str());
    unlink(standalone::DeriveFdSocketPath(gAddress).c_str());
    setenv("UMBP_DRAM_CAPACITY", std::to_string(256 * kMiB).c_str(), 1);
    setenv("UMBP_SSD_ENABLED", "0", 1);
    setenv("UMBP_DRAM_PREFAULT", "0", 1);
    char* argv[] = {const_cast<char*>("umbp_standalone_server"),
                    const_cast<char*>(gAddress.c_str()), nullptr};
    if (posix_spawn(&gServer, bin, nullptr, nullptr, argv, environ) != 0) {
      gServer = -1;
      gServerError = std::string("cannot spawn ") + bin;
      return;
    }
    // Wait for its socket, or for it to die (e.g. a library it cannot load).
    const std::string socket = standalone::UnixPathFromGrpcAddress(gAddress);
    for (int i = 0; i < 600 && access(socket.c_str(), F_OK) != 0; ++i) {
      int status = 0;
      if (waitpid(gServer, &status, WNOHANG) == gServer) {
        gServer = -1;
        gServerError =
            "umbp_standalone_server exited during start-up (status " + std::to_string(status) + ")";
        return;
      }
      usleep(100 * 1000);
    }
  }

  static void TearDownTestSuite() {
    if (gServer > 0) {
      kill(gServer, SIGTERM);
      int status = 0;
      waitpid(gServer, &status, 0);
      gServer = -1;
    }
  }

  void SetUp() override {
    if (!gServerError.empty()) FAIL() << gServerError;
    if (gServer <= 0) GTEST_SKIP() << "set UMBP_STANDALONE_BIN to umbp_standalone_server";
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1) GTEST_SKIP() << "no GPU";
    gpus_ = n;
    void* probe = GemAlloc(2 * kMiB, 0);
    if (!probe) GTEST_SKIP() << "the HIP GEM allocator cannot pin (no dma-buf capable NIC?)";
    GemFree(probe, 2 * kMiB, 0);
  }

  // Put from [src, +n) and Get into [dst, +n) of registered device memory.
  static void RoundTrip(IUMBPClient& client, const std::string& key, void* src, void* dst, size_t n,
                        uint32_t seed) {
    Fill(src, 0, n, seed);
    ASSERT_EQ(hipMemset(dst, 0, n), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(client.Put(key, reinterpret_cast<uintptr_t>(src), n));
    ASSERT_TRUE(client.Get(key, reinterpret_cast<uintptr_t>(dst), n));
    EXPECT_TRUE(Holds(dst, 0, n, seed)) << key;
  }

  int gpus_ = 0;
};

TEST_F(StandaloneGemDmabufTest, GemBufferRoundTripsAndReregisters) {
  constexpr size_t kSize = 64 * kMiB;
  void* buf = GemAlloc(kSize, 0);
  ASSERT_NE(buf, nullptr);
  auto* bytes = static_cast<char*>(buf);
  auto client = Connect();
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "gem-a", bytes + 1 * kMiB, bytes + 32 * kMiB, 4 * kMiB, 11);

  // Deregistering drops the server's mapping; registering again hands the dma-buf over anew.
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "gem-b", bytes + 8 * kMiB, bytes + 48 * kMiB, 4 * kMiB, 12);

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  client->Close();
  GemFree(buf, kSize, 0);
}

TEST_F(StandaloneGemDmabufTest, TwoRegionsOfOneGemBufferShareItsMapping) {
  constexpr size_t kSize = 64 * kMiB;
  void* buf = GemAlloc(kSize, 0);
  ASSERT_NE(buf, nullptr);
  auto* bytes = static_cast<char*>(buf);
  auto client = Connect();
  // Per-layer style views of one allocation: two registrations, one dma-buf mapping.
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(bytes), kSize / 2,
                                     mori::io::MemoryLocationType::GPU, 0));
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(bytes + kSize / 2), kSize / 2,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "gem-regions", bytes + 2 * kMiB, bytes + kSize / 2 + 3 * kMiB, 4 * kMiB, 21);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(bytes));
  client->Close();
  GemFree(buf, kSize, 0);
}

TEST_F(StandaloneGemDmabufTest, GemBufferOnTheSecondGpu) {
  if (gpus_ < 2) GTEST_SKIP() << "needs two GPUs";
  constexpr size_t kSize = 32 * kMiB;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  void* buf = GemAlloc(kSize, 1);
  ASSERT_NE(buf, nullptr);
  auto* bytes = static_cast<char*>(buf);
  auto client = Connect();
  // The caller's device is ignored for GEM buffers in favour of the allocator's: HIP reports
  // imported memory as device 0's.
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "gem-gpu1", bytes, bytes + 16 * kMiB, 4 * kMiB, 31);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  client->Close();
  GemFree(buf, kSize, 1);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

TEST_F(StandaloneGemDmabufTest, HipMallocBufferStillGoesThroughIpc) {
  constexpr size_t kSize = 32 * kMiB;
  void* buf = nullptr;
  ASSERT_EQ(hipMalloc(&buf, kSize), hipSuccess);
  auto* bytes = static_cast<char*>(buf);
  auto client = Connect();
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "hipmalloc", bytes, bytes + 16 * kMiB, 4 * kMiB, 41);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  client->Close();
  ASSERT_EQ(hipFree(buf), hipSuccess);
}

TEST_F(StandaloneGemDmabufTest, DmabufRegistrationWithoutHandoffIsRefused) {
  auto channel = grpc::CreateChannel(gAddress, grpc::InsecureChannelCredentials());
  auto stub = ::umbp::UMBPStandalone::NewStub(channel);
  grpc::ClientContext context;
  ::umbp::RegisterMemoryRequest request;
  request.set_kind(::umbp::MEMORY_KIND_GPU_DMABUF);
  request.set_client_id("no-handoff");
  request.set_worker_base(0x200000);
  request.set_size(4096);
  request.set_device_id(0);
  request.set_alloc_base(0x200000);
  ::umbp::BoolResponse response;
  ASSERT_TRUE(stub->RegisterMemory(&context, request, &response).ok());
  EXPECT_FALSE(response.ok());
  EXPECT_NE(response.error().find("dma-buf"), std::string::npos) << response.error();
}

}  // namespace
}  // namespace mori::umbp
