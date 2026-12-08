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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

  // The direct linker's layout: a page's object holds every layer, and layer l of page p
  // sits at l * layer_stride + p * page_bytes of the pool. Puts kPages objects from the
  // pool at src, reads them back into the pool at dst with ranged I/O, and checks every
  // byte. Each range is one small layer fragment, as in a layer-wise load.
  static void RangedRoundTrip(IUMBPClient& client, const std::string& tag, char* src, char* dst,
                              uint32_t seed) {
    constexpr size_t kLayers = 8, kPages = 64, kPageBytes = 16 * 1024;
    constexpr size_t kLayerStride = kPages * kPageBytes;
    constexpr size_t kPool = kLayers * kLayerStride;
    Fill(src, 0, kPool, seed);
    ASSERT_EQ(hipMemset(dst, 0, kPool), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    std::vector<std::string> keys;
    std::vector<size_t> object_sizes;
    std::vector<std::vector<uintptr_t>> srcs, dsts;
    std::vector<std::vector<size_t>> sizes, offsets;
    for (size_t p = 0; p < kPages; ++p) {
      keys.push_back(tag + "-page-" + std::to_string(p));
      object_sizes.push_back(kLayers * kPageBytes);
      srcs.emplace_back();
      dsts.emplace_back();
      sizes.emplace_back();
      offsets.emplace_back();
      for (size_t l = 0; l < kLayers; ++l) {
        srcs.back().push_back(reinterpret_cast<uintptr_t>(src + l * kLayerStride + p * kPageBytes));
        dsts.back().push_back(reinterpret_cast<uintptr_t>(dst + l * kLayerStride + p * kPageBytes));
        sizes.back().push_back(kPageBytes);
        offsets.back().push_back(l * kPageBytes);
      }
    }
    for (bool ok : client.BatchPutRanges(keys, object_sizes, srcs, sizes, offsets))
      ASSERT_TRUE(ok) << tag << " put";
    for (bool ok : client.BatchGetRanges(keys, dsts, sizes, offsets))
      ASSERT_TRUE(ok) << tag << " get";
    EXPECT_TRUE(Holds(dst, 0, kPool, seed)) << tag;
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
  // The caller's device is ignored for GEM buffers in favour of the allocator's.
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 0));
  RoundTrip(*client, "gem-gpu1", bytes, bytes + 16 * kMiB, 4 * kMiB, 31);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  client->Close();
  GemFree(buf, kSize, 1);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

// The I/O the SGLang direct linker does: page objects assembled from, and read back into,
// per-layer fragments of a GEM pool, on every GPU.
TEST_F(StandaloneGemDmabufTest, RangedIoOfTheDirectLinkerOnEveryGpu) {
  constexpr size_t kSize = 32 * kMiB;
  for (int device = 0; device < std::min(gpus_, 2); ++device) {
    ASSERT_EQ(hipSetDevice(device), hipSuccess);
    void* buf = GemAlloc(kSize, device);
    ASSERT_NE(buf, nullptr);
    auto* bytes = static_cast<char*>(buf);
    auto client = Connect();
    // As the linker registers: two arguments, so the client classifies the pointer.
    ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize));
    RangedRoundTrip(*client, "ranged-gpu" + std::to_string(device), bytes, bytes + kSize / 2,
                    51 + device);
    client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
    client->Close();
    GemFree(buf, kSize, device);
  }
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

// Whole-object batch I/O on a second GPU's GEM buffer: many small objects, which the
// server's copy engine batches into one kernel on the device HIP reports for its mapping.
// A mapping reported as another GPU's (as hipImportExternalMemory ones were) faults here.
TEST_F(StandaloneGemDmabufTest, ManySmallObjectsOnTheSecondGpu) {
  if (gpus_ < 2) GTEST_SKIP() << "needs two GPUs";
  constexpr size_t kSize = 32 * kMiB, kObjects = 256, kObjectBytes = 16 * 1024;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  void* buf = GemAlloc(kSize, 1);
  ASSERT_NE(buf, nullptr);
  auto* bytes = static_cast<char*>(buf);
  auto client = Connect();
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                     mori::io::MemoryLocationType::GPU, 1));
  Fill(bytes, 0, kObjects * kObjectBytes, 61);
  ASSERT_EQ(hipMemset(bytes + kSize / 2, 0, kObjects * kObjectBytes), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  std::vector<std::string> keys;
  std::vector<uintptr_t> srcs, dsts;
  std::vector<size_t> sizes(kObjects, kObjectBytes);
  for (size_t i = 0; i < kObjects; ++i) {
    keys.push_back("small-" + std::to_string(i));
    srcs.push_back(reinterpret_cast<uintptr_t>(bytes + i * kObjectBytes));
    dsts.push_back(reinterpret_cast<uintptr_t>(bytes + kSize / 2 + i * kObjectBytes));
  }
  for (bool ok : client->BatchPut(keys, srcs, sizes)) ASSERT_TRUE(ok);
  for (bool ok : client->BatchGet(keys, dsts, sizes)) ASSERT_TRUE(ok);
  EXPECT_TRUE(Holds(bytes + kSize / 2, 0, kObjects * kObjectBytes, 61));
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
  client->Close();
  GemFree(buf, kSize, 1);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

// One worker with GEM pools on two GPUs, as a rank with a draft model's pool may hold:
// each is mapped on its own device and data written through one is read through the other.
TEST_F(StandaloneGemDmabufTest, OneClientWithGemBuffersOnTwoGpus) {
  if (gpus_ < 2) GTEST_SKIP() << "needs two GPUs";
  constexpr size_t kSize = 32 * kMiB;
  void* buf0 = GemAlloc(kSize, 0);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  void* buf1 = GemAlloc(kSize, 1);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_NE(buf0, nullptr);
  ASSERT_NE(buf1, nullptr);
  auto client = Connect();
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf0), kSize));
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf1), kSize));
  RangedRoundTrip(*client, "two-gpus", static_cast<char*>(buf0), static_cast<char*>(buf1), 71);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf0));
  client->Close();
  GemFree(buf0, kSize, 0);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  GemFree(buf1, kSize, 1);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

// Diagnostic, run with UMBP_GEM_STRESS_ITERS=N: the client and the server write one buffer
// in turn, the client with kernels or copies and the server with copies, and every
// iteration checks what the other side sees. GEM and hipMalloc buffers take the same steps:
//   A: src filled by a copy, dst cleared by a kernel (hipMemset), Put, Get
//   B: as A, but dst cleared by a copy
//   C: src filled by a kernel (hipMemsetD32), dst cleared by a copy, Put, Get
// A mismatch is re-read after a second: "late" if it then matches, "lost" if not.
TEST_F(StandaloneGemDmabufTest, CrossProcessCoherenceStress) {
  const char* env = std::getenv("UMBP_GEM_STRESS_ITERS");
  if (!env || !env[0]) GTEST_SKIP() << "set UMBP_GEM_STRESS_ITERS";
  const int iters = std::atoi(env);
  constexpr size_t kSize = 64 * kMiB, kN = 4 * kMiB;
  struct Counts {
    int late = 0, lost = 0, zero_bytes_lost = 0;
  };
  bool clean = true;
  for (const bool gem : {true, false}) {
    void* buf = nullptr;
    if (gem) {
      buf = GemAlloc(kSize, 0);
    } else {
      ASSERT_EQ(hipMalloc(&buf, kSize), hipSuccess);
    }
    ASSERT_NE(buf, nullptr);
    auto* bytes = static_cast<char*>(buf);
    auto client = Connect();
    ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(buf), kSize,
                                       mori::io::MemoryLocationType::GPU, 0));
    char* src = bytes + 1 * kMiB;
    char* dst = bytes + 32 * kMiB;
    for (const char variant : {'A', 'B', 'C'}) {
      Counts counts;
      std::vector<uint8_t> zeros(kN, 0), got(kN);
      for (int i = 0; i < iters; ++i) {
        const uint32_t seed = 1000 + i;
        std::vector<uint8_t> want;
        if (variant == 'C') {
          ASSERT_EQ(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(src), seed, kN / 4), hipSuccess);
          want.resize(kN);
          for (size_t b = 0; b < kN; b += 4) std::memcpy(&want[b], &seed, 4);
        } else {
          want = Pattern(kN, seed);
          ASSERT_EQ(hipMemcpy(src, want.data(), kN, hipMemcpyHostToDevice), hipSuccess);
        }
        if (variant == 'A') {
          ASSERT_EQ(hipMemset(dst, 0, kN), hipSuccess);
        } else {
          ASSERT_EQ(hipMemcpy(dst, zeros.data(), kN, hipMemcpyHostToDevice), hipSuccess);
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        const std::string key = std::string(gem ? "gem-" : "ipc-") + variant + std::to_string(i);
        ASSERT_TRUE(client->Put(key, reinterpret_cast<uintptr_t>(src), kN));
        ASSERT_TRUE(client->Get(key, reinterpret_cast<uintptr_t>(dst), kN));
        ASSERT_EQ(hipMemcpy(got.data(), dst, kN, hipMemcpyDeviceToHost), hipSuccess);
        if (got == want) continue;
        usleep(1000 * 1000);
        ASSERT_EQ(hipMemcpy(got.data(), dst, kN, hipMemcpyDeviceToHost), hipSuccess);
        if (got == want) {
          ++counts.late;
          continue;
        }
        ++counts.lost;
        size_t wrong = 0, zero = 0, first = kN;
        for (size_t b = 0; b < kN; ++b) {
          if (got[b] == want[b]) continue;
          ++wrong;
          zero += got[b] == 0;
          first = std::min(first, b);
        }
        counts.zero_bytes_lost += zero == wrong;
        std::printf("[stress] %s %c iter %d: %zu bytes wrong from offset %zu, %zu of them 0\n",
                    gem ? "gem" : "hipMalloc", variant, i, wrong, first, zero);
      }
      std::printf("[stress] %-9s %c: %d iterations, %d late, %d lost (%d all-zero)\n",
                  gem ? "gem" : "hipMalloc", variant, iters, counts.late, counts.lost,
                  counts.zero_bytes_lost);
      clean = clean && counts.late == 0 && counts.lost == 0;
    }
    client->DeregisterMemory(reinterpret_cast<uintptr_t>(buf));
    client->Close();
    if (gem) {
      GemFree(buf, kSize, 0);
    } else {
      ASSERT_EQ(hipFree(buf), hipSuccess);
    }
  }
  EXPECT_TRUE(clean);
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
