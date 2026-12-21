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
//
// HBM→DRAM write-path bandwidth benchmark
// =========================================
// Measures HBM→DRAM copy throughput under realistic KV-block sizes, using
// several parallelism strategies to identify the best operating point.
//
// Three modes are benchmarked:
//  (a) baseline_serial    - single thread, blocking hipMemcpy (what the old
//                           production path does with UMBP_L1_DRAM_THREADS=1)
//  (b) baseline_threads   - N threads, each with blocking hipMemcpy on the
//                           null stream (old production path, N threads)
//  (c) async_threads      - N threads, each with hipMemcpyAsync to a
//                           per-thread non-blocking stream, synced after all
//                           plans (the new path: UMBP_HBM_COPY_ASYNC=1)
//
// Environment knobs:
//   BENCH_BLOCK_MB=5         KV block size in MiB (default 5)
//   BENCH_TOTAL_MB=2048      total HBM to write in MiB (default 2048)
//   BENCH_THREADS=4          thread count for multi-thread modes (default 4)
//   BENCH_WARMUP=1           run a warmup pass (default 1)
//
// Usage:
//   ./bench_hbm_dram_bandwidth --gtest_filter='*Bandwidth*'
//
// Skips automatically on hosts without at least one GPU.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define HAVE_HIP 1
#else
#define HAVE_HIP 0
#endif

namespace mori::umbp {
namespace {

// ---------------------------------------------------------------------------
//  Helpers
// ---------------------------------------------------------------------------

static size_t EnvSizeOrDefault(const char* name, size_t def) {
  const char* val = std::getenv(name);
  if (val == nullptr || *val == '\0') return def;
  char* end = nullptr;
  const long v = std::strtol(val, &end, 10);
  return (end != val && v > 0) ? static_cast<size_t>(v) : def;
}

static bool EnvFlagOrDefault(const char* name, bool def) {
  const char* val = std::getenv(name);
  if (val == nullptr || *val == '\0') return def;
  const std::string s(val);
  return s != "0" && s != "off" && s != "false";
}

static bool HaveGpu() {
#if HAVE_HIP
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return count > 0;
#else
  return false;
#endif
}

struct BenchResult {
  size_t threads = 0;
  size_t num_blocks = 0;
  size_t block_bytes = 0;
  double seconds = 0.0;
  double gbps = 0.0;
  std::string label;
};

static void PrintResult(const BenchResult& r) {
  std::cerr << "  [" << r.label << "] threads=" << r.threads << " num_blocks=" << r.num_blocks
            << " block_mb=" << (r.block_bytes >> 20) << " time=" << r.seconds << "s"
            << " throughput=" << r.gbps << " GB/s\n";
  std::cout << "BENCH_RESULT label=" << r.label << " threads=" << r.threads
            << " num_blocks=" << r.num_blocks << " block_mb=" << (r.block_bytes >> 20)
            << " time_s=" << r.seconds << " gbps=" << r.gbps << "\n";
}

// ---------------------------------------------------------------------------
//  BandwidthTest
// ---------------------------------------------------------------------------

class HbmDramBandwidthTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!HaveGpu()) {
      GTEST_SKIP() << "No GPU available; HBM→DRAM bandwidth requires real hardware";
    }
#if !HAVE_HIP
    GTEST_SKIP() << "HIP not compiled in";
#endif
  }

#if HAVE_HIP
  // ---------------------------------------------------------------------------
  //  Mode (a): single thread, serial blocking hipMemcpy
  //            This is the production baseline before the async fix.
  // ---------------------------------------------------------------------------
  static BenchResult RunSerialBlocking(const std::vector<void*>& srcs, void* dst,
                                       size_t block_bytes) {
    const size_t n = srcs.size();
    // Warmup
    for (size_t i = 0; i < n; ++i) {
      (void)hipMemcpy(static_cast<char*>(dst) + i * block_bytes, srcs[i], block_bytes,
                      hipMemcpyDeviceToHost);
    }
    (void)hipDeviceSynchronize();

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n; ++i) {
      (void)hipMemcpy(static_cast<char*>(dst) + i * block_bytes, srcs[i], block_bytes,
                      hipMemcpyDeviceToHost);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = static_cast<double>(n * block_bytes) / secs / 1e9;
    return BenchResult{1, n, block_bytes, secs, gbps, "serial_blocking"};
  }

  // ---------------------------------------------------------------------------
  //  Mode (b): N threads, each calling blocking hipMemcpy (null stream)
  //            Represents UMBP_L1_DRAM_THREADS=N with the OLD code path.
  //            All threads share the null stream → serialized on one SDMA lane.
  // ---------------------------------------------------------------------------
  static BenchResult RunParallelBlocking(const std::vector<void*>& srcs, void* dst,
                                         size_t block_bytes, size_t num_threads) {
    const size_t n = srcs.size();
    // Warmup
    for (size_t i = 0; i < n; ++i) {
      (void)hipMemcpy(static_cast<char*>(dst) + i * block_bytes, srcs[i], block_bytes,
                      hipMemcpyDeviceToHost);
    }
    (void)hipDeviceSynchronize();

    std::atomic<size_t> next_block{0};
    const auto worker = [&](size_t /*thread_id*/) {
      for (size_t idx = next_block.fetch_add(1); idx < n; idx = next_block.fetch_add(1)) {
        (void)hipMemcpy(static_cast<char*>(dst) + idx * block_bytes, srcs[idx], block_bytes,
                        hipMemcpyDeviceToHost);
      }
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    for (size_t t = 1; t < num_threads; ++t) workers.emplace_back(worker, t);
    worker(0);
    for (auto& th : workers) th.join();
    (void)hipDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = static_cast<double>(n * block_bytes) / secs / 1e9;
    return BenchResult{num_threads, n, block_bytes, secs, gbps, "parallel_blocking"};
  }

  // ---------------------------------------------------------------------------
  //  Mode (c): N threads, each with a per-thread non-blocking stream, all copies
  //            async, one sync at the end of each thread's batch.
  //            This is what UMBP_HBM_COPY_ASYNC=1 enables via HbmCopyEngine.
  //            Independent streams → different SDMA channels run in parallel.
  // ---------------------------------------------------------------------------
  static BenchResult RunParallelAsync(const std::vector<void*>& srcs, void* dst, size_t block_bytes,
                                      size_t num_threads) {
    const size_t n = srcs.size();
    // Pre-create streams (one per thread).
    std::vector<hipStream_t> streams(num_threads, nullptr);
    for (size_t t = 0; t < num_threads; ++t) {
      (void)hipStreamCreateWithFlags(&streams[t], hipStreamNonBlocking);
    }

    // Warmup: each thread issues its share on its stream.
    std::atomic<size_t> wup_next{0};
    {
      std::vector<std::thread> ws;
      for (size_t t = 0; t < num_threads; ++t) {
        ws.emplace_back([&, t] {
          for (size_t idx = wup_next.fetch_add(1); idx < n; idx = wup_next.fetch_add(1)) {
            (void)hipMemcpyAsync(static_cast<char*>(dst) + idx * block_bytes, srcs[idx],
                                 block_bytes, hipMemcpyDeviceToHost, streams[t]);
          }
          (void)hipStreamSynchronize(streams[t]);
        });
      }
      for (auto& w : ws) w.join();
    }

    // Measurement pass.
    std::atomic<size_t> next_block{0};
    const auto worker = [&](size_t thread_id) {
      hipStream_t stream = streams[thread_id];
      for (size_t idx = next_block.fetch_add(1); idx < n; idx = next_block.fetch_add(1)) {
        (void)hipMemcpyAsync(static_cast<char*>(dst) + idx * block_bytes, srcs[idx], block_bytes,
                             hipMemcpyDeviceToHost, stream);
      }
      (void)hipStreamSynchronize(stream);
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    for (size_t t = 1; t < num_threads; ++t) workers.emplace_back(worker, t);
    worker(0);
    for (auto& th : workers) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    for (auto& s : streams) (void)hipStreamDestroy(s);

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = static_cast<double>(n * block_bytes) / secs / 1e9;
    return BenchResult{num_threads, n, block_bytes, secs, gbps, "parallel_async"};
  }
#endif  // HAVE_HIP
};

// ---------------------------------------------------------------------------
//  Test: StoreWriteBandwidth
// ---------------------------------------------------------------------------

TEST_F(HbmDramBandwidthTest, StoreWriteBandwidth) {
#if !HAVE_HIP
  GTEST_SKIP() << "HIP not compiled in";
#else
  const size_t block_bytes = EnvSizeOrDefault("BENCH_BLOCK_MB", 5) << 20;
  const size_t total_mb = EnvSizeOrDefault("BENCH_TOTAL_MB", 2048);
  const size_t total_bytes = total_mb << 20;
  const size_t num_blocks = std::max<size_t>(1, total_bytes / block_bytes);
  const size_t num_threads = EnvSizeOrDefault("BENCH_THREADS", 4);

  std::cerr << "\n[StoreWriteBandwidth] block_mb=" << (block_bytes >> 20)
            << " total_mb=" << total_mb << " num_blocks=" << num_blocks
            << " threads=" << num_threads << "\n";

  // Allocate source blocks in HBM (device memory).
  std::vector<void*> srcs(num_blocks, nullptr);
  for (size_t i = 0; i < num_blocks; ++i) {
    const hipError_t err = hipMalloc(&srcs[i], block_bytes);
    if (err != hipSuccess) {
      FAIL() << "hipMalloc block " << i << " failed: " << hipGetErrorString(err);
    }
    (void)hipMemset(srcs[i], 0xAB, block_bytes);
  }
  (void)hipDeviceSynchronize();

  // Allocate destination buffer in host-pinned DRAM.
  void* dst = nullptr;
  ASSERT_EQ(hipHostMalloc(&dst, num_blocks * block_bytes, hipHostMallocDefault), hipSuccess)
      << "hipHostMalloc " << (num_blocks * block_bytes >> 20) << " MiB failed";

  // Run all three modes.
  const auto ra = RunSerialBlocking(srcs, dst, block_bytes);
  const auto rb = RunParallelBlocking(srcs, dst, block_bytes, num_threads);
  const auto rc = RunParallelAsync(srcs, dst, block_bytes, num_threads);

  std::cerr << "\n--- Results (measured on local GPU) ---\n";
  PrintResult(ra);
  PrintResult(rb);
  PrintResult(rc);
  std::cerr << "  Speedup blocking→async: " << (rc.gbps / ra.gbps) << "x\n";

  // Cleanup.
  for (void* p : srcs) (void)hipFree(p);
  (void)hipHostFree(dst);

  // The parallel async path must be at least as fast as serial blocking.
  EXPECT_GE(rc.gbps, ra.gbps * 0.9)
      << "Async path slower than serial baseline (unexpected regression)";

  // We expect at least 2 GB/s from hardware-pinned DtoH copies.
  EXPECT_GT(ra.gbps, 2.0) << "Serial baseline " << ra.gbps << " GB/s below 2 GB/s floor";
#endif  // HAVE_HIP
}

}  // namespace
}  // namespace mori::umbp
