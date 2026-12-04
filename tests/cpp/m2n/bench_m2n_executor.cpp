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

// M2N executor benchmark, one process per GPU (the CCO test harness). With 8 ranks (one
// node): sources on ranks [0, 4), destinations on [4, 8). With 16 (two nodes of 8): the
// cases cross the nodes, sources on [0, 8) and destinations on [8, 16), and one case moves
// both ways at once. For every staging configuration and case: warm up, align the ranks
// with a barrier, then time `iters` calls: the host time to submit them, and the GPU time
// on the stream (hipEvents), from which the rate into or out of this rank's own tiles
// follows. A case named *_prepared prepares and binds its set once and times Execute.
//   bench_m2n_executor [nranks]
// One line per rank and case:
//   BENCH cfg=<chunk>/<slots>/<channels> case=<name> rank=<r> role=<src|dst|idle>
//         host_us=<submit per call> gpu_ms=<per call> gbps=<own tile bytes / gpu time>

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cco_test_harness.hpp"
#include "src/m2n/executor/executor.hpp"
#include "tests/cpp/m2n/m2n_test_util.hpp"

using namespace mori::cco;
using namespace mori::m2n;
using namespace m2n_test;

namespace {

struct Case {
  std::string name;
  std::vector<planner::ReshardEntry> set;
  bool grouped;
  int iters;
  bool prepared = false;  // Prepare and Bind once, then Execute
};

// The same set through Prepare, Bind and Execute.
Case Prepared(Case c) {
  c.name += "_prepared";
  c.prepared = true;
  return c;
}

std::vector<Case> Cases() {
  std::vector<Case> c;
  c.push_back({"strided_S0toS1_8192x8192_bf16",
               {{Layout({2048, 8192}, 2, {4}, 0, {0}), Layout({8192, 2048}, 2, {4}, 4, {1})}},
               false,
               20});
  c.push_back({"contig_S0toS0_16384x4096_bf16",
               {{Layout({4096, 4096}, 2, {4}, 0, {0}), Layout({4096, 4096}, 2, {4}, 4, {0})}},
               false,
               20});
  Case g{"group256_512x128_bf16", {}, true, 20};  // 256 tensors of 128 KiB, one launch
  for (int i = 0; i < 256; ++i) {
    g.set.push_back({Layout({128, 128}, 2, {4}, 0, {0}), Layout({512, 32}, 2, {4}, 4, {1})});
  }
  c.push_back(g);
  c.push_back(Prepared(g));
  c.push_back(Prepared(c[0]));
  Case u{"ungrouped64_1024x512_bf16", {}, false, 5};  // 64 calls of 1 MiB tensors
  for (int i = 0; i < 64; ++i) {
    u.set.push_back({Layout({256, 512}, 2, {4}, 0, {0}), Layout({1024, 128}, 2, {4}, 4, {1})});
  }
  c.push_back(u);
  return c;
}

// Two nodes of 8 ranks. Pairs across the nodes go through the NIC (GDA).
std::vector<Case> Cases16() {
  std::vector<Case> c;
  // Every source to every destination on the other node: 2 MiB per pair, 2 KiB runs.
  c.push_back({"x_strided_S0toS1_8192x8192_bf16",
               {{Layout({1024, 8192}, 2, {8}, 0, {0}), Layout({8192, 1024}, 2, {8}, 8, {1})}},
               false,
               20});
  // The same with 8 MiB per pair.
  c.push_back({"x_strided_S0toS1_16384x16384_bf16",
               {{Layout({2048, 16384}, 2, {8}, 0, {0}), Layout({16384, 2048}, 2, {8}, 8, {1})}},
               false,
               10});
  // Rank r to rank r + 8 only: one 16 MiB run per pair.
  c.push_back({"x_contig_S0toS0_16384x4096_bf16",
               {{Layout({2048, 4096}, 2, {8}, 0, {0}), Layout({2048, 4096}, 2, {8}, 8, {0})}},
               false,
               20});
  // Both directions at once, one group: each NIC sends and receives 16 MiB per call.
  Case b{"x_bidir_group_8192x8192_bf16", {}, true, 20};
  b.set.push_back({Layout({1024, 8192}, 2, {8}, 0, {0}), Layout({8192, 1024}, 2, {8}, 8, {1})});
  b.set.push_back({Layout({1024, 8192}, 2, {8}, 8, {0}), Layout({8192, 1024}, 2, {8}, 0, {1})});
  c.push_back(b);
  c.push_back(Prepared(b));
  return c;
}

void Run(Communicator& m, ccoComm* comm, const Case& c, const std::string& cfg, int rank,
         hipStream_t stream) {
  std::vector<void*> srcs(c.set.size(), nullptr), dsts(c.set.size(), nullptr);
  uint64_t own = 0;
  for (size_t ent = 0; ent < c.set.size(); ++ent) {
    if (InMesh(c.set[ent].src, rank)) {
      HIP_CHECK(hipMalloc(&srcs[ent], TileBytes(c.set[ent].src)));
      HIP_CHECK(hipMemset(srcs[ent], 0x5A, TileBytes(c.set[ent].src)));
      own += TileBytes(c.set[ent].src);
    }
    if (InMesh(c.set[ent].dst, rank)) {
      HIP_CHECK(hipMalloc(&dsts[ent], TileBytes(c.set[ent].dst)));
      own += TileBytes(c.set[ent].dst);
    }
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::shared_ptr<const Plan> plan;
  Binding* bound = nullptr;
  if (c.prepared) {
    const std::vector<const void*> csrcs(srcs.begin(), srcs.end());
    if (m.Prepare(c.set, &plan) != Result::kSuccess ||
        m.Bind(plan, csrcs, dsts, &bound) != Result::kSuccess) {
      fprintf(stderr, "[rank %d] %s: %s\n", rank, c.name.c_str(), LastError());
      fflush(stderr);
      _exit(1);
    }
  }
  auto once = [&] {
    if (c.prepared) {
      if (m.Execute(bound, stream) != Result::kSuccess) {
        fprintf(stderr, "[rank %d] %s: %s\n", rank, c.name.c_str(), LastError());
        fflush(stderr);
        _exit(1);
      }
      return;
    }
    if (c.grouped) GroupStart();
    for (size_t ent = 0; ent < c.set.size(); ++ent) {
      if (m.Reshard({c.set[ent].src, srcs[ent]}, {c.set[ent].dst, dsts[ent]}, stream) !=
          Result::kSuccess) {
        fprintf(stderr, "[rank %d] %s: %s\n", rank, c.name.c_str(), LastError());
        fflush(stderr);
        _exit(1);
      }
    }
    if (c.grouped && GroupEnd() != Result::kSuccess) {
      fprintf(stderr, "[rank %d] %s: %s\n", rank, c.name.c_str(), LastError());
      fflush(stderr);
      _exit(1);
    }
  };
  for (int i = 0; i < 3; ++i) once();  // warm-up: plan caches, tables, kernels
  HIP_CHECK(hipStreamSynchronize(stream));
  hipEvent_t t0, t1;
  HIP_CHECK(hipEventCreate(&t0));
  HIP_CHECK(hipEventCreate(&t1));
  ccoBarrierAll(comm);
  const auto h0 = std::chrono::steady_clock::now();
  HIP_CHECK(hipEventRecord(t0, stream));
  for (int i = 0; i < c.iters; ++i) once();
  HIP_CHECK(hipEventRecord(t1, stream));
  const auto h1 = std::chrono::steady_clock::now();
  HIP_CHECK(hipStreamSynchronize(stream));
  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
  if (m.Check() != Result::kSuccess) {
    fprintf(stderr, "[rank %d] %s: %s\n", rank, c.name.c_str(), LastError());
    fflush(stderr);
    _exit(1);
  }
  const double hostUs = std::chrono::duration<double, std::micro>(h1 - h0).count() / c.iters;
  const double gpuMs = ms / c.iters;
  const char* role = srcs[0] ? "src" : (dsts[0] ? "dst" : "idle");
  printf("BENCH cfg=%s case=%s rank=%d role=%s host_us=%.1f gpu_ms=%.3f gbps=%.1f\n", cfg.c_str(),
         c.name.c_str(), rank, role, hostUs, gpuMs, own ? own / (gpuMs * 1e6) : 0.0);
  fflush(stdout);
  HIP_CHECK(hipEventDestroy(t0));
  HIP_CHECK(hipEventDestroy(t1));
  if (bound && m.Unbind(bound) != Result::kSuccess) {
    fprintf(stderr, "[rank %d] %s: unbind: %s\n", rank, c.name.c_str(), LastError());
    fflush(stderr);
    _exit(1);
  }
  for (void* p : srcs) {
    if (p) HIP_CHECK(hipFree(p));
  }
  for (void* p : dsts) {
    if (p) HIP_CHECK(hipFree(p));
  }
  ccoBarrierAll(comm);
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));
  if (nranks != 8 && nranks != 16) {
    printf("[rank %d] written for 8 ranks (one node) or 16 (two): SKIP\n", rank);
    return 0;
  }
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, 0, &comm) != 0) {
    fprintf(stderr, "[rank %d] ccoCommCreate failed\n", rank);
    fflush(stderr);
    _exit(1);
  }
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  // (chunk bytes, slots, channels[, transport]); M2N_BENCH_CONFIGS="1M/4/4,256K/4/8/sdma"
  // overrides (K and M suffixes, or plain bytes; lsa unless /sdma or /gda). A malformed
  // entry stops the bench.
  std::vector<Config> configs;
  using mori::m2n::executor::Transport;
  auto add = [&](uint64_t chunk, int slots, int ch,
                 Transport transport = mori::m2n::executor::kTransportLsa) {
    Config c;
    c.chunkBytes = chunk;
    c.slots = slots;
    c.channels = ch;
    c.transport = transport;
    configs.push_back(c);
  };
  if (const char* env = getenv("M2N_BENCH_CONFIGS")) {
    std::string s = env;
    size_t pos = 0;
    while (pos < s.size()) {
      size_t end = s.find(',', pos);
      if (end == std::string::npos) end = s.size();
      std::string item = s.substr(pos, end - pos);
      Transport transport = mori::m2n::executor::kTransportLsa;
      for (const char* t : {"/sdma", "/gda", "/lsa"}) {
        const size_t n = strlen(t);
        if (item.size() > n && item.compare(item.size() - n, n, t) == 0) {
          transport = t[1] == 's'   ? mori::m2n::executor::kTransportSdma
                      : t[1] == 'g' ? mori::m2n::executor::kTransportGda
                                    : mori::m2n::executor::kTransportLsa;
          item.resize(item.size() - n);
        }
      }
      unsigned long long chunk = 0;
      char unit[2] = {0, 0};
      int slots = 0, ch = 0, used = 0;
      if (sscanf(item.c_str(), "%llu%1[KkMm]/%d/%d%n", &chunk, unit, &slots, &ch, &used) == 4 &&
          used == static_cast<int>(item.size())) {
        chunk <<= (unit[0] == 'K' || unit[0] == 'k') ? 10 : 20;
      } else if (sscanf(item.c_str(), "%llu/%d/%d%n", &chunk, &slots, &ch, &used) != 3 ||
                 used != static_cast<int>(item.size())) {
        fprintf(stderr, "M2N_BENCH_CONFIGS: cannot parse '%s' (want chunk/slots/channels)\n",
                item.c_str());
        fflush(stderr);
        _exit(1);
      }
      add(chunk, slots, ch, transport);
      pos = end + 1;
    }
  } else {
    add(1 << 20, 2, 8);  // the defaults
    add(1 << 20, 2, 1);
    add(1 << 20, 2, 2);
    add(1 << 20, 2, 4);
    add(1 << 20, 4, 8);
    add(4 << 20, 2, 8);
    // SDMA: few channels, large chunks. The first SDMA attach fixes the communicator's
    // queues per peer, so the config with the most channels goes first.
    add(2 << 20, 2, 4, mori::m2n::executor::kTransportSdma);
    add(2 << 20, 2, 2, mori::m2n::executor::kTransportSdma);
    add(4 << 20, 2, 2, mori::m2n::executor::kTransportSdma);
    add(2 << 20, 4, 1, mori::m2n::executor::kTransportSdma);
    add(4 << 20, 4, 1, mori::m2n::executor::kTransportSdma);
    add(1 << 20, 4, 2, mori::m2n::executor::kTransportSdma);
  }
  for (const Config& config : configs) {
    std::unique_ptr<Communicator> m;
    if (Communicator::Attach(comm, rank, nranks, config, &m) != Result::kSuccess) {
      fprintf(stderr, "[rank %d] attach: %s\n", rank, LastError());
      fflush(stderr);
      _exit(1);
    }
    const std::string cfg = std::to_string(config.chunkBytes >> 10) + "K/" +
                            std::to_string(config.slots) + "/" + std::to_string(config.channels) +
                            (config.transport == mori::m2n::executor::kTransportSdma  ? "/sdma"
                             : config.transport == mori::m2n::executor::kTransportGda ? "/gda"
                                                                                      : "");
    for (const Case& c : nranks == 16 ? Cases16() : Cases()) Run(*m, comm, c, cfg, rank, stream);
    if (m->Detach() != Result::kSuccess) {
      fprintf(stderr, "[rank %d] detach: %s\n", rank, LastError());
      fflush(stderr);
      _exit(1);
    }
  }
  HIP_CHECK(hipStreamDestroy(stream));
  ccoCommDestroy(comm);
  // A normal exit, not the driver's _exit: profilers (rocprofv3) write their traces from
  // exit handlers.
  fflush(nullptr);
  exit(0);
}

int main(int argc, char** argv) {
  setenv("MORI_ENABLE_SDMA", "1", /*overwrite=*/0);  // for the SDMA configurations
  return ccoTestMain(argc, argv, "M2N executor bench", "/tmp/m2n_bench_uid", 0);
}
