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

// LSA (the CUs' loads and stores into same-node peers' windows over xGMI) when each
// process sees only its own GPUs, as under Ray or a per-GPU container: every process's
// HIP ordinals start at 0, so a peer can't be told apart by ordinal. Each rank stores its
// chunk into every peer's gather window through ccoGetLsaPeerPtr and checks what it
// gathered, then times a large store into the next peer.
//
// CLI usage:
//   test_lsa_hip_dev_assign [N | --n_processes N] [--n_local_devices N] [--torch_style]
//                           [--bw_mib M]
// Default (jax-style): one process per detected GPU, each with HIP_VISIBLE_DEVICES
// set to its own GPU. --n_local_devices gives each process that many GPUs, one thread
// per GPU. --torch_style leaves every GPU visible to every process, and rank i binds
// ordinal i, for comparison. --bw_mib sizes the timed store (default 256).
//
// Run in fork mode (the default), so no HIP call happens before the slice is applied.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "cco_test_harness.hpp"

namespace {

constexpr size_t kGatherWords = 1 << 16;  // uint32 words per rank in the gather check
constexpr size_t kVmmBytes = 0;           // the default: the GPU's memory, as M2N uses

__global__ void LsaGatherKernel(mori::cco::ccoWindow_t gather, const uint32_t* input, size_t words,
                                int myLsa, int lsaSize) {
  for (int p = 0; p < lsaSize; ++p) {
    uint32_t* dst = static_cast<uint32_t*>(mori::cco::ccoGetLsaPeerPtr(gather, p, 0)) +
                    static_cast<size_t>(myLsa) * words;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
      dst[i] = input[i];
    }
  }
}

__global__ void LsaPutKernel(mori::cco::ccoWindow_t win, size_t offset, const uint4* src, size_t n,
                             int peer) {
  uint4* dst = static_cast<uint4*>(mori::cco::ccoGetLsaPeerPtr(win, peer, offset));
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    dst[i] = src[i];
  }
}

uint32_t Word(int rank, size_t i) {
  return static_cast<uint32_t>(rank) * 0x9E3779B1u ^ static_cast<uint32_t>(i);
}

int g_devicesPerProcess = 1;
bool g_torchStyle = false;
size_t g_bwBytes = size_t{256} << 20;

struct RankResult {
  bool passed = false;
  double gbps = 0;
};

void RunRank(int localDevice, int rank, int nranks, const mori::cco::ccoUniqueId& uid,
             RankResult* result) {
  using namespace mori::cco;
  HIP_CHECK(hipSetDevice(localDevice));
  int visible = 0;
  HIP_CHECK(hipGetDeviceCount(&visible));
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, kVmmBytes, &comm) != 0) {
    fprintf(stderr, "[rank %d] ccoCommCreate failed\n", rank);
    std::exit(1);
  }
  ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  reqs.gdaContextCount = 0;
  reqs.gdaSignalCount = 0;
  reqs.gdaCounterCount = 0;
  reqs.sdmaQueueCount = 0;

  // One window, as M2N's executor registers: the gather area, then the timed store's
  // destination, each on whole 2 MiB pages. The sources are plain device memory.
  const size_t chunk = kGatherWords * sizeof(uint32_t);
  const size_t page = size_t{2} << 20;
  const size_t bwOffset = (chunk * nranks + page - 1) / page * page;
  const size_t winBytes = bwOffset + (g_bwBytes + page - 1) / page * page;
  void *input = nullptr, *bwSrc = nullptr, *local = nullptr;
  ccoWindow_t win = nullptr;
  if (ccoWindowRegister(comm, winBytes, &win, &local) != 0) {
    fprintf(stderr, "[rank %d] ccoWindowRegister of %zu bytes failed\n", rank, winBytes);
    std::exit(1);
  }
  HIP_CHECK(hipMalloc(&input, chunk));
  HIP_CHECK(hipMalloc(&bwSrc, g_bwBytes));
  char* gather = static_cast<char*>(local);
  char* bwDst = gather + bwOffset;
  std::vector<uint32_t> host(kGatherWords);
  for (size_t i = 0; i < kGatherWords; ++i) host[i] = Word(rank, i);
  HIP_CHECK(hipMemcpy(input, host.data(), chunk, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(gather, 0xFF, chunk * nranks));
  HIP_CHECK(hipMemset(bwSrc, 0x5A, g_bwBytes));
  HIP_CHECK(hipDeviceSynchronize());
  ccoDevComm dc{};
  if (ccoDevCommCreate(comm, &reqs, &dc) != 0) {
    fprintf(stderr, "[rank %d] ccoDevCommCreate failed\n", rank);
    std::exit(1);
  }
  printf("[rank %d/%d] pid=%d device=%d visible=%d lsa %d of %d\n", rank, nranks, getpid(),
         localDevice, visible, dc.lsaRank, dc.lsaSize);
  fflush(stdout);

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  ccoBarrierAll(comm);
  LsaGatherKernel<<<64, 256, 0, stream>>>(win, static_cast<const uint32_t*>(input), kGatherWords,
                                          dc.lsaRank, dc.lsaSize);
  HIP_CHECK(hipStreamSynchronize(stream));
  ccoBarrierAll(comm);

  bool ok = true;
  std::vector<uint32_t> got(kGatherWords * dc.lsaSize);
  HIP_CHECK(hipMemcpy(got.data(), gather, chunk * dc.lsaSize, hipMemcpyDeviceToHost));
  for (int p = 0; p < dc.lsaSize && ok; ++p) {
    const int peerRank = rank - dc.lsaRank + p;
    for (size_t i = 0; i < kGatherWords; ++i) {
      if (got[p * kGatherWords + i] != Word(peerRank, i)) {
        fprintf(stderr, "[rank %d] gather from lsa %d word %zu: got 0x%08x, want 0x%08x\n", rank, p,
                i, got[p * kGatherWords + i], Word(peerRank, i));
        ok = false;
        break;
      }
    }
  }

  // The timed store: each rank into the next LSA peer's window, every rank at once.
  double gbps = 0;
  if (ok && dc.lsaSize > 1) {
    const int peer = (dc.lsaRank + 1) % dc.lsaSize;
    const size_t n = g_bwBytes / sizeof(uint4);
    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    LsaPutKernel<<<304, 512, 0, stream>>>(win, bwOffset, static_cast<const uint4*>(bwSrc), n, peer);
    HIP_CHECK(hipStreamSynchronize(stream));
    ccoBarrierAll(comm);
    constexpr int kIters = 5;
    HIP_CHECK(hipEventRecord(t0, stream));
    for (int k = 0; k < kIters; ++k) {
      LsaPutKernel<<<304, 512, 0, stream>>>(win, bwOffset, static_cast<const uint4*>(bwSrc), n,
                                            peer);
    }
    HIP_CHECK(hipEventRecord(t1, stream));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    gbps = static_cast<double>(g_bwBytes) * kIters / (ms * 1e-3) / 1e9;
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    ccoBarrierAll(comm);
    // What landed here came from the previous peer's bwSrc.
    std::vector<uint8_t> landed(4096);
    HIP_CHECK(hipMemcpy(landed.data(), bwDst, landed.size(), hipMemcpyDeviceToHost));
    for (uint8_t b : landed) ok = ok && b == 0x5A;
    if (!ok) fprintf(stderr, "[rank %d] the timed store did not land\n", rank);
  }
  printf("[rank %d] lsa gather %s, store into the next peer %.1f GB/s\n", rank,
         ok ? "PASSED" : "FAILED", gbps);
  fflush(stdout);

  HIP_CHECK(hipStreamDestroy(stream));
  ccoDevCommDestroy(comm, &dc);
  ccoWindowDeregister(comm, win);
  ccoMemFree(comm, local);
  HIP_CHECK(hipFree(input));
  HIP_CHECK(hipFree(bwSrc));
  ccoCommDestroy(comm);
  result->passed = ok;
  result->gbps = gbps;
}

int DetectTotalGpuCount() {
  int count = 0;
  for (int i = 0; i < 64; i++) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", i);
    FILE* f = fopen(path, "r");
    if (!f) break;
    unsigned long gpuId = 0;
    if (fscanf(f, "%lu", &gpuId) == 1 && gpuId != 0) count++;
    fclose(f);
  }
  return count;
}

}  // namespace

// Called once per forked process: processIdx of numProcesses.
int run_test(int processIdx, int numProcesses, const mori::cco::ccoUniqueId& uid) {
  g_rank = processIdx;
  if (g_torchStyle) {
    RankResult r;
    RunRank(processIdx, processIdx, numProcesses, uid, &r);
    return r.passed ? 0 : 1;
  }
  // Slice visibility before any HIP call; ROCR_VISIBLE_DEVICES stays unset.
  const int first = processIdx * g_devicesPerProcess;
  std::string vis;
  for (int i = 0; i < g_devicesPerProcess; i++) vis += (i ? "," : "") + std::to_string(first + i);
  setenv("HIP_VISIBLE_DEVICES", vis.c_str(), /*overwrite=*/1);
  std::vector<RankResult> results(g_devicesPerProcess);
  std::vector<std::thread> threads;
  for (int local = 0; local < g_devicesPerProcess; local++) {
    threads.emplace_back(RunRank, local, first + local, numProcesses * g_devicesPerProcess,
                         std::cref(uid), &results[local]);
  }
  for (auto& t : threads) t.join();
  for (const RankResult& r : results) {
    if (!r.passed) return 1;
  }
  return 0;
}

int main(int argc, char** argv) {
  int nProcesses = -1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--n_processes") && i + 1 < argc) {
      nProcesses = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--n_local_devices") && i + 1 < argc) {
      g_devicesPerProcess = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--torch_style")) {
      g_torchStyle = true;
    } else if (!strcmp(argv[i], "--bw_mib") && i + 1 < argc) {
      g_bwBytes = static_cast<size_t>(atoi(argv[++i])) << 20;
    } else if (i == 1 && argv[i][0] >= '0' && argv[i][0] <= '9') {
      nProcesses = atoi(argv[i]);  // a bare count, as tools/run_cco_tests.sh passes
    } else {
      fprintf(stderr,
              "usage: %s [--n_processes N] [--n_local_devices N] [--torch_style] [--bw_mib M]\n",
              argv[0]);
      return 1;
    }
  }
  if (g_devicesPerProcess < 1 || g_bwBytes == 0) {
    fprintf(stderr, "--n_local_devices and --bw_mib must be positive\n");
    return 1;
  }
  const int total = DetectTotalGpuCount();
  if (nProcesses < 0) nProcesses = g_torchStyle ? total : total / g_devicesPerProcess;
  const int perProcess = g_torchStyle ? 1 : g_devicesPerProcess;
  if (nProcesses < 1 || nProcesses * perProcess > total) {
    fprintf(stderr, "%d processes x %d GPUs exceed the host's %d\n", nProcesses, perProcess, total);
    return 1;
  }
  return ccoTestForkMode(nProcesses, "CCO LSA under sliced HIP visibility",
                         "/tmp/cco_lsa_hip_dev_assign_uid", 0);
}
