// xgmi_probe: all-to-all peer bandwidth on one node, moved the way an EP gather (pull) or a
// scatter (push) moves it. Every GPU runs at once; each moves `per-peer` bytes to or from each of
// the other GPUs in 16 B vectors, 1 KB (one wave) per peer before the next peer, `unroll` vectors
// per lane in flight.
//
//   xgmi_probe <pull|push> <vmm_uncached|vmm_pinned|malloc> <per-peer MiB> <blocks> <warps> <unroll>
//
// Prints one line: mode, memory, geometry, and per-GPU GB/s of peer traffic (min / mean / max over
// GPUs, median over timed iterations). Build: hipcc -O2 --offload-arch=gfx950 xgmi_probe.hip
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x)                                                                    \
  do {                                                                              \
    hipError_t e_ = (x);                                                            \
    if (e_ != hipSuccess) {                                                         \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
      exit(1);                                                                      \
    }                                                                               \
  } while (0)

constexpr int kMaxGpus = 8;
using Vec = unsigned int __attribute__((ext_vector_type(4)));

struct Args {
  Vec* buf[kMaxGpus];  // every GPU's buffer, as mapped on this GPU
  int self, ngpu;
  size_t vecsPerPeer;  // 16 B vectors moved per peer
};

// Vector v of this GPU's work: wave-sized runs rotate over the peers, so a warp's consecutive
// iterations hit different peers, as a relay's sources do.
template <bool kPush, int kUnroll>
__global__ void Move(Args a) {
  const int peers = a.ngpu - 1;
  const size_t total = a.vecsPerPeer * peers;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto where = [&](size_t v, int& peer, size_t& off) {
    const size_t run = v / 64, lane = v % 64;
    peer = static_cast<int>(run % peers);
    peer += peer >= a.self;  // skip self
    off = (run / peers) * 64 + lane;
  };
  for (size_t base = tid; base < total; base += stride * kUnroll) {
    Vec regs[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; u++) {
      const size_t v = base + u * stride;
      if (v >= total) break;
      int peer;
      size_t off;
      where(v, peer, off);
      // pull: read the peer's slice of this GPU's region; push: read local.
      regs[u] = kPush ? a.buf[a.self][a.vecsPerPeer * peer + off]
                      : a.buf[peer][a.vecsPerPeer * a.self + off];
    }
#pragma unroll
    for (int u = 0; u < kUnroll; u++) {
      const size_t v = base + u * stride;
      if (v >= total) break;
      int peer;
      size_t off;
      where(v, peer, off);
      if (kPush)
        a.buf[peer][a.vecsPerPeer * a.self + off + a.vecsPerPeer * kMaxGpus] = regs[u];
      else
        a.buf[a.self][a.vecsPerPeer * peer + off + a.vecsPerPeer * kMaxGpus] = regs[u];
    }
  }
}

template <bool kPush>
void Launch(int unroll, int blocks, int threads, const Args& a, hipStream_t s) {
  switch (unroll) {
#define CASE(U) \
  case U: hipLaunchKernelGGL((Move<kPush, U>), dim3(blocks), dim3(threads), 0, s, a); break;
    CASE(1) CASE(2) CASE(4) CASE(8)
#undef CASE
    default: fprintf(stderr, "unroll must be 1, 2, 4 or 8\n"); exit(2);
  }
}

int main(int argc, char** argv) {
  if (argc != 7) {
    fprintf(stderr, "usage: %s <pull|push> <vmm_uncached|vmm_pinned|malloc> <per-peer MiB> "
                    "<blocks> <warps> <unroll>\n", argv[0]);
    return 2;
  }
  const bool push = std::string(argv[1]) == "push";
  const std::string mem = argv[2];
  const size_t perPeer = static_cast<size_t>(atof(argv[3]) * (1 << 20)) / 16 * 16;
  const int blocks = atoi(argv[4]), warps = atoi(argv[5]), unroll = atoi(argv[6]);
  int ngpu = 0;
  CHECK(hipGetDeviceCount(&ngpu));
  ngpu = std::min(ngpu, kMaxGpus);
  // Region per GPU: kMaxGpus source slices then kMaxGpus destination slices.
  size_t bytes = perPeer * kMaxGpus * 2;

  std::vector<void*> base(ngpu);
  if (mem == "malloc") {
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      CHECK(hipMalloc(&base[g], bytes));
      for (int p = 0; p < ngpu; p++)
        if (p != g) CHECK(hipDeviceEnablePeerAccess(p, 0));
    }
  } else {
    // One VA range per GPU, mapped and readable/writable from every GPU: a cco window in small.
    hipMemAllocationProp prop{};
    prop.type = mem == "vmm_uncached" ? hipMemAllocationTypeUncached : hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    size_t gran = 0;
    prop.location.id = 0;
    CHECK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended));
    bytes = (bytes + gran - 1) / gran * gran;
    std::vector<hipMemAccessDesc> access(ngpu);
    for (int p = 0; p < ngpu; p++) {
      access[p].location.type = hipMemLocationTypeDevice;
      access[p].location.id = p;
      access[p].flags = hipMemAccessFlagsProtReadWrite;
    }
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      prop.location.id = g;
      hipMemGenericAllocationHandle_t h;
      CHECK(hipMemCreate(&h, bytes, &prop, 0));
      CHECK(hipMemAddressReserve(&base[g], bytes, 0, nullptr, 0));
      CHECK(hipMemMap(base[g], bytes, 0, h, 0));
      CHECK(hipMemSetAccess(base[g], bytes, access.data(), ngpu));
    }
  }
  for (int g = 0; g < ngpu; g++) {
    CHECK(hipSetDevice(g));
    CHECK(hipMemset(base[g], g + 1, bytes));
    CHECK(hipDeviceSynchronize());
  }

  Args a{};
  for (int g = 0; g < ngpu; g++) a.buf[g] = static_cast<Vec*>(base[g]);
  a.ngpu = ngpu;
  a.vecsPerPeer = perPeer / 16;
  std::vector<hipStream_t> st(ngpu);
  std::vector<hipEvent_t> e0(ngpu), e1(ngpu);
  for (int g = 0; g < ngpu; g++) {
    CHECK(hipSetDevice(g));
    CHECK(hipStreamCreate(&st[g]));
    CHECK(hipEventCreate(&e0[g]));
    CHECK(hipEventCreate(&e1[g]));
  }
  const int warmup = 3, iters = 15;
  std::vector<std::vector<double>> gbps(ngpu);
  for (int it = 0; it < warmup + iters; it++) {
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      a.self = g;
      CHECK(hipEventRecord(e0[g], st[g]));
      if (push)
        Launch<true>(unroll, blocks, warps * 64, a, st[g]);
      else
        Launch<false>(unroll, blocks, warps * 64, a, st[g]);
      CHECK(hipEventRecord(e1[g], st[g]));
    }
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      CHECK(hipStreamSynchronize(st[g]));
      float ms = 0;
      CHECK(hipEventElapsedTime(&ms, e0[g], e1[g]));
      if (it >= warmup) gbps[g].push_back(perPeer * (ngpu - 1) / (ms * 1e-3) / 1e9);
    }
  }
  std::vector<double> med(ngpu);
  for (int g = 0; g < ngpu; g++) {
    std::sort(gbps[g].begin(), gbps[g].end());
    med[g] = gbps[g][gbps[g].size() / 2];
  }
  double mn = *std::min_element(med.begin(), med.end());
  double mx = *std::max_element(med.begin(), med.end());
  double mean = 0;
  for (double m : med) mean += m / ngpu;
  printf("%s %s per_peer=%.2fMiB blocks=%d warps=%d unroll=%d gpus=%d GB/s per GPU min %.1f mean %.1f max %.1f\n",
         argv[1], mem.c_str(), perPeer / 1048576.0, blocks, warps, unroll, ngpu, mn, mean, mx);
  return 0;
}
