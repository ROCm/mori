// xgmi_gather_probe: the EP combine gather in isolation on one node. Every GPU at once gathers
// `tokens` tokens of `hidden` bf16: each token is cut into 1024-element parts, one warp item per
// part, which sums that part of 3 or 4 rows picked at random on random GPUs of the node (the
// expert outputs a relay reads) and writes it locally. Optional per-item extras mimic the relay:
// an uncached flag read before the loads (flag=1) and a completion atomic after the store
// (atomic=1).
//
//   xgmi_gather_probe <tokens> <rows per GPU> <blocks> <warps> <batch 1|2|4> <flag 0|1> <atomic 0|1>
//
// Prints per-GPU GB/s of peer reads (min / mean / max) and the gather time. Build:
// hipcc -O2 --offload-arch=gfx950 xgmi_gather_probe.hip
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                        \
  do {                                                                                  \
    hipError_t e_ = (x);                                                                \
    if (e_ != hipSuccess) {                                                             \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
      exit(1);                                                                          \
    }                                                                                   \
  } while (0)

constexpr int kMaxGpus = 8;
constexpr int kHidden = 3584, kPart = 1024, kRowBytes = kHidden * 2;
using Vec = unsigned int __attribute__((ext_vector_type(4)));

struct GArgs {
  unsigned char* buf[kMaxGpus];  // rows, then this GPU's output, then flags and counters
  int self, ngpu, tokens, rows;
};

__host__ __device__ inline unsigned Hash(unsigned x) {
  x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
  return x;
}
__host__ __device__ inline int Sources(int t) { return 3 + (Hash(t * 9 + 1) & 1); }
__host__ __device__ inline int SrcPeer(int t, int j, int ngpu) { return Hash(t * 9 + 2 + j) % ngpu; }
__host__ __device__ inline int SrcRow(int t, int j, int rows) { return Hash(t * 9 + 6 + j) % rows; }

__device__ inline float Bf(unsigned short h) { return __uint_as_float(static_cast<unsigned>(h) << 16); }
__device__ inline unsigned short ToBf(float f) { return static_cast<unsigned short>(__float_as_uint(f) >> 16); }

template <int kBatch, bool kFlag, bool kAtomic>
__global__ void Gather(GArgs a) {
  const int warps = gridDim.x * blockDim.x / 64;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
  const int lane = threadIdx.x % 64;
  constexpr int kParts = (kHidden + kPart - 1) / kPart;
  unsigned char* out = a.buf[a.self] + static_cast<size_t>(a.rows) * kRowBytes;
  unsigned long long* flags = reinterpret_cast<unsigned long long*>(out + static_cast<size_t>(a.tokens) * kRowBytes);
  int* counters = reinterpret_cast<int*>(flags + 4096);
  for (int item = warp; item < a.tokens * kParts; item += warps) {
    const int t = item / kParts, p = item % kParts;
    if constexpr (kFlag) {
      unsigned long long f = 0;
      if (lane == 0) f = __hip_atomic_load(flags + (t / 64) % 4096, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      f = __shfl(f, 0);
      if (f == 0xdeadbeefULL) continue;  // never: the flag only gates, as a chunk flag does
    }
    const int k = Sources(t);
    const Vec* src[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      src[j] = reinterpret_cast<const Vec*>(a.buf[SrcPeer(t, j, a.ngpu)] +
                                            static_cast<size_t>(SrcRow(t, j, a.rows)) * kRowBytes + p * kPart * 2);
    const int nelem = min(kPart, kHidden - p * kPart);
    const int vecs = nelem / 8;
    Vec* dst = reinterpret_cast<Vec*>(out + static_cast<size_t>(t) * kRowBytes + p * kPart * 2);
    for (int v = lane; v < vecs; v += 64) {
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int first = 0; first < k; first += kBatch) {
        Vec regs[kBatch];
#pragma unroll
        for (int u = 0; u < kBatch; u++)
          if (first + u < k) regs[u] = src[first + u][v];
#pragma unroll
        for (int u = 0; u < kBatch; u++) {
          if (first + u >= k) continue;
          const unsigned short* e = reinterpret_cast<const unsigned short*>(&regs[u]);
#pragma unroll
          for (int x = 0; x < 8; x++) acc[x] += Bf(e[x]);
        }
      }
      Vec o;
      unsigned short* oe = reinterpret_cast<unsigned short*>(&o);
#pragma unroll
      for (int x = 0; x < 8; x++) oe[x] = ToBf(acc[x]);
      dst[v] = o;
    }
    if constexpr (kAtomic) {
      __builtin_amdgcn_s_waitcnt(0);
      if (lane == 0) atomicAdd(counters + (item / 32) % 4096, 1);
    }
  }
}

template <int B, bool F, bool A>
void L(int blocks, int threads, const GArgs& a, hipStream_t s) {
  hipLaunchKernelGGL((Gather<B, F, A>), dim3(blocks), dim3(threads), 0, s, a);
}
void Launch(int batch, bool flag, bool atomic, int blocks, int threads, const GArgs& a, hipStream_t s) {
#define C(B)                                          \
  if (batch == B) {                                   \
    if (flag && atomic) return L<B, true, true>(blocks, threads, a, s);    \
    if (flag) return L<B, true, false>(blocks, threads, a, s);             \
    if (atomic) return L<B, false, true>(blocks, threads, a, s);           \
    return L<B, false, false>(blocks, threads, a, s);                      \
  }
  C(1) C(2) C(4)
#undef C
  fprintf(stderr, "batch must be 1, 2 or 4\n");
  exit(2);
}

int main(int argc, char** argv) {
  if (argc != 8) {
    fprintf(stderr, "usage: %s <tokens> <rows> <blocks> <warps> <batch> <flag> <atomic>\n", argv[0]);
    return 2;
  }
  const int tokens = atoi(argv[1]), rows = atoi(argv[2]), blocks = atoi(argv[3]),
            warps = atoi(argv[4]), batch = atoi(argv[5]);
  const bool flag = atoi(argv[6]), atomic = atoi(argv[7]);
  int ngpu = 0;
  CHECK(hipGetDeviceCount(&ngpu));
  ngpu = std::min(ngpu, kMaxGpus);
  size_t bytes = static_cast<size_t>(rows + tokens) * kRowBytes + 4096 * 8 + 4096 * 4;

  // Uncached VMM, mapped on every GPU: the cco window's memory type.
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypeUncached;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = 0;
  size_t gran = 0;
  CHECK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended));
  bytes = (bytes + gran - 1) / gran * gran;
  std::vector<hipMemAccessDesc> access(ngpu);
  for (int p = 0; p < ngpu; p++) {
    access[p].location.type = hipMemLocationTypeDevice;
    access[p].location.id = p;
    access[p].flags = hipMemAccessFlagsProtReadWrite;
  }
  GArgs a{};
  for (int g = 0; g < ngpu; g++) {
    CHECK(hipSetDevice(g));
    prop.location.id = g;
    hipMemGenericAllocationHandle_t h;
    void* base = nullptr;
    CHECK(hipMemCreate(&h, bytes, &prop, 0));
    CHECK(hipMemAddressReserve(&base, bytes, 0, nullptr, 0));
    CHECK(hipMemMap(base, bytes, 0, h, 0));
    CHECK(hipMemSetAccess(base, bytes, access.data(), ngpu));
    CHECK(hipMemset(base, 0, bytes));
    CHECK(hipDeviceSynchronize());
    a.buf[g] = static_cast<unsigned char*>(base);
  }
  a.ngpu = ngpu;
  a.tokens = tokens;
  a.rows = rows;

  std::vector<hipStream_t> st(ngpu);
  std::vector<hipEvent_t> e0(ngpu), e1(ngpu);
  for (int g = 0; g < ngpu; g++) {
    CHECK(hipSetDevice(g));
    CHECK(hipStreamCreate(&st[g]));
    CHECK(hipEventCreate(&e0[g]));
    CHECK(hipEventCreate(&e1[g]));
  }
  const int warmup = 3, iters = 15;
  std::vector<std::vector<double>> us(ngpu);
  for (int it = 0; it < warmup + iters; it++) {
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      a.self = g;
      CHECK(hipEventRecord(e0[g], st[g]));
      Launch(batch, flag, atomic, blocks, warps * 64, a, st[g]);
      CHECK(hipEventRecord(e1[g], st[g]));
    }
    for (int g = 0; g < ngpu; g++) {
      CHECK(hipSetDevice(g));
      CHECK(hipStreamSynchronize(st[g]));
      float ms = 0;
      CHECK(hipEventElapsedTime(&ms, e0[g], e1[g]));
      if (it >= warmup) us[g].push_back(ms * 1e3);
    }
  }
  // Peer bytes read by each GPU (sources on another GPU), from the same hash the kernel uses.
  std::vector<double> gbps(ngpu), med(ngpu);
  for (int g = 0; g < ngpu; g++) {
    double remote = 0;
    for (int t = 0; t < tokens; t++)
      for (int j = 0; j < Sources(t); j++)
        if (SrcPeer(t, j, ngpu) != g) remote += kRowBytes;
    std::sort(us[g].begin(), us[g].end());
    med[g] = us[g][us[g].size() / 2];
    gbps[g] = remote / (med[g] * 1e-6) / 1e9;
  }
  double mn = *std::min_element(gbps.begin(), gbps.end()), mx = *std::max_element(gbps.begin(), gbps.end());
  double mean = 0, tmean = 0;
  for (int g = 0; g < ngpu; g++) mean += gbps[g] / ngpu, tmean += med[g] / ngpu;
  printf("gather tokens=%d rows=%d blocks=%d warps=%d batch=%d flag=%d atomic=%d: %.1f us, peer GB/s per GPU min %.1f mean %.1f max %.1f\n",
         tokens, rows, blocks, warps, batch, flag, atomic, tmean, mn, mean, mx);
  return 0;
}
