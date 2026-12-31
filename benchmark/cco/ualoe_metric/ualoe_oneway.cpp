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
// One-way latency between two GPUs: from a store on one to the moment the other sees it.
//
// ualoe_latency times a store until it is acknowledged, which is a round trip. Here the receiver
// polls its own memory and answers with the same store, and one way comes out twice:
//   - half of the exchange, since both ways do the same. This is the number to use;
//   - each way by itself, from the time it was sent on one GPU's clock and seen on the other's.
//     The two clocks are aligned through the CPU's, which KFD reads together with each GPU's. That
//     is good to a few tenths of a microsecond at worst, so this is a check, not a result.
// A way ends when the receiver can use the data, so it contains the poll that finds it. The same
// exchange between two blocks of one GPU is the local baseline.
//
// Usage: ualoe_oneway [src dst]     without arguments: every pair

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#if __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define HC(x)                                                                  \
  do {                                                                         \
    hipError_t e = (x);                                                        \
    if (e != hipSuccess) {                                                     \
      printf("HIP FAIL %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

using Ticks = unsigned long long;

// How the receiver learns that the data is there.
enum Mode { kDatumIsFlag, kFlagWithData, kFenceThenFlag, kNumModes };
constexpr const char* kModeNames[kNumModes] = {"4 B, the datum is the flag",
                                               "8 B, datum and flag (LL)", "8 B, fence, flag"};

constexpr int kExchanges = 4000;
constexpr int kSkipped = 200;        // the first ones: the two kernels do not start together
constexpr int kRounds = 9;           // each with inboxes on other pages, which can be on other dies
constexpr double kWarmUp = 3;        // seconds: a GPU that was idle is slower at first
constexpr Ticks kGiveUp = 50000000;  // 0.5 s at 100 MHz, so that no kernel can hang

struct Inbox {  // a page
  Ticks word;
  Ticks pad[15];
  Ticks data;  // kFenceThenFlag only
  Ticks rest[495];
};
static_assert(sizeof(Inbox) == 4096);

// Per exchange, on the clock of the GPU that writes it.
struct Record {
  Ticks sent;      // side 0
  Ticks answered;  // side 0
  Ticks seen;      // side 1
};

__device__ __forceinline__ Ticks Now() {
  __builtin_amdgcn_sched_barrier(0);
  Ticks t = wall_clock64();
  __builtin_amdgcn_sched_barrier(0);
  return t;
}

template <typename T>
__device__ __forceinline__ void Store(T* to, T value) {
  __hip_atomic_store(to, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void Send(int mode, Inbox* to, unsigned i) {
  const Ticks both = (static_cast<Ticks>(i) << 32) | i;
  if (mode == kDatumIsFlag) {
    Store(reinterpret_cast<unsigned*>(&to->word), i);
  } else if (mode == kFlagWithData) {
    Store(&to->word, both);
  } else {
    Store(&to->data, both);
    __threadfence_system();
    Store(&to->word, both);
  }
}

// When the i-th message was seen; 0 if it did not come in time.
__device__ __forceinline__ Ticks Await(Inbox* mine, unsigned i) {
  const Ticks start = Now();
  while (static_cast<unsigned>(
             __hip_atomic_load(&mine->word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) != i) {
    if (Now() - start > kGiveUp) return 0;
  }
  return Now();
}

__device__ void Exchange(int side, int mode, Inbox* mine, Inbox* peer, Record* rec, int* done) {
  for (int i = 1; i <= kExchanges; ++i) {
    if (side == 0) {
      rec[i].sent = Now();
      Send(mode, peer, i);
      if (!(rec[i].answered = Await(mine, i))) return;
    } else {
      if (!(rec[i].seen = Await(mine, i))) return;
      Send(mode, peer, i);
    }
  }
  *done = 1;
}

// One side on each GPU, or both sides as two blocks of one.
__global__ void ExchangeKernel(int side, int mode, Inbox* mine, Inbox* peer, Record* rec,
                               int* done) {
  if (threadIdx.x) return;
  if (blockIdx.x == 0) {
    Exchange(side, mode, mine, peer, rec, done);
  } else {
    Exchange(1 - side, mode, peer, mine, rec + kExchanges + 1, done + 1);
  }
}

// A GPU's constant clock and the CPU's CLOCK_MONOTONIC_RAW at the same moment.
struct ClockPoint {
  double tick{0};
  double ns{0};
};

class GpuClocks {
 public:
  explicit GpuClocks(int gpus) : ids_(gpus, 0) {
#ifdef AMDKFD_IOC_GET_CLOCK_COUNTERS
    for (int node = 0;; ++node) {
      const std::string dir = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node);
      std::ifstream file(dir + "/properties");
      if (!file) break;
      std::map<std::string, long> prop;
      for (std::string line; std::getline(file, line);) {  // not every value is a number
        std::istringstream fields(line);
        std::string key;
        long value = 0;
        if (fields >> key >> value) prop[key] = value;
      }
      if (prop["simd_count"] == 0) continue;  // a CPU
      for (int g = 0; g < gpus; ++g) {
        hipDeviceProp_t p;
        HC(hipGetDeviceProperties(&p, g));
        if (p.pciDomainID == prop["domain"] &&
            ((p.pciBusID << 8) | (p.pciDeviceID << 3)) == (prop["location_id"] & ~7L)) {
          std::ifstream(dir + "/gpu_id") >> ids_[g];
        }
      }
    }
    fd_ = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    for (int g = 0; g < gpus; ++g) ok_ = ok_ && ids_[g] != 0 && Read(g).tick > 0;
#else
    ok_ = false;
#endif
  }

  // False without KFD's header or its answer: no way can be timed by itself then.
  bool ok() const { return ok_; }

  // The best of many looks: the one during which the least time passed.
  ClockPoint Read(int gpu) const {
    ClockPoint best;
#ifdef AMDKFD_IOC_GET_CLOCK_COUNTERS
    double least = 1e300;
    for (int i = 0; i < 1000; ++i) {
      kfd_ioctl_get_clock_counters_args args{};
      args.gpu_id = ids_[gpu];
      const double before = RawNs();
      if (ioctl(fd_, AMDKFD_IOC_GET_CLOCK_COUNTERS, &args) != 0) return {};
      const double took = RawNs() - before;
      if (took >= least) continue;
      least = took;
      best = {static_cast<double>(args.gpu_clock_counter),
              static_cast<double>(args.cpu_clock_counter)};
    }
#endif
    return best;
  }

 private:
  static double RawNs() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
  }

  std::vector<uint32_t> ids_;  // KFD's, by HIP device
  int fd_{-1};
  bool ok_{true};
};

double Median(std::vector<double> v) {
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

struct Result {
  std::vector<double> half, there, back;  // ns, one per round
};

class Bench {
 public:
  explicit Bench(int gpus) : clocks_(gpus) {
    for (int g = 0; g < gpus; ++g) {
      HC(hipSetDevice(g));
      for (int p = 0; p < gpus; ++p) {
        if (p != g) (void)hipDeviceEnablePeerAccess(p, 0);
      }
      Buffers b;
      // Uncached, so that a poll reads memory.
      HC(hipExtMallocWithFlags(reinterpret_cast<void**>(&b.inbox), kInboxes * sizeof(Inbox),
                               hipDeviceMallocUncached));
      HC(hipMalloc(&b.rec, 2 * sizeof(Record) * (kExchanges + 1)));
      HC(hipMalloc(&b.done, 2 * sizeof(int)));
      buffers_.push_back(b);
    }
  }

  bool aligned() const { return clocks_.ok(); }

  void Run(int mode, int src, int dst, int round, Result* result) {
    const bool local = src == dst;
    for (int g : {src, dst}) {
      HC(hipSetDevice(g));
      HC(hipMemset(buffers_[g].inbox, 0, kInboxes * sizeof(Inbox)));
      HC(hipMemset(buffers_[g].done, 0, 2 * sizeof(int)));
      HC(hipDeviceSynchronize());
    }
    const ClockPoint src0 = clocks_.Read(src), dst0 = clocks_.Read(dst);
    Buffers &a = buffers_[src], &b = buffers_[dst];
    Inbox* mine = a.inbox + round;
    Inbox* theirs = local ? mine + kRounds : b.inbox + round;
    if (!local) {
      hipLaunchKernelGGL(ExchangeKernel, dim3(1), dim3(1), 0, 0, 1, mode, theirs, mine, b.rec,
                         b.done);
      HC(hipSetDevice(src));
    }
    hipLaunchKernelGGL(ExchangeKernel, dim3(local ? 2 : 1), dim3(1), 0, 0, 0, mode, mine, theirs,
                       a.rec, a.done);
    HC(hipDeviceSynchronize());
    HC(hipSetDevice(dst));
    HC(hipDeviceSynchronize());
    const ClockPoint src1 = clocks_.Read(src), dst1 = clocks_.Read(dst);

    int done[2];
    std::vector<Record> x(kExchanges + 1), y(kExchanges + 1);
    const size_t bytes = x.size() * sizeof(Record);
    HC(hipMemcpy(&done[0], a.done, sizeof(int), hipMemcpyDeviceToHost));
    HC(hipMemcpy(&done[1], local ? a.done + 1 : b.done, sizeof(int), hipMemcpyDeviceToHost));
    HC(hipMemcpy(x.data(), a.rec, bytes, hipMemcpyDeviceToHost));
    HC(hipMemcpy(y.data(), local ? a.rec + x.size() : b.rec, bytes, hipMemcpyDeviceToHost));
    if (!done[0] || !done[1]) {
      printf("GPU%d <-> GPU%d: a message did not arrive\n", src, dst);
      exit(1);
    }

    // Without the clocks aligned, 100 MHz is close enough for the exchange itself.
    const bool aligned = clocks_.ok();
    auto ns = [aligned](Ticks t, const ClockPoint& p, const ClockPoint& q) {
      if (!aligned) return static_cast<double>(t) * 10;
      return p.ns + (static_cast<double>(t) - p.tick) * (q.ns - p.ns) / (q.tick - p.tick);
    };
    std::vector<double> half, there, back;
    for (int i = kSkipped; i <= kExchanges; ++i) {
      const double sent = ns(x[i].sent, src0, src1), answered = ns(x[i].answered, src0, src1);
      const double seen = ns(y[i].seen, dst0, dst1);
      half.push_back((answered - sent) / 2);
      there.push_back(seen - sent);
      back.push_back(answered - seen);
    }
    result->half.push_back(Median(half));
    result->there.push_back(Median(there));
    result->back.push_back(Median(back));
  }

 private:
  static constexpr int kInboxes = 2 * kRounds;
  struct Buffers {
    Inbox* inbox{nullptr};  // by round; the second half is for the second block of the baseline
    Record* rec{nullptr};
    int* done{nullptr};
  };

  GpuClocks clocks_;
  std::vector<Buffers> buffers_;
};

int main(int argc, char** argv) {
  int gpus = 0;
  HC(hipGetDeviceCount(&gpus));
  std::vector<std::pair<int, int>> pairs;
  if (argc == 3) {
    pairs = {{atoi(argv[1]), atoi(argv[2])}};
  } else {
    for (int s = 0; s < gpus; ++s) {
      for (int d = 0; d < gpus; ++d) {
        if (s != d) pairs.push_back({s, d});
      }
    }
  }
  std::vector<int> used;
  for (auto [s, d] : pairs) {
    int ok = 0;
    if (s < 0 || d < 0 || s >= gpus || d >= gpus || s == d ||
        hipDeviceCanAccessPeer(&ok, s, d) != hipSuccess || !ok) {
      printf("usage: ualoe_oneway [src dst], two GPUs of %d with peer access\n", gpus);
      return 1;
    }
    for (int g : {s, d}) {
      if (std::find(used.begin(), used.end(), g) == used.end()) used.push_back(g);
    }
  }
  if (pairs.empty()) {
    printf("needs two GPUs\n");
    return 1;
  }

  Bench bench(gpus);
  std::map<std::pair<int, int>, Result> results[kNumModes];
  auto run = [&](int round) {
    for (int mode = 0; mode < kNumModes; ++mode) {
      for (int g : used) bench.Run(mode, g, g, round, &results[mode][{g, g}]);
      for (auto [s, d] : pairs) bench.Run(mode, s, d, round, &results[mode][{s, d}]);
    }
  };
  const auto start = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < kWarmUp)
    run(0);
  for (auto& r : results) r.clear();
  for (int i = 0; i < kRounds; ++i) run(i);

  printf("# one way in ns, medians of %d rounds of %d exchanges, %zu pair(s)\n", kRounds,
         kExchanges - kSkipped, pairs.size());
  printf("%-28s %10s %8s %8s %8s %8s\n", "", "exchange/2", "there", "back", "local", "crossing");
  double unlike = 0;
  for (int mode = 0; mode < kNumModes; ++mode) {
    std::vector<double> half, there, back, local;
    for (auto& [pair, r] : results[mode]) {
      if (pair.first == pair.second) {
        local.push_back(Median(r.half));
        continue;
      }
      half.push_back(Median(r.half));
      there.push_back(Median(r.there));
      back.push_back(Median(r.back));
      unlike = std::max(unlike, std::abs(there.back() - back.back()));
    }
    printf("%-28s %10.0f ", kModeNames[mode], Median(half));
    if (bench.aligned()) {
      printf("%8.0f %8.0f ", Median(there), Median(back));
    } else {
      printf("%8s %8s ", "-", "-");
    }
    printf("%8.0f %8.0f\n", Median(local), Median(half) - Median(local));
  }
  if (bench.aligned()) {
    printf(
        "# there and back of a pair differ by up to %.0f ns, the error of aligning the clocks "
        "included\n",
        unlike);
  } else {
    printf("# no there and back: KFD did not give the GPUs' clocks\n");
  }

  if (pairs.size() > 1) {
    printf("\n# %s: exchange/2 by pair\n%6s", kModeNames[kDatumIsFlag], "");
    for (int d = 0; d < gpus; ++d) printf("%7d", d);
    for (int s = 0; s < gpus; ++s) {
      printf("\n%6d", s);
      for (int d = 0; d < gpus; ++d) {
        if (s == d) {
          printf("%7s", "-");
        } else {
          printf("%7.0f", Median(results[kDatumIsFlag][{s, d}].half));
        }
      }
    }
    printf("\n");
  }
  return 0;
}
