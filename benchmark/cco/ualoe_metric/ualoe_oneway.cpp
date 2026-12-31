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
// One-way latency between two GPUs: from a store on one to the moment the other has the data.
//
// ualoe_latency times a store until it is acknowledged, which is a round trip. Here the receiver
// polls its own memory and answers with the same message, so half of the exchange is one way. A way
// ends when the receiver has loaded the whole message.
//
// Usage:
//   ualoe_oneway [gpu gpu]                 two GPUs of this host; without arguments every pair
//   ualoe_oneway listen [-port=N]          every pair across two hosts whose GPUs share a UALoE
//   ualoe_oneway connect <ip> [-port=N]    fabric: start one on each host, the listening one prints

#include <arpa/inet.h>
#include <hip/hip_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__gfx1250__)
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

bool Ok(hipError_t e, const char* what, int line) {
  if (e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled) return true;
  printf("HIP FAIL line %d %s: %s\n", line, what, hipGetErrorString(e));
  return false;
}
#define OK(x) Ok((x), #x, __LINE__)
#define HC(x)            \
  do {                   \
    if (!OK(x)) exit(1); \
  } while (0)

using Ticks = unsigned long long;

// A message is `words` times the same number, sent and received by `threads` threads of one wave,
// each its own part.
struct Mode {
  const char* name;
  int threads;
  int words;
  bool tdm;   // sent by the tensor DMA from LDS, gfx1250 only
  bool flag;  // a flag follows when the data is out; otherwise the data itself tells
};
constexpr Mode kModes[] = {
    {"CU 4 B, the datum is the flag", 1, 1, false, false},
    {"CU 8 B, datum and flag (LL)", 1, 2, false, false},
    {"CU 8 B, fence, flag", 1, 2, false, true},
    {"CU 4 KB, every word is a flag", 32, 1024, false, false},
    {"TDM 128 B, every word is a flag", 32, 32, true, false},
    {"TDM 4 KB, every word is a flag", 32, 1024, true, false},
    {"TDM 4 KB, wait, flag", 32, 1024, true, true},
};
constexpr int kNumModes = sizeof(kModes) / sizeof(kModes[0]);
constexpr int kMaxPart = 32;  // a thread's words are 1, 2 or this many

constexpr int kExchanges = 3000;
constexpr int kSkipped = 200;  // the first ones: the two kernels do not start together
constexpr int kRounds = 3;
constexpr int kWarming = -1;         // instead of a round
constexpr double kWarmUp = 3;        // seconds: a GPU that was idle is slower at first
constexpr Ticks kPause = 500;        // 5 us at 100 MHz, in which the other side prepares its answer
constexpr Ticks kGiveUp = 50000000;  // 0.5 s at 100 MHz, so that no kernel can hang

// Where a GPU receives. Messages take turns, because the latency depends on the page.
struct Box {
  unsigned data[1024];
  unsigned flag[1024];
};
constexpr int kBoxes = 16;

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

template <typename T>
__device__ __forceinline__ T Load(T* from) {
  return __hip_atomic_load(from, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One row from LDS to memory, and the wait for its acknowledgement.
#if defined(__gfx1250__)
__device__ __forceinline__ void TdmStore(unsigned* to, unsigned* lds, int words) {
  using U4 = unsigned __attribute__((ext_vector_type(4)));
  using U8 = unsigned __attribute__((ext_vector_type(8)));
  gfx1250_TDM_GROUP0 where;
  where.ldsAddr(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)));
  where.globalAddr(reinterpret_cast<uintptr_t>(to));
  gfx1250_TDM_GROUP1 shape;
  shape.dataSize(2);  // log2 of a word
  shape.tensorDim0(words);
  shape.tensorDim1(1);
  shape.tensorDim0Stride(words);
  shape.tensorDim1Stride(1);
  shape.tileDim0(words);
  shape.tileDim1(1);
  constexpr int kSystemScope = 3 << 3;
  __builtin_amdgcn_tensor_store_from_lds(__builtin_bit_cast(U4, where.m_bitfield),
                                         __builtin_bit_cast(U8, shape.m_bitfield), U4{}, U4{}, U8{},
                                         kSystemScope);
}
__device__ __forceinline__ void TdmWait() { asm volatile("s_wait_tensorcnt 0" ::: "memory"); }
#else
__device__ __forceinline__ void TdmStore(unsigned*, unsigned*, int) {}
__device__ __forceinline__ void TdmWait() {}
#endif

// One side of an exchange. Message i is all i.
class Side {
 public:
  __device__ Side(const Mode& mode, Box* mine, Box* peer, unsigned* lds)
      : mode_(mode), mine_(mine), peer_(peer), lds_(lds), part_(mode.words / mode.threads) {
    first_ = threadIdx.x * part_;
  }

  // TDM reads LDS until it is acknowledged, so this is not part of the time.
  __device__ void Prepare(unsigned i) {
    if (!mode_.tdm) return;
    TdmWait();
    for (int k = 0; k < part_; ++k) lds_[first_ + k] = i;
    __threadfence_block();
  }

  __device__ void Send(unsigned i) {
    Box* to = peer_ + i % kBoxes;
    if (mode_.tdm) {
      TdmStore(to->data, lds_, mode_.words);
    } else if (part_ == 1) {
      Store(to->data + first_, i);
    } else if (part_ == 2) {
      Store(reinterpret_cast<Ticks*>(to->data + first_), Twice(i));
    } else {
      uint4* at = reinterpret_cast<uint4*>(to->data + first_);  // the widest store there is
      for (int k = 0; k < kMaxPart / 4; ++k) at[k] = make_uint4(i, i, i, i);
      asm volatile("" : : : "memory");
    }
    if (!mode_.flag) return;
    if (mode_.tdm) {
      TdmWait();
    } else {
      __threadfence_system();
    }
    if (threadIdx.x == 0) Store(to->flag, i);
  }

  // Until the whole message is loaded; false if that takes too long.
  __device__ bool Await(unsigned i) {
    Box* from = mine_ + i % kBoxes;
    const Ticks start = Now();
    while (!(mode_.flag ? __all(Load(from->flag) == i) : Loaded(from->data, i))) {
      if (Now() - start > kGiveUp) return false;
    }
    if (mode_.flag) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      const int whole = Loaded(from->data, i);
      asm volatile("" : : "v"(whole) : "memory");  // before the caller takes the time
      if (!whole) torn_ = true;
    }
    return true;
  }

  __device__ bool Torn() const { return torn_; }

 private:
  // Loads every thread's part; whether all of it is message i.
  __device__ __forceinline__ bool Loaded(unsigned* data, unsigned i) const {
    if (part_ == 1) return __all(Load(data + first_) == i);
    Ticks* from = reinterpret_cast<Ticks*>(data + first_);
    if (part_ == 2) return __all(Load(from) == Twice(i));
    Ticks loaded[kMaxPart / 2];  // all on their way before the first one is looked at
#pragma unroll
    for (int k = 0; k < kMaxPart / 2; ++k) loaded[k] = Load(from + k);
    bool whole = true;
#pragma unroll
    for (int k = 0; k < kMaxPart / 2; ++k) whole &= loaded[k] == Twice(i);
    return __all(whole);
  }

  __device__ static Ticks Twice(unsigned i) { return (static_cast<Ticks>(i) << 32) | i; }

  Mode mode_;
  Box *mine_, *peer_;
  unsigned* lds_;
  int part_, first_;
  bool torn_{false};
};

enum Outcome { kGaveUp, kTorn, kArrived };  // the worst first

// Side 0 starts every exchange and times it. As two blocks on one GPU: both sides.
__global__ void ExchangeKernel(Mode mode, int side, Box* mine, Box* peer, Ticks* took,
                               int* outcome) {
  __shared__ unsigned lds[1024];
  const bool second = blockIdx.x == 1;
  if (second) side = 1 - side;
  Side self(mode, second ? peer : mine, second ? mine : peer, lds);
  self.Prepare(1);
  for (int i = 1; i <= kExchanges; ++i) {
    if (side == 0) {
      for (const Ticks start = Now(); Now() - start < kPause;) {
      }
      const Ticks start = Now();
      self.Send(i);
      if (!self.Await(i)) return;
      const Ticks end = Now();
      if (threadIdx.x == 0) took[i] = end - start;
      self.Prepare(i + 1);
    } else {
      if (!self.Await(i)) return;
      self.Send(i);
      self.Prepare(i + 1);
    }
  }
  if (threadIdx.x == 0) outcome[blockIdx.x] = self.Torn() ? kTorn : kArrived;
}

__global__ void SpinKernel(Ticks* took, Ticks ticks) {
  const Ticks start = wall_clock64();
  while (wall_clock64() - start < ticks) {
  }
  *took = wall_clock64() - start;
}

// The other host.
class Link {
 public:
  Link(const char* ip, int port) {  // no ip: waits for the other one
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    int s = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    if (!ip) {
      setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
      if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) || listen(s, 1)) Fail("listen");
      printf("# waiting on port %d\n", port);
      fflush(stdout);
      fd_ = accept(s, nullptr, nullptr);
      close(s);
    } else {
      if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) Fail("the address");
      if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) fd_ = s;
    }
    if (fd_ < 0) Fail("connect");
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
  }

  template <typename T>
  T Swap(const T& mine) {
    T theirs;
    if (send(fd_, &mine, sizeof(T), MSG_NOSIGNAL) != sizeof(T)) Fail("send");
    if (recv(fd_, &theirs, sizeof(T), MSG_WAITALL) != sizeof(T)) Fail("receive");
    return theirs;
  }

  // Both have come here, and it is true on both.
  bool Both(bool mine) { return Swap<char>(mine) && mine; }

 private:
  static void Fail(const char* what) {
    printf("the other host: %s failed\n", what);
    exit(1);
  }
  int fd_{-1};
};

using Pairs = std::vector<std::pair<int, int>>;  // of GPUs; {g, g} is within one GPU

// Boxes that this process's GPUs can reach.
struct Memory {
  std::vector<Box*> own;                // by GPU, null if it takes no part
  std::vector<std::vector<Box*>> away;  // the other host's GPU, as mapped for one of this host
};

constexpr size_t kBytes = 2 * kBoxes * sizeof(Box);  // the second half for a GPU's second block

// Uncached, so that a poll reads memory.
Memory OneHost(int gpus, const Pairs& pairs) {
  for (auto [a, b] : pairs) {
    if (a == b) continue;
    HC(hipSetDevice(a));
    HC(hipDeviceEnablePeerAccess(b, 0));
    HC(hipSetDevice(b));
    HC(hipDeviceEnablePeerAccess(a, 0));
  }
  Memory m;
  m.own.resize(gpus);
  for (auto [a, b] : pairs) {
    if (a != b) continue;
    HC(hipSetDevice(a));
    HC(hipExtMallocWithFlags(reinterpret_cast<void**>(&m.own[a]), kBytes, hipDeviceMallocUncached));
  }
  return m;
}

#if defined(HIP_FABRIC_API) || HIP_VERSION >= 71400000
Box* Map(hipMemGenericAllocationHandle_t handle, size_t bytes, int first, int last) {
  void* va = nullptr;
  HC(hipMemAddressReserve(&va, bytes, 0, nullptr, 0));
  HC(hipMemMap(va, bytes, 0, handle, 0));
  for (int g = first; g <= last; ++g) {
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = g;
    access.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess(va, bytes, &access, 1);
    if (e != hipSuccess) {
      printf("GPU%d got no access: %s. For the other host's memory see both kernel logs\n", g,
             hipGetErrorString(e));
      exit(1);
    }
  }
  return static_cast<Box*>(va);
}

struct Export {
  hipMemFabricHandle_t handle;
  uint64_t bytes;
};

// Peer access ends at the host. Another host's memory comes as a fabric handle, and an import
// belongs to the GPU that is current, so every GPU imports for itself.
Memory TwoHosts(int gpus, Link& link) {
  Memory m;
  std::vector<Export> theirs;
  for (int g = 0; g < gpus; ++g) {
    int fabric = 0;
    HC(hipDeviceGetAttribute(&fabric, hipDeviceAttributeHandleTypeFabricSupported, g));
    if (!link.Both(fabric)) {
      printf("GPU%d of one of the hosts has no fabric handles\n", g);
      exit(1);
    }
    HC(hipSetDevice(g));
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypeUncached;
    prop.requestedHandleTypes = hipMemHandleTypeFabric;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = g;
    size_t unit = 0;
    HC(hipMemGetAllocationGranularity(&unit, &prop, hipMemAllocationGranularityRecommended));
    Export mine;
    mine.bytes = (kBytes + unit - 1) / unit * unit;
    hipMemGenericAllocationHandle_t handle;
    HC(hipMemCreate(&handle, mine.bytes, &prop, 0));
    m.own.push_back(Map(handle, mine.bytes, 0, gpus - 1));
    HC(hipMemExportToShareableHandle(&mine.handle, handle, hipMemHandleTypeFabric, 0));
    theirs.push_back(link.Swap(mine));
  }
  for (int g = 0; g < gpus; ++g) {
    HC(hipSetDevice(g));
    m.away.emplace_back();
    for (Export& their : theirs) {
      hipMemGenericAllocationHandle_t handle;
      HC(hipMemImportFromShareableHandle(&handle, &their.handle, hipMemHandleTypeFabric));
      m.away[g].push_back(Map(handle, their.bytes, g, g));
    }
  }
  return m;
}
#else
Memory TwoHosts(int, Link&) {
  printf("this ROCm has no fabric handles\n");
  exit(1);
}
#endif

double Median(std::vector<double> v) {
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// ns by pair of GPUs, one per round.
using Results = std::map<std::pair<int, int>, std::vector<double>>;

class Bench {
 public:
  explicit Bench(Memory memory)
      : memory_(std::move(memory)),
        took_(memory_.own.size()),
        outcome_(memory_.own.size()),
        ns_per_tick_(memory_.own.size()),
        tdm_(memory_.own.size()) {
    for (size_t g = 0; g < memory_.own.size(); ++g) {
      if (!memory_.own[g]) continue;
      HC(hipSetDevice(g));
      HC(hipMalloc(&took_[g], sizeof(Ticks) * (kExchanges + 1)));
      HC(hipMalloc(&outcome_[g], 2 * sizeof(int)));
      ns_per_tick_[g] = NsPerTick(took_[g]);
      hipDeviceProp_t prop;
      HC(hipGetDeviceProperties(&prop, g));
      tdm_[g] = strncmp(prop.gcnArchName, "gfx1250", 7) == 0;
    }
  }

  bool Runs(int mode, int gpu) const { return tdm_[gpu] || !kModes[mode].tdm; }
  bool AllRun(int mode) const {
    for (size_t g = 0; g < tdm_.size(); ++g) {
      if (!Runs(mode, g)) return false;
    }
    return true;
  }

  // Both sides on this host; a == b: as two blocks.
  void Here(int mode, int a, int b, int round, Results* results) {
    Reset(a);
    Outcome outcome = kGaveUp;
    if (a == b) {
      if (Start(mode, 0, a, memory_.own[a], memory_.own[a] + kBoxes, 2)) {
        outcome = Finish(mode, a, 2);
      }
    } else {
      Reset(b);
      if (Start(mode, 1, b, memory_.own[b], memory_.own[a], 1) &&
          Start(mode, 0, a, memory_.own[a], memory_.own[b], 1)) {
        outcome = std::min(Finish(mode, a, 1), Finish(mode, b, 1));
      }
    }
    Record(outcome, mode, a, b, "", round, results);
  }

  // One side on this host: GPU a of the listening one, which starts, or GPU b of the other.
  void Across(int mode, int a, int b, Link& link, bool starts, int round, Results* results) {
    const int gpu = starts ? a : b;
    Reset(gpu);
    link.Both(true);
    Outcome outcome = kGaveUp;
    if (Start(mode, starts ? 0 : 1, gpu, memory_.own[gpu], memory_.away[gpu][starts ? b : a], 1)) {
      outcome = Finish(mode, gpu, 1);
    }
    // Neither may leave while the other can still store to its memory, not even after a failure.
    outcome = std::min(link.Swap(outcome), outcome);
    if (outcome == kGaveUp) exit(1);
    if (starts) Record(outcome, mode, a, b, "the other host's ", round, results);
  }

 private:
  // GPU a has the times. A torn run is no result, and neither is the warm-up.
  void Record(Outcome outcome, int mode, int a, int b, const char* whose, int round,
              Results* results) {
    if (outcome == kGaveUp) exit(1);
    if (outcome == kTorn) {
      const std::string when = round == kWarming ? "warm-up" : "round " + std::to_string(round + 1);
      printf("# TORN, left out: %s, GPU%d and %sGPU%d, %s: a flag came before all of its data\n",
             kModes[mode].name, a, whose, b, when.c_str());
    } else if (round != kWarming) {
      results[mode][{a, b}].push_back(Half(a));
    }
  }

  template <typename K, typename... Args>
  static bool Launch(K kernel, int blocks, int threads, Args... args) {
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(threads), 0, 0, args...);
    return OK(hipGetLastError());
  }

  // Of the current GPU's constant clock, against the host: its rate attribute can be 0.
  static double NsPerTick(Ticks* took) {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    for (Ticks ticks : {1000, 10000000}) {  // the first one loads the code
      start = Clock::now();
      if (!Launch(SpinKernel, 1, 1, took, ticks)) exit(1);
      HC(hipDeviceSynchronize());
    }
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    Ticks ticks = 0;
    HC(hipMemcpy(&ticks, took, sizeof(ticks), hipMemcpyDeviceToHost));
    return ns / ticks;
  }

  void Reset(int gpu) {
    static const std::vector<char> zeros(kBytes);
    HC(hipSetDevice(gpu));
    HC(hipMemcpy(memory_.own[gpu], zeros.data(), kBytes, hipMemcpyHostToDevice));
    HC(hipMemset(outcome_[gpu], kGaveUp, 2 * sizeof(int)));
    HC(hipDeviceSynchronize());
  }

  bool Start(int mode, int side, int gpu, Box* mine, Box* peer, int blocks) {
    return OK(hipSetDevice(gpu)) &&
           Launch(ExchangeKernel, blocks, kModes[mode].threads, kModes[mode], side, mine, peer,
                  took_[gpu], outcome_[gpu]);
  }

  Outcome Finish(int mode, int gpu, int blocks) {
    int outcome[2];
    if (!OK(hipSetDevice(gpu)) || !OK(hipDeviceSynchronize()) ||
        !OK(hipMemcpy(outcome, outcome_[gpu], sizeof(outcome), hipMemcpyDeviceToHost))) {
      return kGaveUp;
    }
    const int worst = blocks == 1 ? outcome[0] : std::min(outcome[0], outcome[1]);
    if (worst == kGaveUp) {
      printf("%s: a message to GPU%d did not arrive\n", kModes[mode].name, gpu);
    }
    return static_cast<Outcome>(worst);
  }

  double Half(int gpu) {
    std::vector<Ticks> took(kExchanges + 1);
    HC(hipSetDevice(gpu));
    HC(hipMemcpy(took.data(), took_[gpu], took.size() * sizeof(Ticks), hipMemcpyDeviceToHost));
    std::vector<double> half;
    for (int i = kSkipped + 1; i <= kExchanges; ++i)
      half.push_back(took[i] * ns_per_tick_[gpu] / 2);
    return Median(half);
  }

  Memory memory_;
  std::vector<Ticks*> took_;
  std::vector<int*> outcome_;
  std::vector<double> ns_per_tick_;
  std::vector<bool> tdm_;
};

// Median over the pairs, and the range.
void PrintCell(const Results& results) {
  std::vector<double> v;
  for (auto& [pair, rounds] : results) v.push_back(Median(rounds));
  if (v.empty()) {
    printf("%22s", "-");
  } else if (v.size() == 1) {
    printf("%22.0f", v[0]);
  } else {
    const auto [least, most] = std::minmax_element(v.begin(), v.end());
    char text[64];
    snprintf(text, sizeof(text), "%.0f (%.0f-%.0f)", Median(v), *least, *most);
    printf("%22s", text);
  }
}

void PrintPairs(const char* title, const Results& results, int gpus, bool symmetric) {
  printf("\n# %s: %s, by pair\n%6s", kModes[0].name, title, "");
  for (int b = 0; b < gpus; ++b) printf("%7d", b);
  for (int a = 0; a < gpus; ++a) {
    printf("\n%6d", a);
    for (int b = 0; b < gpus; ++b) {
      auto it = results.find(symmetric && a > b ? std::make_pair(b, a) : std::make_pair(a, b));
      if (it == results.end()) {
        printf("%7s", "-");
      } else {
        printf("%7.0f", Median(it->second));
      }
    }
  }
  printf("\n");
}

bool Parse(const std::string& text, int least, int most, int* value) {
  const char* end = text.data() + text.size();
  const auto [rest, error] = std::from_chars(text.data(), end, *value);
  return error == std::errc() && rest == end && *value >= least && *value <= most;
}

int Usage() {
  printf(
      "usage: ualoe_oneway [gpu gpu]\n"
      "       ualoe_oneway listen [-port=N]\n"
      "       ualoe_oneway connect <ip> [-port=N]\n");
  return 1;
}

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  int port = 55553;
  if (!args.empty() && args.back().rfind("-port=", 0) == 0) {
    if (!Parse(args.back().substr(6), 1, 65535, &port)) return Usage();
    args.pop_back();
  }
  const bool listens = args.size() == 1 && args[0] == "listen";
  const bool connects = args.size() == 2 && args[0] == "connect";
  if (!listens && !connects && !args.empty() && args.size() != 2) return Usage();

  int gpus = 0;
  HC(hipGetDeviceCount(&gpus));
  Pairs pairs;  // on this host
  auto add = [&](int a, int b) {
    int ab = 0, ba = 0;
    if (hipDeviceCanAccessPeer(&ab, a, b) != hipSuccess || !ab) return;
    if (hipDeviceCanAccessPeer(&ba, b, a) != hipSuccess || !ba) return;
    pairs.push_back({a, b});
  };
  if (args.size() == 2 && !connects) {
    int a = 0, b = 0;
    if (!Parse(args[0], 0, gpus - 1, &a) || !Parse(args[1], 0, gpus - 1, &b) || a == b) {
      return Usage();
    }
    pairs = {{a, a}, {b, b}};
    add(a, b);
  } else {
    for (int g = 0; g < gpus; ++g) pairs.push_back({g, g});
    for (int a = 0; a < gpus; ++a) {
      for (int b = a + 1; b < gpus; ++b) add(a, b);
    }
  }

  Link* link = listens || connects ? new Link(connects ? args[1].c_str() : nullptr, port) : nullptr;
  if (link && link->Swap(gpus) != gpus) {
    printf("the hosts have different numbers of GPUs\n");
    return 1;
  }
  if (!link &&
      std::all_of(pairs.begin(), pairs.end(), [](auto p) { return p.first == p.second; })) {
    printf("no two GPUs with peer access\n");
    return 1;
  }
  Bench bench(link ? TwoHosts(gpus, *link) : OneHost(gpus, pairs));

  Results one[kNumModes], two[kNumModes], across[kNumModes];
  bool ran[kNumModes]{};
  auto run = [&](int round) {
    for (int m = 0; m < kNumModes; ++m) {
      for (auto [a, b] : pairs) {
        if (connects || !bench.Runs(m, a) || !bench.Runs(m, b)) continue;
        bench.Here(m, a, b, round, a == b ? one : two);
        ran[m] = true;
      }
      if (!link || !link->Both(bench.AllRun(m))) continue;
      for (int a = 0; a < gpus; ++a) {
        for (int b = 0; b < gpus; ++b) {
          bench.Across(m, a, b, *link, listens, round, across);
        }
      }
    }
  };
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  auto cold = [&] { return std::chrono::duration<double>(Clock::now() - start).count() < kWarmUp; };
  while (link ? link->Both(cold()) : cold()) run(kWarming);
  for (int i = 0; i < kRounds; ++i) run(i);
  if (connects) return 0;

  printf(
      "# one way in ns, medians of up to %d valid rounds of %d exchanges; with several pairs: the "
      "median pair (least-most)\n",
      kRounds, kExchanges - kSkipped);
  printf("%-32s%22s%22s", "", "one GPU", "two GPUs");
  if (link) printf("%22s", "two hosts");
  printf("\n");
  for (int m = 0; m < kNumModes; ++m) {
    if (!ran[m]) continue;
    printf("%-32s", kModes[m].name);
    PrintCell(one[m]);
    PrintCell(two[m]);
    if (link) PrintCell(across[m]);
    printf("\n");
  }
  if (two[0].size() > 1) PrintPairs("two GPUs", two[0], gpus, true);
  if (link) PrintPairs("this host's GPUs by row, the other's by column", across[0], gpus, false);
  return 0;
}
