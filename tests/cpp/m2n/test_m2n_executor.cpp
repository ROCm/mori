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

// The M2N executor on one node's GPUs, one process per GPU (the CCO test
// harness): sources on ranks [0, 4) and destinations on [4, 8) unless a case says
// otherwise. Every case fills the source tiles from the descriptors, reshards,
// and compares every destination byte with the tile its descriptor defines, under
// several chunk/slot/channel configurations. The large cases also report rates.
// The prepared cases go through Prepare, Bind and Execute instead of Reshard: one
// binding executed again on refilled sources, executions interleaved with Reshard
// calls, two bindings alternating on two streams, several bindings back to back.
//   test_m2n_executor [nranks]        fork mode on this node (8 ranks)

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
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

using Set = std::vector<planner::ReshardEntry>;

__global__ void GpuViewKernel(const uint8_t* src, uint8_t* host, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    host[i] = src[i];
  }
}

// The bytes as a kernel on this GPU reads them (through its caches), as opposed to
// hipMemcpy's copy engine, which reads memory.
std::vector<uint8_t> GpuView(const void* dev, size_t n) {
  uint8_t* host = nullptr;
  HIP_CHECK(hipHostMalloc(&host, n, hipHostMallocMapped | hipHostMallocCoherent));
  hipLaunchKernelGGL(GpuViewKernel, dim3(256), dim3(256), 0, 0, static_cast<const uint8_t*>(dev),
                     host, n);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<uint8_t> out(host, host + n);
  HIP_CHECK(hipHostFree(host));
  return out;
}

size_t CountDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i] != b[i];
  return n;
}

// How a prepared case runs (RunPrepared).
enum Prepared {
  kNotPrepared = 0,
  kExecuteRepeat,  // one binding executed `repeats` times, its sources refilled in between
  kInterleaved,    // each repeat: the binding executed, then a Reshard of the set on other tiles
  kTwoStreams,     // two bindings alternating on two streams, `repeats` executions each
  kBindingsBurst,  // `repeats` bindings on their own tiles, executed back to back
};

struct Case {
  std::string name;
  Set set;
  int repeats = 1;
  bool grouped = false;
  bool large = false;  // only under 1 MiB chunks; timed
  bool burst = false;  // the repeats go back to back, each on its own tiles, checked at the end
  int prepared = kNotPrepared;
};

Case PreparedCase(std::string name, Set set, int repeats, int mode, bool grouped = true,
                  bool large = false) {
  Case c{std::move(name), std::move(set), repeats, grouped, large};
  c.prepared = mode;
  return c;
}

std::vector<Case> Cases() {
  std::vector<Case> c;
  c.push_back({"S0/4 -> S1/4 [256,256] bf16",
               {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}}});
  c.push_back({"reverse: S1/4 on 4-7 -> S0/4 on 0-3",
               {{Layout({256, 64}, 2, {4}, 4, {1}), Layout({64, 256}, 2, {4}, 0, {0})}}});
  c.push_back(
      {"[DP2,TP2] S0 -> [DP2,TP2] S1 (replicas choose owners)",
       {{Layout({512, 1024}, 2, {2, 2}, 0, {R, 0}), Layout({1024, 512}, 2, {2, 2}, 4, {R, 1})}}});
  c.push_back({"replicated x4 -> S0/4",
               {{Layout({256, 64}, 2, {4}, 0, {R}), Layout({64, 64}, 2, {4}, 4, {0})}}});
  c.push_back(
      {"2 -> 6 uneven", {{Layout({64, 96}, 2, {2}, 0, {0}), Layout({128, 16}, 2, {6}, 2, {1})}}});
  c.push_back({"1-byte elements, 3-byte runs",
               {{Layout({10, 3}, 1, {2}, 0, {1}), Layout({5, 6}, 1, {2}, 4, {0})}}});
  c.push_back({"3-D, two outer levels",
               {{Layout({4, 6, 8}, 2, {2, 2}, 0, {0, 2}), Layout({8, 3, 16}, 2, {2}, 4, {1})}}});
  c.push_back({"S0/4 -> S0/2, ranks 6-7 idle",
               {{Layout({256, 512}, 2, {4}, 0, {0}), Layout({512, 512}, 2, {2}, 4, {0})}}});
  Case g{"group of 48 model-like tensors", {}, 1, true};
  for (uint32_t eb : {2u, 4u}) {
    for (uint64_t rows : {4096ull, 1024ull, 512ull, 3072ull, 256ull, 2048ull, 8ull, 24ull}) {
      g.set.push_back(
          {Layout({rows / 2, 64}, eb, {2, 2}, 0, {R, 0}), Layout({rows, 16}, eb, {4}, 4, {1})});
      g.set.push_back(
          {Layout({rows, 16}, eb, {4}, 0, {1}), Layout({rows / 2, 64}, eb, {2, 2}, 4, {R, 0})});
      g.set.push_back(
          {Layout({rows / 4, 128}, eb, {4}, 0, {0}), Layout({rows / 4, 128}, eb, {4}, 4, {0})});
    }
  }
  c.push_back(g);
  // Grouped sets back to back, on new tiles every call: a set's later calls reuse its
  // plan, first as the previous group's set, then (after another set) from the cache.
  Case small{
      "group of 4, back to back x3 (tables in the kernel arguments)", {}, 3, true, false, true};
  for (int i = 0; i < 4; ++i) {
    small.set.push_back(
        {Layout({16ull << i, 64}, 2, {4}, 0, {0}), Layout({64ull << i, 16}, 2, {4}, 4, {1})});
  }
  c.push_back(small);
  Case big = g;
  big.name = "group of 48 model-like tensors, back to back x3";
  big.repeats = 3;
  big.burst = true;
  c.push_back(big);
  small.name = "group of 4 again, back to back x3 (its plan found by key)";
  c.push_back(small);
  c.push_back({"repeated x6 (counters carry across calls)",
               {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}},
               6});
  c.push_back({"back to back x20 (table slots reused while uploads may be pending)",
               {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}},
               20,
               false,
               false,
               true});
  c.push_back({"large: [8192,8192] bf16 S0/4 -> S1/4 (4 KiB runs)",
               {{Layout({2048, 8192}, 2, {4}, 0, {0}), Layout({8192, 2048}, 2, {4}, 4, {1})}},
               1,
               false,
               true});
  c.push_back({"large: [16384,4096] bf16 S0/4 -> S0/4 (one 32 MiB run per pair)",
               {{Layout({4096, 4096}, 2, {4}, 0, {0}), Layout({4096, 4096}, 2, {4}, 4, {0})}},
               1,
               false,
               true});
  const Set one = {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}};
  c.push_back(PreparedCase("prepared: group of 48, one binding executed x3 (sources refilled)",
                           g.set, 3, kExecuteRepeat));
  c.push_back(PreparedCase(
      "prepared: [DP2,TP2] S0 -> [DP2,TP2] S1 executed x2",
      {{Layout({512, 1024}, 2, {2, 2}, 0, {R, 0}), Layout({1024, 512}, 2, {2, 2}, 4, {R, 1})}}, 2,
      kExecuteRepeat, false));
  c.push_back(PreparedCase("prepared: S0/4 -> S1/4, interleaved with ungrouped Reshard x3", one, 3,
                           kInterleaved, false));
  c.push_back(PreparedCase("prepared: group of 48, interleaved with the same set grouped x2", g.set,
                           2, kInterleaved));
  c.push_back(PreparedCase("prepared: group of 4, two bindings alternating on two streams x6",
                           small.set, 6, kTwoStreams));
  c.push_back(
      PreparedCase("prepared: group of 48, 3 bindings back to back", g.set, 3, kBindingsBurst));
  c.push_back(
      PreparedCase("prepared large: [8192,8192] bf16 S0/4 -> S1/4 executed x2",
                   {{Layout({2048, 8192}, 2, {4}, 0, {0}), Layout({8192, 2048}, 2, {4}, 4, {1})}},
                   2, kExecuteRepeat, false, true));
  return c;
}

// Two nodes of 8 ranks: ranks 0-7 on one, 8-15 on the other. Pairs across them go
// through the NIC (GDA); pairs within a node keep the configuration's transport.
std::vector<Case> Cases16() {
  std::vector<Case> c;
  c.push_back({"across nodes: S0/8 on 0-7 -> S1/8 on 8-15 [512,512] bf16",
               {{Layout({64, 512}, 2, {8}, 0, {0}), Layout({512, 64}, 2, {8}, 8, {1})}}});
  c.push_back({"across nodes, reverse: S1/8 on 8-15 -> S0/8 on 0-7",
               {{Layout({512, 64}, 2, {8}, 8, {1}), Layout({64, 512}, 2, {8}, 0, {0})}}});
  c.push_back({"across nodes, one peer each: S0/8 on 0-7 -> S0/8 on 8-15 fp32",
               {{Layout({64, 256}, 4, {8}, 0, {0}), Layout({64, 256}, 4, {8}, 8, {0})}}});
  c.push_back({"both kinds in one call: S0/6 on 0-5 -> S1/10 on 6-15 [240,320] bf16",
               {{Layout({40, 320}, 2, {6}, 0, {0}), Layout({240, 32}, 2, {10}, 6, {1})}}});
  c.push_back({"replicas across nodes: [DP2,TP4] (R, S1) on 8-15 -> S0/8 on 0-7 fp32",
               {{Layout({256, 64}, 4, {2, 4}, 8, {R, 1}), Layout({32, 256}, 4, {8}, 0, {0})}}});
  c.push_back({"3-D across nodes, two outer levels",
               {{Layout({4, 6, 8}, 2, {2, 2}, 0, {0, 2}), Layout({8, 3, 16}, 2, {2}, 12, {1})}}});
  Case g{"group of 16 across nodes, both directions, two widths", {}, 1, true};
  for (uint32_t eb : {2u, 4u}) {
    for (uint64_t rows : {1024ull, 64ull, 8ull, 512ull}) {
      g.set.push_back(
          {Layout({rows / 8, 128}, eb, {8}, 0, {0}), Layout({rows, 16}, eb, {8}, 8, {1})});
      g.set.push_back(
          {Layout({rows, 16}, eb, {8}, 8, {1}), Layout({rows / 8, 128}, eb, {8}, 0, {0})});
    }
  }
  c.push_back(g);
  c.push_back({"across nodes, back to back x12",
               {{Layout({64, 512}, 2, {8}, 0, {0}), Layout({512, 64}, 2, {8}, 8, {1})}},
               12,
               false,
               false,
               true});
  Case small{"group of 4 across nodes, back to back x3", {}, 3, true, false, true};
  for (int k = 0; k < 4; ++k) {
    small.set.push_back(
        {Layout({8ull << k, 64}, 2, {8}, 0, {0}), Layout({64ull << k, 8}, 2, {8}, 8, {1})});
  }
  c.push_back(small);
  c.push_back({"large across nodes: [8192,8192] bf16 S0/8 on 0-7 -> S1/8 on 8-15",
               {{Layout({1024, 8192}, 2, {8}, 0, {0}), Layout({8192, 1024}, 2, {8}, 8, {1})}},
               1,
               false,
               true});
  c.push_back({"large across nodes: [16384,4096] bf16 S0/8 -> S0/8 (one 16 MiB run per pair)",
               {{Layout({2048, 4096}, 2, {8}, 0, {0}), Layout({2048, 4096}, 2, {8}, 8, {0})}},
               1,
               false,
               true});
  c.push_back(PreparedCase("prepared across nodes: group of 16, one binding executed x3", g.set, 3,
                           kExecuteRepeat));
  c.push_back(PreparedCase("prepared across nodes, interleaved with ungrouped Reshard x3",
                           {{Layout({64, 512}, 2, {8}, 0, {0}), Layout({512, 64}, 2, {8}, 8, {1})}},
                           3, kInterleaved, false));
  c.push_back(PreparedCase("prepared across nodes: group of 4, two bindings on two streams x4",
                           small.set, 4, kTwoStreams));
  return c;
}

const char* Name(Result r) {
  switch (r) {
    case Result::kSuccess:
      return "success";
    case Result::kInvalidArgument:
      return "invalid argument";
    case Result::kInvalidUsage:
      return "invalid usage";
    case Result::kUnsupported:
      return "unsupported";
    case Result::kSystemError:
      return "system error";
    case Result::kInternalError:
      return "internal error";
    case Result::kRemoteError:
      return "remote error";
  }
  return "?";
}

// One reshard of every entry (grouped or one call each) on `stream`.
bool Submit(Communicator& m2n, const Case& c, const std::vector<void*>& srcs,
            const std::vector<void*>& dsts, hipStream_t stream, int rank) {
  if (c.grouped) GroupStart();
  for (size_t e = 0; e < c.set.size(); ++e) {
    Result r = m2n.Reshard({c.set[e].src, srcs[e]}, {c.set[e].dst, dsts[e]}, stream);
    if (r != Result::kSuccess) {
      printf("[rank %d]   %s: Reshard(entry %zu) -> %s: %s\n", rank, c.name.c_str(), e, Name(r),
             LastError());
      if (c.grouped) GroupAbort();
      return false;
    }
  }
  if (c.grouped) {
    Result r = GroupEnd();
    if (r != Result::kSuccess) {
      printf("[rank %d]   %s: GroupEnd -> %s: %s\n", rank, c.name.c_str(), Name(r), LastError());
      return false;
    }
  }
  return true;
}

// The repeats submitted back to back, each on its own tiles, with one synchronization at the
// end: the host runs ahead of the device and refills its table slots as soon as their uploads
// have passed.
bool RunBurst(Communicator& m2n, const Case& c, int rank, hipStream_t stream, uint64_t seedBase) {
  const size_t n = c.set.size();
  std::vector<std::vector<void*>> srcs(c.repeats, std::vector<void*>(n, nullptr));
  std::vector<std::vector<void*>> dsts(c.repeats, std::vector<void*>(n, nullptr));
  for (int rep = 0; rep < c.repeats; ++rep) {
    for (size_t ent = 0; ent < n; ++ent) {
      if (InMesh(c.set[ent].src, rank)) {
        const std::vector<uint8_t> tile =
            RawTile(uint32_t(ent), c.set[ent].src, rank, seedBase + rep);
        HIP_CHECK(hipMalloc(&srcs[rep][ent], tile.size()));
        HIP_CHECK(hipMemcpy(srcs[rep][ent], tile.data(), tile.size(), hipMemcpyHostToDevice));
      }
      if (InMesh(c.set[ent].dst, rank)) {
        HIP_CHECK(hipMalloc(&dsts[rep][ent], TileBytes(c.set[ent].dst)));
        HIP_CHECK(hipMemset(dsts[rep][ent], 0xCD, TileBytes(c.set[ent].dst)));
      }
    }
  }
  HIP_CHECK(hipDeviceSynchronize());
  bool ok = true;
  for (int rep = 0; rep < c.repeats && ok; ++rep)
    ok = Submit(m2n, c, srcs[rep], dsts[rep], stream, rank);
  HIP_CHECK(hipStreamSynchronize(stream));
  if (m2n.Check() != Result::kSuccess) {
    printf("[rank %d]   %s: %s\n", rank, c.name.c_str(), LastError());
    ok = false;
  }
  for (int rep = 0; rep < c.repeats; ++rep) {
    for (size_t ent = 0; ent < n; ++ent) {
      if (!dsts[rep][ent]) continue;
      const std::vector<uint8_t> want =
          RawTile(uint32_t(ent), c.set[ent].dst, rank, seedBase + rep);
      std::vector<uint8_t> got(want.size());
      HIP_CHECK(hipMemcpy(got.data(), dsts[rep][ent], got.size(), hipMemcpyDeviceToHost));
      const size_t bad = CountDiff(got, want);
      if (bad) {
        printf("[rank %d]   %s: call %d entry %zu: %zu of %zu destination bytes differ\n", rank,
               c.name.c_str(), rep, ent, bad, got.size());
        ok = false;
      }
    }
  }
  for (int rep = 0; rep < c.repeats; ++rep) {
    for (void* p : srcs[rep]) {
      if (p) HIP_CHECK(hipFree(p));
    }
    for (void* p : dsts[rep]) {
      if (p) HIP_CHECK(hipFree(p));
    }
  }
  return ok;
}

// This rank's tiles of every entry: sources filled for `seed`, destinations poisoned.
struct Tiles {
  std::vector<void*> src, dst;
};

void FillTiles(const Set& set, int rank, uint64_t seed, Tiles* t) {
  for (size_t ent = 0; ent < set.size(); ++ent) {
    if (t->src[ent]) {
      const std::vector<uint8_t> tile = RawTile(uint32_t(ent), set[ent].src, rank, seed);
      HIP_CHECK(hipMemcpy(t->src[ent], tile.data(), tile.size(), hipMemcpyHostToDevice));
    }
    if (t->dst[ent]) HIP_CHECK(hipMemset(t->dst[ent], 0xCD, TileBytes(set[ent].dst)));
  }
  HIP_CHECK(hipDeviceSynchronize());
}

Tiles MakeTiles(const Set& set, int rank, uint64_t seed) {
  Tiles t{std::vector<void*>(set.size(), nullptr), std::vector<void*>(set.size(), nullptr)};
  for (size_t ent = 0; ent < set.size(); ++ent) {
    if (InMesh(set[ent].src, rank)) HIP_CHECK(hipMalloc(&t.src[ent], TileBytes(set[ent].src)));
    if (InMesh(set[ent].dst, rank)) HIP_CHECK(hipMalloc(&t.dst[ent], TileBytes(set[ent].dst)));
  }
  FillTiles(set, rank, seed, &t);
  return t;
}

void FreeTiles(Tiles* t) {
  for (auto* v : {&t->src, &t->dst}) {
    for (void*& p : *v) {
      if (p) HIP_CHECK(hipFree(p));
      p = nullptr;
    }
  }
}

// Every destination tile against the one its descriptor defines for `seed`.
bool VerifyTiles(const Case& c, const Tiles& t, int rank, uint64_t seed, const std::string& what) {
  bool ok = true;
  for (size_t ent = 0; ent < c.set.size(); ++ent) {
    if (!t.dst[ent]) continue;
    const std::vector<uint8_t> want = RawTile(uint32_t(ent), c.set[ent].dst, rank, seed);
    std::vector<uint8_t> got(want.size());
    HIP_CHECK(hipMemcpy(got.data(), t.dst[ent], got.size(), hipMemcpyDeviceToHost));
    const size_t bad = CountDiff(got, want);
    if (bad) {
      printf("[rank %d]   %s: %s: entry %zu: %zu of %zu destination bytes differ\n", rank,
             c.name.c_str(), what.c_str(), ent, bad, got.size());
      ok = false;
    }
  }
  return ok;
}

bool Checked(Communicator& m2n, const Case& c, int rank) {
  const Result r = m2n.Check();
  if (r == Result::kSuccess) return true;
  printf("[rank %d]   %s: %s: %s\n", rank, c.name.c_str(), Name(r), LastError());
  return false;
}

bool Bound(Communicator& m2n, const std::shared_ptr<const Plan>& plan, const Tiles& t, Binding** b,
           const Case& c, int rank) {
  const std::vector<const void*> srcs(t.src.begin(), t.src.end());
  const Result r = m2n.Bind(plan, srcs, t.dst, b);
  if (r == Result::kSuccess) return true;
  printf("[rank %d]   %s: Bind -> %s: %s\n", rank, c.name.c_str(), Name(r), LastError());
  return false;
}

bool Executed(Communicator& m2n, Binding* b, hipStream_t stream, const Case& c, int rank) {
  const Result r = m2n.Execute(b, stream);
  if (r == Result::kSuccess) return true;
  printf("[rank %d]   %s: Execute -> %s: %s\n", rank, c.name.c_str(), Name(r), LastError());
  return false;
}

bool Submit(Communicator& m2n, const Case& c, const std::vector<void*>& srcs,
            const std::vector<void*>& dsts, hipStream_t stream, int rank);

// The prepared modes (enum Prepared). Every rank takes the same path, failed or not, as
// far as its calls go: a failed call is fail-stop for the communicator anyway.
bool RunPrepared(Communicator& m2n, ccoComm* comm, const Case& c, int rank, hipStream_t stream,
                 hipStream_t stream2, uint64_t seedBase) {
  std::shared_ptr<const Plan> plan;
  if (const Result r = m2n.Prepare(c.set, &plan); r != Result::kSuccess) {
    printf("[rank %d]   %s: Prepare -> %s: %s\n", rank, c.name.c_str(), Name(r), LastError());
    return false;
  }
  bool ok = true;
  std::vector<Tiles> tiles;
  std::vector<Binding*> bound;
  const int bindings =
      c.prepared == kBindingsBurst ? c.repeats : (c.prepared == kTwoStreams ? 2 : 1);
  for (int k = 0; k < bindings && ok; ++k) {
    tiles.push_back(MakeTiles(c.set, rank, seedBase + k));
    bound.push_back(nullptr);
    ok = Bound(m2n, plan, tiles.back(), &bound.back(), c, rank);
  }
  if (ok && c.prepared == kExecuteRepeat) {
    for (int rep = 0; rep < c.repeats && ok; ++rep) {
      if (rep) FillTiles(c.set, rank, seedBase + rep, &tiles[0]);
      ok = Executed(m2n, bound[0], stream, c, rank);
      HIP_CHECK(hipStreamSynchronize(stream));
      ok = Checked(m2n, c, rank) && ok;
      ok = ok && VerifyTiles(c, tiles[0], rank, seedBase + rep, "execution " + std::to_string(rep));
    }
    // Large: five executions timed from a barrier, as RunCase times Reshard.
    if (c.large) ccoBarrierAll(comm);
    if (ok && c.large) {
      hipEvent_t t0, t1;
      HIP_CHECK(hipEventCreate(&t0));
      HIP_CHECK(hipEventCreate(&t1));
      constexpr int kIters = 5;
      HIP_CHECK(hipEventRecord(t0, stream));
      for (int i = 0; i < kIters && ok; ++i) ok = Executed(m2n, bound[0], stream, c, rank);
      HIP_CHECK(hipEventRecord(t1, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      uint64_t moved = 0;
      for (size_t ent = 0; ent < c.set.size(); ++ent) {
        if (tiles[0].dst[ent]) moved += TileBytes(c.set[ent].dst);
      }
      if (ok && moved) {
        printf("[rank %d]   %s: %.3f ms per execution, %.1f GB/s into this rank\n", rank,
               c.name.c_str(), ms / kIters, moved * kIters / (ms * 1e6));
      }
      HIP_CHECK(hipEventDestroy(t0));
      HIP_CHECK(hipEventDestroy(t1));
      ok = Checked(m2n, c, rank) && ok;
    }
  } else if (ok && c.prepared == kInterleaved) {
    // The same set by Reshard, on other tiles: both paths advance the same counters.
    Tiles other = MakeTiles(c.set, rank, seedBase + 500);
    for (int rep = 0; rep < c.repeats && ok; ++rep) {
      if (rep) {
        FillTiles(c.set, rank, seedBase + rep, &tiles[0]);
        FillTiles(c.set, rank, seedBase + 500 + rep, &other);
      }
      ok = Executed(m2n, bound[0], stream, c, rank);
      ok = ok && Submit(m2n, c, other.src, other.dst, stream, rank);
      HIP_CHECK(hipStreamSynchronize(stream));
      ok = Checked(m2n, c, rank) && ok;
      ok = ok && VerifyTiles(c, tiles[0], rank, seedBase + rep, "execution " + std::to_string(rep));
      ok =
          ok && VerifyTiles(c, other, rank, seedBase + 500 + rep, "Reshard " + std::to_string(rep));
    }
    FreeTiles(&other);
  } else if (ok && c.prepared == kTwoStreams) {
    // No host synchronization between the executions: each waits for the previous one,
    // which ran on the other stream.
    for (int rep = 0; rep < c.repeats && ok; ++rep) {
      ok = Executed(m2n, bound[0], rep % 2 ? stream2 : stream, c, rank);
      ok = ok && Executed(m2n, bound[1], rep % 2 ? stream : stream2, c, rank);
    }
    // The previous call's stream destroyed before the next call, on another stream.
    hipStream_t gone;
    HIP_CHECK(hipStreamCreate(&gone));
    ok = ok && Executed(m2n, bound[0], gone, c, rank);
    HIP_CHECK(hipStreamDestroy(gone));
    ok = ok && Executed(m2n, bound[1], stream, c, rank);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipStreamSynchronize(stream2));
    ok = Checked(m2n, c, rank) && ok;
    ok = ok && VerifyTiles(c, tiles[0], rank, seedBase, "binding 0");
    ok = ok && VerifyTiles(c, tiles[1], rank, seedBase + 1, "binding 1");
  } else if (ok && c.prepared == kBindingsBurst) {
    for (int k = 0; k < bindings && ok; ++k) ok = Executed(m2n, bound[k], stream, c, rank);
    HIP_CHECK(hipStreamSynchronize(stream));
    ok = Checked(m2n, c, rank) && ok;
    for (int k = 0; k < bindings && ok; ++k) {
      ok = VerifyTiles(c, tiles[k], rank, seedBase + k, "binding " + std::to_string(k));
    }
  }
  for (Binding* b : bound) {
    if (b && m2n.Unbind(b) != Result::kSuccess) {
      printf("[rank %d]   %s: Unbind: %s\n", rank, c.name.c_str(), LastError());
      ok = false;
    }
  }
  for (Tiles& t : tiles) FreeTiles(&t);
  return ok;
}

// Misuse that every rank detects locally, before any traffic. `stale` carries a plan
// from the previous attach, which this communicator must refuse.
bool PreparedErrors(Communicator& m2n, int rank, hipStream_t stream,
                    std::shared_ptr<const Plan>* stale) {
  bool ok = true;
  const auto expect = [&](const char* what, Result got, Result want) {
    if (got == want) return;
    printf("[rank %d]   prepared misuse: %s -> %s (%s), expected %s\n", rank, what, Name(got),
           LastError(), Name(want));
    ok = false;
  };
  const Set set = {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}};
  const bool holds = rank < 8;  // ranks 0-3 send, 4-7 receive; 8-15 (two nodes) are idle
  std::shared_ptr<const Plan> plan;
  expect("Prepare of an empty set", m2n.Prepare({}, &plan), Result::kInvalidArgument);
  expect("Prepare", m2n.Prepare(set, &plan), Result::kSuccess);
  if (!plan) return false;
  Binding* b = nullptr;
  const Result none = m2n.Bind(plan, {nullptr}, {nullptr}, &b);
  expect("Bind without this rank's tiles", none,
         holds ? Result::kInvalidArgument : Result::kSuccess);
  if (none == Result::kSuccess) expect("Unbind", m2n.Unbind(b), Result::kSuccess);
  expect("Bind with tiles for 2 entries",
         m2n.Bind(plan, {nullptr, nullptr}, {nullptr, nullptr}, &b), Result::kInvalidArgument);
  int notBinding = 0;
  expect("Execute of a pointer that is no binding",
         m2n.Execute(reinterpret_cast<Binding*>(&notBinding), stream), Result::kInvalidArgument);
  Tiles t = MakeTiles(set, rank, 7);
  Binding* live = nullptr;
  expect("Bind", m2n.Bind(plan, std::vector<const void*>(t.src.begin(), t.src.end()), t.dst, &live),
         Result::kSuccess);
  GroupStart();
  expect("Execute inside a group", m2n.Execute(live, stream), Result::kInvalidUsage);
  expect("GroupEnd of an empty group", GroupEnd(), Result::kSuccess);
  expect("Unbind", m2n.Unbind(live), Result::kSuccess);
  expect("Unbind again", m2n.Unbind(live), Result::kInvalidArgument);
  FreeTiles(&t);
  if (*stale) {
    expect("Bind of a plan from an earlier attach", m2n.Bind(*stale, {nullptr}, {nullptr}, &b),
           Result::kInvalidArgument);
  }
  *stale = plan;
  return ok;
}

bool RunCase(Communicator& m2n, ccoComm* comm, const Case& c, int rank, hipStream_t stream,
             hipStream_t stream2, uint64_t seedBase) {
  if (c.prepared != kNotPrepared) return RunPrepared(m2n, comm, c, rank, stream, stream2, seedBase);
  if (c.burst) return RunBurst(m2n, c, rank, stream, seedBase);
  bool ok = true;
  for (int rep = 0; rep < c.repeats && ok; ++rep) {
    const uint64_t seed = seedBase + rep;
    std::vector<void*> srcs(c.set.size(), nullptr), dsts(c.set.size(), nullptr);
    for (size_t ent = 0; ent < c.set.size(); ++ent) {
      if (InMesh(c.set[ent].src, rank)) {
        const std::vector<uint8_t> tile = RawTile(uint32_t(ent), c.set[ent].src, rank, seed);
        HIP_CHECK(hipMalloc(&srcs[ent], tile.size()));
        HIP_CHECK(hipMemcpy(srcs[ent], tile.data(), tile.size(), hipMemcpyHostToDevice));
      }
      if (InMesh(c.set[ent].dst, rank)) {
        HIP_CHECK(hipMalloc(&dsts[ent], TileBytes(c.set[ent].dst)));
        HIP_CHECK(hipMemset(dsts[ent], 0xCD, TileBytes(c.set[ent].dst)));
      }
    }
    HIP_CHECK(hipDeviceSynchronize());
    ok = Submit(m2n, c, srcs, dsts, stream, rank);
    HIP_CHECK(hipStreamSynchronize(stream));
    const Result chk = m2n.Check();
    if (chk != Result::kSuccess) {
      printf("[rank %d]   %s: %s: %s\n", rank, c.name.c_str(), Name(chk), LastError());
      ok = false;
    }
    uint64_t bad = 0, checked = 0;
    for (size_t ent = 0; ent < c.set.size(); ++ent) {
      if (!dsts[ent]) continue;
      const std::vector<uint8_t> want = RawTile(uint32_t(ent), c.set[ent].dst, rank, seed);
      std::vector<uint8_t> got(want.size());
      HIP_CHECK(hipMemcpy(got.data(), dsts[ent], got.size(), hipMemcpyDeviceToHost));
      uint64_t badHere = 0;
      for (size_t i = 0; i < got.size(); ++i) badHere += got[i] != want[i];
      if (badHere) {
        // Per 4 KiB block: '.' all right, 'p' never written (still 0xCD), 'x' written wrong.
        std::string map;
        for (size_t b = 0; b < got.size() && map.size() < 128; b += 4096) {
          bool right = true, poison = true;
          for (size_t i = b; i < std::min(got.size(), b + 4096); ++i) {
            right = right && got[i] == want[i];
            poison = poison && got[i] == 0xCD;
          }
          map += right ? '.' : (poison ? 'p' : 'x');
        }
        printf("[rank %d]   entry %zu: %llu bad bytes; 4 KiB blocks: %s\n", rank, ent,
               (unsigned long long)badHere, map.c_str());
        printf(
            "[rank %d]   entry %zu: destination as a kernel reads it: %zu bad bytes (copy engine: "
            "%llu)\n",
            rank, ent, CountDiff(GpuView(dsts[ent], got.size()), want),
            (unsigned long long)badHere);
        // The first changed runs, and where their bytes belong: another entry's
        // expected tile on this rank (misrouted data), or nowhere found.
        int runs = 0;
        for (size_t i = 0; i < got.size() && runs < 3;) {
          if (got[i] == want[i]) {
            ++i;
            continue;
          }
          size_t j = i;
          while (j < got.size() &&
                 (got[j] != want[j] || (j + 1 < got.size() && got[j + 1] != want[j + 1])))
            ++j;
          std::string hexGot, hexWant;
          for (size_t k = i; k < std::min(j, i + 16); ++k) {
            char b[4];
            snprintf(b, sizeof(b), "%02x", got[k]);
            hexGot += b;
            snprintf(b, sizeof(b), "%02x", want[k]);
            hexWant += b;
          }
          std::string from = "not found in this rank's expected tiles";
          if (j - i >= 16) {
            for (size_t e2 = 0; e2 < c.set.size() && from[0] == 'n'; ++e2) {
              if (!InMesh(c.set[e2].dst, rank)) continue;
              const std::vector<uint8_t> w2 = RawTile(uint32_t(e2), c.set[e2].dst, rank, seed);
              for (size_t k = 0; k + 16 <= w2.size(); ++k) {
                if (std::equal(got.begin() + i, got.begin() + i + 16, w2.begin() + k)) {
                  from = "= entry " + std::to_string(e2) + " byte " + std::to_string(k);
                  break;
                }
              }
            }
          }
          printf("[rank %d]     bytes [%zu, %zu) (%zu B): got %s.. want %s.. %s\n", rank, i, j,
                 j - i, hexGot.c_str(), hexWant.c_str(), from.c_str());
          i = j;
          ++runs;
        }
      }
      bad += badHere;
      checked += got.size();
    }
    // Each source as this GPU's kernels see it (through its caches).
    for (size_t ent = 0; ent < c.set.size(); ++ent) {
      if (!srcs[ent] || c.large) continue;
      const std::vector<uint8_t> want = RawTile(uint32_t(ent), c.set[ent].src, rank, seed);
      const size_t diff = CountDiff(GpuView(srcs[ent], want.size()), want);
      if (diff) {
        printf(
            "[rank %d]   %s: SOURCE entry %zu as a kernel reads it: %zu bytes differ from what was "
            "copied in\n",
            rank, c.name.c_str(), ent, diff);
        ok = false;
      }
    }
    // The sources must come through untouched: a reshard only reads them.
    for (size_t ent = 0; ent < c.set.size(); ++ent) {
      if (!srcs[ent]) continue;
      const std::vector<uint8_t> want = RawTile(uint32_t(ent), c.set[ent].src, rank, seed);
      std::vector<uint8_t> got(want.size());
      HIP_CHECK(hipMemcpy(got.data(), srcs[ent], got.size(), hipMemcpyDeviceToHost));
      size_t changed = 0, first = got.size(), last = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
          ++changed;
          first = std::min(first, i);
          last = i;
        }
      }
      if (changed) {
        printf(
            "[rank %d]   %s: SOURCE entry %zu changed: %zu bytes in [%zu, %zu], first got %02x "
            "want %02x\n",
            rank, c.name.c_str(), ent, changed, first, last + 1, got[first], want[first]);
        ok = false;
      }
    }
    if (bad) {
      printf("[rank %d]   %s (repeat %d): %llu of %llu destination bytes differ\n", rank,
             c.name.c_str(), rep, (unsigned long long)bad, (unsigned long long)checked);
      ok = false;
    }

    // Large cases: timed again, five calls after the verified one and one untimed call,
    // from a barrier: without it, across nodes, a receiver's time included its senders'
    // host-side lag, or missed the chunks they had sent ahead into free slots. Every rank
    // takes the barrier, failed or not, so none waits there alone. Only receiving ranks
    // print: their calls end once every sender has delivered.
    if (ok && c.large) {
      ok = Submit(m2n, c, srcs, dsts, stream, rank);
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    if (c.large) ccoBarrierAll(comm);
    if (ok && c.large) {
      hipEvent_t t0, t1;
      HIP_CHECK(hipEventCreate(&t0));
      HIP_CHECK(hipEventCreate(&t1));
      constexpr int kIters = 5;
      HIP_CHECK(hipEventRecord(t0, stream));
      for (int i = 0; i < kIters && ok; ++i) ok = Submit(m2n, c, srcs, dsts, stream, rank);
      HIP_CHECK(hipEventRecord(t1, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      uint64_t moved = 0;  // bytes into this rank per call
      for (size_t ent = 0; ent < c.set.size(); ++ent) {
        if (dsts[ent]) moved += TileBytes(c.set[ent].dst);
      }
      if (ok && moved) {
        printf("[rank %d]   %s: %.3f ms per call, %.1f GB/s into this rank\n", rank, c.name.c_str(),
               ms / kIters, moved * kIters / (ms * 1e6));
      }
      HIP_CHECK(hipEventDestroy(t0));
      HIP_CHECK(hipEventDestroy(t1));
      if (m2n.Check() != Result::kSuccess) {
        printf("[rank %d]   %s timed: %s\n", rank, c.name.c_str(), LastError());
        ok = false;
      }
    }
    for (void* p : srcs) {
      if (p) HIP_CHECK(hipFree(p));
    }
    for (void* p : dsts) {
      if (p) HIP_CHECK(hipFree(p));
    }
  }
  return ok;
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));
  if (nranks != 8 && nranks != 16) {
    printf("[rank %d] the cases are written for 8 ranks (one node) or 16 (two), not %d: SKIP\n",
           rank, nranks);
    return 0;
  }
  const std::vector<Case> cases = nranks == 16 ? Cases16() : Cases();
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, 0, &comm) != 0) {
    fprintf(stderr, "[rank %d] ccoCommCreate failed\n", rank);
    fflush(stderr);
    _exit(1);
  }
  hipStream_t stream, stream2;
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipStreamCreate(&stream2));

  std::vector<std::pair<std::string, Config>> configs(6);
  configs[0].first = "1 MiB chunks, 2 slots, 8 channels (defaults)";
  configs[1].first = "4 KiB chunks, 2 slots, 2 channels";
  configs[1].second.chunkBytes = 4096;
  configs[1].second.slots = 2;
  configs[1].second.channels = 2;
  configs[2].first = "64 B chunks, 1 slot, 1 channel";
  configs[2].second.chunkBytes = 64;
  configs[2].second.slots = 1;
  configs[2].second.channels = 1;
  configs[3].first = "256 KiB chunks, 4 slots, 4 channels";
  configs[3].second.chunkBytes = 256 << 10;
  configs[3].second.slots = 4;
  configs[3].second.channels = 4;
  configs[4].first = "2 MiB chunks, 2 slots, 2 channels over SDMA";
  configs[4].second.chunkBytes = 2 << 20;
  configs[4].second.channels = 2;
  configs[4].second.transport = mori::m2n::executor::kTransportSdma;
  // Not in the default order: needs NICs that GDA can drive (not every VM's can).
  configs[5].first = "1 MiB chunks, 2 slots, 4 channels, every peer through the NIC";
  configs[5].second.channels = 4;
  configs[5].second.transport = mori::m2n::executor::kTransportGda;

  // M2N_TEST_CONFIGS picks configurations and their order, e.g. "2" or "2,1";
  // 'a'..'f' attach configuration 1..6 and detach it without running a case.
  std::vector<int> order = {0, 1, 2, 3, 4};
  if (const char* env = getenv("M2N_TEST_CONFIGS")) {
    order.clear();
    for (const char* q = env; *q; ++q) {
      if (*q >= '1' && *q <= '6') order.push_back(*q - '1');
      if (*q >= 'a' && *q <= 'f') order.push_back(100 + (*q - 'a'));
    }
  }
  int failed = 0, passed = 0;
  uint64_t seed = 1;
  std::shared_ptr<const Plan> stale;  // a plan from the previous attach
  for (int code : order) {
    const bool empty = code >= 100;
    const int which = empty ? code - 100 : code;
    const std::string& label = configs[which].first;
    const Config& config = configs[which].second;
    std::unique_ptr<Communicator> m2n;
    const Result r = Communicator::Attach(comm, rank, nranks, config, &m2n);
    if (r != Result::kSuccess) {
      fprintf(stderr, "[rank %d] Attach(%s) -> %s: %s\n", rank, label.c_str(), Name(r),
              LastError());
      fflush(stderr);
      _exit(1);
    }
    if (rank == 0) {
      printf("=== %s: window %.1f MiB per rank ===\n", label.c_str(),
             m2n->layout().totalBytes / 1048576.0);
      fflush(stdout);
    }
    if (!empty) {
      const bool ok = PreparedErrors(*m2n, rank, stream, &stale);
      ok ? ++passed : ++failed;
      if (rank == 0 || !ok) {
        printf("[rank %d] %s | prepared misuse refused: %s\n", rank, label.c_str(),
               ok ? "ok" : "FAILED");
        fflush(stdout);
      }
    }
    for (const Case& c : cases) {
      if (empty) break;
      if (c.large && config.chunkBytes < (1u << 20)) continue;
      const bool ok = RunCase(*m2n, comm, c, rank, stream, stream2, seed);
      seed += 100;
      ok ? ++passed : ++failed;
      if (rank == 0 || !ok) {
        printf("[rank %d] %s | %s: %s\n", rank, label.c_str(), c.name.c_str(),
               ok ? "ok" : "FAILED");
        fflush(stdout);
      }
      if (!ok) break;  // a failed call is fail-stop for the communicator
    }
    if (m2n->Detach() != Result::kSuccess) {
      fprintf(stderr, "[rank %d] Detach: %s\n", rank, LastError());
      fflush(stderr);
      _exit(1);
    }
    if (failed) break;
  }
  // The first SDMA attach fixed the communicator's queues at 2 per peer: an SDMA attach that
  // needs more is refused on every rank alike, without leaving a rank behind in the setup it
  // undoes, and the communicator stays usable.
  const bool sdmaRan = std::find(order.begin(), order.end(), 4) != order.end() ||
                       std::find(order.begin(), order.end(), 104) != order.end();
  if (!failed && sdmaRan) {
    Config more = configs[4].second;
    more.channels = 4;
    std::unique_ptr<Communicator> m2n;
    const Result r = Communicator::Attach(comm, rank, nranks, more, &m2n);
    if (r != Result::kUnsupported || !strstr(LastError(), "SDMA queues per peer")) {
      printf("[rank %d] SDMA attach beyond the queues: %s (%s), expected kUnsupported\n", rank,
             Name(r), LastError());
      ++failed;
    } else {
      std::unique_ptr<Communicator> again;
      if (Communicator::Attach(comm, rank, nranks, configs[0].second, &again) != Result::kSuccess) {
        fprintf(stderr, "[rank %d] Attach after a refused one: %s\n", rank, LastError());
        fflush(stderr);
        _exit(1);
      }
      const bool ok = RunCase(*again, comm, cases[0], rank, stream, stream2, seed);
      ok ? ++passed : ++failed;
      if (again->Detach() != Result::kSuccess) {
        fprintf(stderr, "[rank %d] Detach: %s\n", rank, LastError());
        fflush(stderr);
        _exit(1);
      }
      if (rank == 0 || !ok) {
        printf("[rank %d] SDMA attach beyond the queues refused; then %s: %s\n", rank,
               cases[0].name.c_str(), ok ? "ok" : "FAILED");
      }
    }
  }
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipStreamDestroy(stream2));
  ccoCommDestroy(comm);
  printf("[rank %d] %d cases passed, %d failed -> %s\n", rank, passed, failed,
         failed ? "FAILED" : "PASSED");
  fflush(stdout);
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  // The SDMA configuration needs the queues, which a communicator only builds when this
  // is set as it is created.
  setenv("MORI_ENABLE_SDMA", "1", /*overwrite=*/0);
  return ccoTestMain(argc, argv, "M2N executor", "/tmp/m2n_executor_uid", 0);
}
