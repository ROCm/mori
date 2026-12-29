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
// The host handlers of the GPU-free EP ops (src/ops/dispatch_combine/sim.cpp) on a runtime made of
// this file: two ranks in one process, no HIP runtime and no GPU. The kernels' arguments are the
// ones the FlyDSL kernels of dispatch_combine_v2 take (Rank), or those of ops v1 (RankV1).
#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mori/ops/dispatch_combine/dispatch_combine.hpp"
#include "mori/ops/dispatch_combine/sim.hpp"
#include "mori/ops/dispatch_combine/sim_runtime.h"

namespace {

struct Post {
  std::vector<uint32_t> rows;
  uint64_t transposeOf;
  double rowBytes;
  uint32_t recvCap;
  std::vector<char> payload;
};
struct Runtime {
  std::map<std::string, std::pair<unsigned, mori_sim_handler>> handlers;
  mori_sim_read_hook hook{nullptr};
  std::map<std::string, int> groups;
  // posts[group * 8 + member]: that member's ops, seq = index + 1
  std::map<uint64_t, std::vector<Post>> posts;
  std::map<uint64_t, uint64_t> released;
  std::map<uint64_t, int> node;
} g;

// A group handle names the member too, as one process holds both ranks here.
constexpr int kWorld = 2;
constexpr uint32_t kSlots = 8;
uint64_t Group(uint64_t h) { return h / 8; }

int RegisterHandler(const char* name, unsigned flags, mori_sim_handler fn, void*) {
  g.handlers[name] = {flags, fn};
  return 0;
}
int RegisterReadHook(mori_sim_read_hook hook, void*) {
  g.hook = hook;
  return 0;
}
uint64_t A2aOpen(const char* key, int members, int me, int node, size_t) {
  EXPECT_EQ(members, kWorld);
  const int id = g.groups.emplace(key, static_cast<int>(g.groups.size()) + 1).first->second;
  g.node[id * 8 + me] = node;
  return static_cast<uint64_t>(id) * 8 + me;
}
int A2aPost(mori_sim_call*, const mori_sim_a2a* m, uint64_t* seq) {
  auto& v = g.posts[m->group];
  Post p{{}, m->transpose_of, m->row_bytes, m->recv_cap, {}};
  if (m->rows_to) p.rows.assign(m->rows_to, m->rows_to + kWorld);
  const char* b = static_cast<const char*>(m->payload);
  if (b) p.payload.assign(b, b + m->payload_len);
  v.push_back(std::move(p));
  *seq = v.size();
  return 0;
}
const void* A2aPayload(uint64_t h, uint64_t seq, int member, size_t* len, int) {
  auto& v = g.posts[Group(h) * 8 + member];
  if (v.size() < seq) return nullptr;
  *len = v[seq - 1].payload.size();
  return v[seq - 1].payload.data();
}
int A2aReady(uint64_t h, uint64_t seq) {
  for (int m = 0; m < kWorld; ++m)
    if (g.posts[Group(h) * 8 + m].size() < seq) return 0;
  return 1;
}
void A2aRelease(uint64_t h, uint64_t seq) { g.released[h] = seq; }
int A2aInfo(uint64_t h, int* members, int* me, uint64_t* posted, uint32_t* nslot) {
  if (members) *members = kWorld;
  if (me) *me = static_cast<int>(h % 8);
  if (posted) *posted = g.posts[h].size();
  if (nslot) *nslot = kSlots;
  return 0;
}
int Readable(const void* p, size_t) { return p != nullptr; }

// Launches a kernel: the longest registered name that fits, as a runtime matches it.
int LaunchRaw(const char* kernel, const void* args, size_t size) {
  mori_sim_call c{};
  c.version = MORI_SIM_RUNTIME_VERSION;
  c.size = sizeof(c);
  c.kernel = kernel;
  c.args = args;
  c.args_size = size;
  c.readable = Readable;
  const std::string k = kernel;
  const std::pair<unsigned, mori_sim_handler>* best = nullptr;
  size_t len = 0;
  for (const auto& [name, h] : g.handlers) {
    const bool hit = (h.first & MORI_SIM_HANDLER_PREFIX) ? k.rfind(name, 0) == 0 : k == name;
    if (hit && name.size() >= len) best = &h, len = name.size();
  }
  return best ? best->second(&c) : 1;
}
int Launch(const char* kernel, const std::vector<uint64_t>& args) {
  return LaunchRaw(kernel, args.data(), args.size() * 8);
}
uint64_t P(const void* p) { return reinterpret_cast<uintptr_t>(p); }

constexpr int kTopk = 2, kEpr = 4, kMaxTok = 4, kMaxRecv = 8;

struct Rank {
  int rank;
  std::vector<int32_t> topk, outIdx, srcMap, destMap, count;
  int32_t dispBar{0}, combBar{0}, total{-1};

  explicit Rank(int r, const char* group, std::vector<int32_t> ids, int maxRecv = kMaxRecv)
      : rank(r),
        topk(std::move(ids)),
        outIdx(kMaxRecv * kTopk, -7),
        srcMap(kMaxRecv, -7),
        destMap(kMaxTok * kTopk, -7),
        count(kEpr, -7) {
    mori::moe::sim::Register({2,
                              r,
                              kWorld,
                              kWorld,
                              kMaxTok,
                              kTopk,
                              kEpr,
                              maxRecv,
                              kMaxTok,
                              maxRecv,
                              100,
                              50,
                              P(outIdx.data()),
                              P(srcMap.data()),
                              {P(&dispBar), P(&combBar), P(outIdx.data())},
                              group});
  }
  // map: the destination map of a routing handle, else the op's.
  int Dispatch(int32_t* map = nullptr) {
    const uint64_t n = topk.size() / kTopk;
    return Launch("ep_dispatch",
                  {0, 0, P(topk.data()), 0, P(map ? map : destMap.data()), 0, P(&dispBar),
                   P(&total), 0, n << 32 | static_cast<uint32_t>(rank)});
  }
  int Combine(const int32_t* map = nullptr) {
    return Launch("ep_combine",
                  {0, P(map ? map : destMap.data()), P(&combBar), 0, P(&total), 0, 0, 0});
  }
  int Count() {
    return Launch("local_expert_count_kernel", {P(outIdx.data()), P(&total), P(count.data())});
  }
  std::vector<int32_t> Out() const { return {outIdx.begin(), outIdx.begin() + total * kTopk}; }
  std::vector<int32_t> Src() const { return {srcMap.begin(), srcMap.begin() + total}; }
};

// A rank of ops v1. The routing handle, if any, owns the destination map, the count and the
// reverse map.
struct RankV1 {
  std::vector<int32_t> topk, outIdx, srcMap, destMap, reverse, count;
  int32_t total{-1}, handleTotal{-1};
  uint32_t grid{0};
  mori::application::SymmMemObj out{}, src{};
  mori::moe::EpDispatchCombineArgsRaw args;

  RankV1(int rank, const char* group, std::vector<int32_t> ids, bool handle)
      : topk(std::move(ids)),
        outIdx(kMaxRecv * kTopk, -7),
        srcMap(kMaxRecv, -7),
        destMap(kMaxTok * kTopk, -7),
        reverse(kMaxRecv, -7),
        count(kEpr, -7) {
    auto& c = args.config;
    c.rank = rank;
    c.worldSize = c.gpuPerNode = kWorld;
    c.numExpertPerRank = kEpr;
    c.numExpertPerToken = kTopk;
    c.maxNumInpTokenPerRank = kMaxTok;
    out.localPtr = outIdx.data();
    src.localPtr = srcMap.data();
    args.shmemOutIndicesMemObj.cpu = &out;
    args.dispTokIdToSrcTokIdMemObj.cpu = &src;
    args.dispatchGridBarrier = &grid;
    args.tokenIndices = topk.data();
    args.curRankNumToken = topk.size() / kTopk;
    args.dispDestTokIdMap = destMap.data();
    args.totalRecvTokenNum = handle ? &handleTotal : &total;
    args.dispTokIdToSrcTokIdLocal = handle ? reverse.data() : nullptr;
    mori::moe::sim::Register({1,
                              rank,
                              kWorld,
                              kWorld,
                              kMaxTok,
                              kTopk,
                              kEpr,
                              kMaxRecv,
                              c.MaxNumTokensToSend(),
                              c.MaxNumTokensToSend(),
                              0,
                              0,
                              0,
                              0,
                              {P(&grid), P(outIdx.data())},
                              group});
  }
  int Dispatch() { return LaunchRaw("EpDispatchIntraNodeKernel_bf16_", &args, sizeof(args)); }
  int Combine() { return LaunchRaw("EpCombineIntraNodeKernel_bf16_", &args, sizeof(args)); }
  int Count() {
    const mori::moe::LocalExpertCountArgs a{
        outIdx.data(), args.totalRecvTokenNum, args.config.rank, kEpr, kTopk, count.data()};
    return LaunchRaw("LocalExpertCountKernel", &a, sizeof(a));
  }
};
// The ops that `rank` posted in the newest group.
std::vector<Post>& Posts(int rank) { return g.posts[g.groups.size() * 8 + rank]; }

}  // namespace

extern "C" __attribute__((visibility("default"))) const mori_sim_runtime_t* mori_sim_runtime() {
  static const mori_sim_runtime_t t = {MORI_SIM_RUNTIME_VERSION,
                                       sizeof(mori_sim_runtime_t),
                                       RegisterHandler,
                                       RegisterReadHook,
                                       A2aOpen,
                                       A2aPost,
                                       A2aPayload,
                                       A2aReady,
                                       A2aRelease,
                                       A2aInfo,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr};
  return &t;
}

using V = std::vector<int32_t>;

// The caller's routing: rank 0 has experts 0..3, rank 1 has 4..7.
TEST(EpSim, OutputsAreThoseOfTheKernels) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  ASSERT_TRUE(mori::moe::sim::Available());
  Rank a(0, "outputs", {0, 1, 2, 5}), b(1, "outputs", {6, 7, 3, 4});

  EXPECT_EQ(a.Dispatch(), 0);
  EXPECT_EQ(a.total, -1) << "rank 1 has not posted: nothing to write yet";
  EXPECT_EQ(b.Dispatch(), 0);
  g.hook(nullptr, &a.total, 4, 1);  // the host reads rank 0's count

  // a token goes once to each rank that has one of its experts
  EXPECT_EQ(Posts(0)[0].rows, (std::vector<uint32_t>{2, 1}));
  EXPECT_EQ(Posts(1)[0].rows, (std::vector<uint32_t>{1, 2}));
  EXPECT_EQ(Posts(0)[0].rowBytes, 100);
  ASSERT_EQ(a.total, 3);
  ASSERT_EQ(b.total, 3);
  EXPECT_EQ(a.Out(), (V{0, 1, 2, 5, 3, 4}));
  EXPECT_EQ(b.Out(), (V{2, 5, 6, 7, 3, 4}));
  // source rank * max_tok + token
  EXPECT_EQ(a.Src(), (V{0, 1, 5}));
  EXPECT_EQ(b.Src(), (V{1, 4, 5}));
  // destination rank * max_recv + slot; world * max_recv: the pair is not sent
  constexpr int32_t kNone = kWorld * kMaxRecv;
  EXPECT_EQ((V{a.destMap.begin(), a.destMap.begin() + 4}), (V{0, kNone, 1, 8}));
  EXPECT_EQ((V{b.destMap.begin(), b.destMap.begin() + 4}), (V{9, kNone, 2, 10}));

  EXPECT_EQ(a.Count(), 0);
  EXPECT_EQ(b.Count(), 0);
  EXPECT_EQ(a.count, (V{1, 1, 1, 1}));
  EXPECT_EQ(b.count, (V{1, 1, 1, 1}));

  EXPECT_EQ(a.Combine(), 0);
  EXPECT_EQ(b.Combine(), 0);
  for (int r = 0; r < kWorld; ++r) {
    EXPECT_EQ(Posts(r)[1].transposeOf, 1u) << "the rows of the dispatch, sent back";
    EXPECT_EQ(Posts(r)[1].rowBytes, 50);
  }
}

// A slot with id -1 (padding) is not sent, and hides no other slot of its token.
TEST(EpSim, NegativeIdsAreNotSent) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  Rank a(0, "padding", {-1, -1, -1, 0}), b(1, "padding", {-3, 5});
  EXPECT_EQ(a.Dispatch(), 0);
  EXPECT_EQ(b.Dispatch(), 0);
  g.hook(nullptr, nullptr, 0, 1);
  EXPECT_EQ(Posts(0)[0].rows, (std::vector<uint32_t>{1, 0}));
  EXPECT_EQ(Posts(1)[0].rows, (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(a.Out(), (V{-1, 0}));
  EXPECT_EQ(b.Out(), (V{-3, 5}));
  constexpr int32_t kNone = kWorld * kMaxRecv;
  EXPECT_EQ((V{a.destMap.begin(), a.destMap.begin() + 4}), (V{kNone, kNone, kNone, 0}));
  EXPECT_EQ((V{b.destMap.begin(), b.destMap.begin() + 2}), (V{kNone, kMaxRecv}));
}

// The rows past a rank's receive cap are dropped. The runtime gets the cap to leave them out too.
TEST(EpSim, ReceiveCapDropsTheRowsPastIt) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  constexpr int kCap = 2, kNone = kWorld * kCap;
  Rank a(0, "cap", {0, 1}, kCap), b(1, "cap", {0, 1, 2, 3}, kCap);
  EXPECT_EQ(a.Dispatch(), 0);
  EXPECT_EQ(b.Dispatch(), 0);
  g.hook(nullptr, nullptr, 0, 1);
  EXPECT_EQ(Posts(1)[0].rows, (std::vector<uint32_t>{2, 0}));
  for (int r = 0; r < kWorld; ++r) EXPECT_EQ(Posts(r)[0].recvCap, uint32_t{kCap});
  EXPECT_EQ(a.total, kCap);
  EXPECT_EQ(a.Src(), (V{0, kMaxTok}));
  EXPECT_EQ((V{b.destMap.begin(), b.destMap.begin() + 4}), (V{1, kNone, kNone, kNone}));
}

// Combine sends back the rows of the dispatch whose destination map it gets.
TEST(EpSim, CombineOfAnEarlierDispatch) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  Rank a(0, "handles", {0, 1}), b(1, "handles", {0, 1});
  std::vector<int32_t> first(kMaxTok * kTopk), second(kMaxTok * kTopk), unknown(kMaxTok * kTopk);
  for (auto* map : {&first, &second})
    for (Rank* r : {&a, &b}) EXPECT_EQ(r->Dispatch(map->data() + r->rank), 0);
  for (Rank* r : {&a, &b}) {
    EXPECT_EQ(r->Combine(first.data() + r->rank), 0);
    EXPECT_EQ(Posts(r->rank)[2].transposeOf, 1u);
    EXPECT_EQ(r->Combine(second.data() + r->rank), 0);
    EXPECT_EQ(Posts(r->rank)[3].transposeOf, 2u);
    // A map that no dispatch filled, or one the runtime has forgotten: an empty op.
    EXPECT_LT(r->Combine(unknown.data()), 0);
    EXPECT_EQ(Posts(r->rank)[4].transposeOf, 0u);
  }
  while (Posts(0).size() < kSlots)
    for (Rank* r : {&a, &b}) EXPECT_EQ(r->Combine(second.data() + r->rank), 0);
  for (Rank* r : {&a, &b}) EXPECT_LT(r->Combine(first.data() + r->rank), 0);
  for (Rank* r : {&a, &b}) EXPECT_LT(r->Combine(second.data() + r->rank), 0);
}

// v1: the count of a routing handle is its caller's, and the local expert count finds its op by it.
TEST(EpSim, RoutingHandleOfOpsV1) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  for (const bool handle : {false, true}) {
    const char* group = handle ? "v1_handle" : "v1";
    RankV1 a(0, group, {0, 1, 2, 5}, handle), b(1, group, {6, 7, 3, 4}, handle);
    EXPECT_EQ(a.Dispatch(), 0);
    EXPECT_EQ(b.Dispatch(), 0);
    EXPECT_EQ(a.Count(), 0);
    EXPECT_EQ(b.Count(), 0);
    g.hook(nullptr, nullptr, 0, 1);
    EXPECT_EQ(*a.args.totalRecvTokenNum, 3);
    EXPECT_EQ(a.count, (V{1, 1, 1, 1}));
    EXPECT_EQ(b.count, (V{1, 1, 1, 1}));
    EXPECT_EQ(a.Combine(), 0);
    EXPECT_EQ(b.Combine(), 0);
    g.hook(nullptr, nullptr, 0, 1);
    EXPECT_EQ(*a.args.totalRecvTokenNum, handle ? 3 : 0);
  }
}

TEST(EpSim, RanksOfOneHostStandForSeveralNodes) {
  auto nodes = [](const char* group) {
    Rank a(0, group, {0, 1}), b(1, group, {0, 1});
    const uint64_t id = g.groups.size() * 8;
    return V{g.node[id], g.node[id + 1]};
  };
  EXPECT_EQ(nodes("one_node"), (V{0, 0}));
  setenv("MORI_EP_SIM_GPUS_PER_NODE", "1", 1);
  EXPECT_EQ(nodes("two_nodes"), (V{0, 1}));
  setenv("MORI_EP_SIM_GPUS_PER_NODE", "x", 1);
  EXPECT_THROW(nodes("bad"), std::invalid_argument);
  unsetenv("MORI_EP_SIM_GPUS_PER_NODE");
}

TEST(EpSim, LaunchOfAnotherOpIsNotOurs) {
  int32_t x = 0;
  std::vector<uint64_t> args(10, P(&x));
  EXPECT_EQ(Launch("ep_dispatch", args), 1);
  EXPECT_EQ(Launch("ep_combine", args), 1);
}

// A dispatch that cannot run still posts, so the ranks' op sequences stay aligned.
TEST(EpSim, TooManyTokensPostAnEmptyOp) {
  setenv("MORI_EP_SIM_ROUTING", "input", 1);
  Rank a(0, "too_many", V((kMaxTok + 1) * kTopk, 0)), b(1, "too_many", {4, 5});
  EXPECT_LT(a.Dispatch(), 0);
  EXPECT_EQ(b.Dispatch(), 0);
  g.hook(nullptr, &b.total, 4, 1);
  EXPECT_EQ(Posts(0)[0].rows, (std::vector<uint32_t>{0, 0}));
  ASSERT_EQ(b.total, 1);
  EXPECT_EQ(b.Out(), (V{4, 5}));
}

// The drawn routing: written into the caller's top-k, distinct experts, new on every call.
TEST(EpSim, DrawsRouting) {
  unsetenv("MORI_EP_SIM_ROUTING");
  Rank a(0, "draw", V(kMaxTok * kTopk, -1)), b(1, "draw", V(kMaxTok * kTopk, -1));
  V last;
  for (int call = 0; call < 3; ++call) {
    EXPECT_EQ(a.Dispatch(), 0);
    EXPECT_EQ(b.Dispatch(), 0);
    g.hook(nullptr, nullptr, 0, 1);
    for (int t = 0; t < kMaxTok; ++t) {
      const int32_t x = a.topk[t * kTopk], y = a.topk[t * kTopk + 1];
      EXPECT_TRUE(x >= 0 && y >= 0 && x < kWorld * kEpr && y < kWorld * kEpr && x != y);
    }
    EXPECT_NE(a.topk, last);
    last = a.topk;
    uint32_t sent = 0;
    for (int r = 0; r < kWorld; ++r)
      for (uint32_t n : Posts(r)[call].rows) sent += n;
    EXPECT_EQ(static_cast<int>(sent), a.total + b.total);
  }
}
