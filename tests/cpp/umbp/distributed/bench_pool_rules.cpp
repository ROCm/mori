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

// PoolRules micro-bench: what the rules cost on the two paths that run them
// most often.  Pure CPU: no master, no RDMA, no storage.  The rules work on
// the pool's key table (pool_rules.h); the bench keeps one as the pool would.
//
//   fetch  one weighted eviction pass (ApplyWeights) over a window of 64
//          candidates, by the rule of the class and by how many keys of the
//          class are on a medium other than the one the pass evicts from.  A
//          pass should cost the same however many there are.  The median of
//          50 passes: the first allocation after a run's keys were freed can
//          wait a millisecond for the allocator to tidy its free lists, once,
//          which says nothing about a pass.
//   read   one read of a stored key (OnAccess), by how many keys of the class
//          are on the medium.  Five rounds of a million reads of keys picked
//          at random.  The pool has the key's entry in hand when it tells the
//          rules of a read, so finding it is not part of what is timed.
//
// Usage:
//   bench_umbp_pool_rules
//
// CSV (stdout):
//   op,rule,keys,calls,ns_per_call
// where keys is the class's keys on the other medium (fetch) or on the medium
// (read).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "umbp/distributed/pool/pool_rules.h"

namespace {

using mori::umbp::EvictionOffer;
using mori::umbp::PoolPlacedKey;
using mori::umbp::PoolPlacements;
using mori::umbp::PoolRules;
using mori::umbp::TierType;

constexpr int64_t kSecond = 1000000000;
constexpr uint32_t kDram = 3;  // backend ids: any two media
constexpr uint32_t kSsd = 4;

struct Bench {
  explicit Bench(const char* table) : rules(&lock, &keys) {
    rules.SetClockForTest([this] { return now; });
    if (!rules.SetTableJson("kv", table)) {
      std::fprintf(stderr, "bad table: %s\n", table);
      std::exit(1);
    }
  }
  // As the pool stores a put that named a class; returns the key's entry.
  PoolPlacedKey* Store(const std::string& key, uint32_t backend, TierType tier) {
    std::lock_guard<std::mutex> hold(lock);
    PoolPlacedKey& placed = *keys.try_emplace(key).first;
    rules.OnStored(&placed, rules.OnPut("kv", 0, 100).cls, backend, tier, 100);
    placed.second.backend_id = backend;
    return &placed;
  }
  int64_t now = 1000 * kSecond;
  std::mutex lock;
  PoolPlacements keys;
  PoolRules rules;
};

double NanosecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
}

void BenchFetch(const char* rule, const char* table, size_t elsewhere) {
  Bench b(table);
  // The class's keys the DRAM moved down long ago, then its keys still in
  // DRAM, a millisecond apart: every key on the SSD is colder than every key
  // in DRAM.
  for (size_t i = 0; i < elsewhere; ++i) {
    b.Store("s" + std::to_string(i), kSsd, TierType::SSD);
    b.now += kSecond / 1000;
  }
  for (size_t i = 0; i < 10000; ++i) {
    b.Store("d" + std::to_string(i), kDram, TierType::DRAM);
    b.now += kSecond / 1000;
  }
  b.now += 100 * kSecond;  // the youngest of them has been idle 100 s
  // The medium's window: its 64 coldest keys, none of the class, idle 400 s
  // down to 300 s.
  std::vector<EvictionOffer> window;
  for (int i = 0; i < 64; ++i) {
    window.push_back({"w" + std::to_string(i), 100, 400000 - i * 100000 / 63});
  }
  const int calls = 50;
  std::vector<double> each;
  each.reserve(calls);
  for (int call = 0; call < calls; ++call) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<EvictionOffer> offers = window;
    b.rules.ApplyWeights(kDram, /*complete=*/false, &offers);
    each.push_back(NanosecondsSince(start));
  }
  std::nth_element(each.begin(), each.begin() + calls / 2, each.end());
  std::printf("fetch,%s,%zu,%d,%.0f\n", rule, elsewhere, calls, each[calls / 2]);
}

void BenchRead(size_t keys) {
  Bench b(R"({"rules": {"0": {"weight": 4}}})");
  std::vector<PoolPlacedKey*> stored;
  for (size_t i = 0; i < keys; ++i) {
    stored.push_back(b.Store("k" + std::to_string(i), kDram, TierType::DRAM));
  }
  std::mt19937 random(1);
  std::vector<uint32_t> picks(1000000);
  for (auto& pick : picks) pick = static_cast<uint32_t>(random() % keys);
  for (int round = 0; round < 5; ++round) {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t pick : picks) {
      std::lock_guard<std::mutex> hold(b.lock);
      b.rules.OnAccess(stored[pick], /*read=*/true, 100, TierType::DRAM);
    }
    std::printf("read,weight=4,%zu,%zu,%.1f\n", keys, picks.size(),
                NanosecondsSince(start) / static_cast<double>(picks.size()));
  }
}

}  // namespace

int main() {
  std::printf("op,rule,keys,calls,ns_per_call\n");
  const char* const rules[][2] = {
      {"weight=1", R"({"rules": {"0": {"weight": 1}}})"},
      {"weight=4", R"({"rules": {"0": {"weight": 4}}})"},
      {"weight=4 retain_s=64", R"({"rules": {"0": {"weight": 4, "retain_s": 64}}})"},
      {"weight=1 retain_s=64 promote=never",
       R"({"rules": {"0": {"weight": 1, "retain_s": 64, "promote": "never"}}})"},
  };
  for (const auto& rule : rules) {
    for (size_t elsewhere : {size_t{0}, size_t{30000}, size_t{300000}}) {
      BenchFetch(rule[0], rule[1], elsewhere);
    }
  }
  for (size_t keys : {size_t{30000}, size_t{300000}}) BenchRead(keys);
  return 0;
}
