// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Several demotion workers (UMBP_DEMOTION_WORKERS) over the real file tier
// (offset_allocator layout, UMBP_SSD_PREFIX_ONCE), against puts, repeated puts,
// reads, evictions, discards and clears of the same keys.  Every read is
// checked byte for byte.
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/posix_engine.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;
constexpr uint64_t kPage = 16 * 1024;

std::string Key(int i) { return "l1/space/x/" + std::to_string(i * 7919); }
// Two and a half pages, and not a whole number of 4 KiB blocks for every third.
uint64_t SizeOf(int i) { return 2 * kPage + 8192 - (i % 3 == 0 ? 100 : 0); }
char ByteAt(int i, uint64_t at) { return static_cast<char>((i * 131 + at / 512 * 17 + at) & 0xFF); }

// Host memory -> file, where every `bad_in`-th write fails.  Reads and memory
// copies are not touched.
class FaultyWrites final : public TransferEngine {
 public:
  explicit FaultyWrites(int bad_in) : bad_in_(bad_in) {}
  const char* Name() const override { return "faulty"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return dst.IsFile() && inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t n) const override {
    return inner_.CreatePlanBuilder(n);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    if (++calls % bad_in_ != 0) return inner_.Submit(std::move(plans));
    ++failed;
    std::vector<TransferFailure> bad;
    for (const auto& plan : plans) {
      bad.push_back(TransferFailure{plan.tags, EIO, "made to fail", "faulty"});
    }
    struct Failed final : TransferHandle {
      std::vector<TransferFailure> f;
      void Wait(std::vector<TransferFailure>* out) override {
        if (out != nullptr) out->insert(out->end(), f.begin(), f.end());
        f.clear();
      }
    };
    auto handle = std::make_unique<Failed>();
    handle->f = std::move(bad);
    return handle;
  }
  std::atomic<uint64_t> calls{0}, failed{0};

 private:
  PosixEngine inner_;
  const int bad_in_;
};

struct Rig {
  Rig(uint64_t dram_objects, uint64_t ssd_objects, int workers, bool prefix_once,
      PoolOffloadTrigger trigger, std::chrono::milliseconds lease, int bad_in = 0) {
    static std::atomic<int> counter{0};
    dir = fs::temp_directory_path() /
          ("umbp_pdem_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
    engine.AddEngine(std::make_unique<LocalCopyEngine>());
    if (bad_in > 0) {
      auto made = std::make_unique<FaultyWrites>(bad_in);
      faulty = made.get();
      engine.AddEngine(std::move(made));
    }
    engine.AddEngine(std::make_unique<PosixEngine>());
    PageBackend::OwnershipConfig own;
    own.buffer_sizes = {dram_objects * 3 * kPage};
    auto d = MakeInstrumentedBackend(
        MakePageBackend(TierType::DRAM, kPage, own, std::chrono::milliseconds(30000), lease));
    EXPECT_TRUE(d->Init(&engine));
    EXPECT_TRUE(registry.Register("dram", std::move(d)));
    SsdBackend::Config cfg;
    cfg.page_size = kPage;
    cfg.staging_pages = 512;
    cfg.read_lease_ttl = std::chrono::milliseconds(200);
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = dir.string();
    cfg.ssd.ssd.capacity_bytes = ssd_objects * (3 * kPage + 4096);
    cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
    cfg.ssd.ssd.durability.mode = UMBPDurabilityMode::Relaxed;
    cfg.ssd.ssd.verify_crc = false;
    cfg.ssd.ssd.prefix_once = prefix_once;
    cfg.ssd.ssd.io.queue_depth = 256;
    auto s = MakeInstrumentedBackend(MakeSsdBackend(std::move(cfg)));
    EXPECT_TRUE(s->Init(&engine));
    EXPECT_TRUE(registry.Register("ssd", std::move(s)));
    dram = registry.Get("dram");
    ssd = registry.Get("ssd");
    LogicalTierConfig warm;
    warm.name = "warm";
    warm.entry = true;
    warm.members = {{"dram", 100}};
    warm.offload_to = {"cold"};
    warm.trigger = trigger;
    warm.high_watermark = 0.6;
    warm.low_watermark = 0.4;
    LogicalTierConfig cold;
    cold.name = "cold";
    cold.members = {{"ssd", 100}};
    auto compiled = LogicalTierGraph::Compile({warm, cold}, registry);
    EXPECT_TRUE(compiled.ok()) << compiled.error;
    setenv("UMBP_DEMOTION_WORKERS", std::to_string(workers).c_str(), 1);
    pool =
        std::make_unique<PeerPool>(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    unsetenv("UMBP_DEMOTION_WORKERS");
    EXPECT_TRUE(pool->EnableLocalEviction(registry.BackendId(ssd), 0.9, 0.8));
    EXPECT_TRUE(pool->EnableLocalEviction(registry.BackendId(dram), 0.6, 0.4));
  }
  ~Rig() {
    pool.reset();
    ssd->Shutdown();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  char* At(MediumBackend* backend, const PageLocation& page) const {
    return static_cast<char*>(backend->BufferRef(page.buffer_index).host_ptr) +
           page.page_index * kPage;
  }

  // True when the key is stored once this returns (or was already).
  bool Put(int i) {
    PoolPlacementRequest req;
    req.key = Key(i);
    req.size = SizeOf(i);
    auto got = pool->BatchAllocate({req}).front();
    if (got.allocation.outcome == AllocateOutcome::kSuccessAlreadyExists) return true;
    if (got.allocation.outcome != AllocateOutcome::kSuccessAllocated) return false;
    const PoolSlotRef slot{got.backend_id, got.allocation.slot_id};
    auto* backend = registry.Get(got.backend_id);
    uint64_t at = 0;
    for (const auto& page : got.allocation.pages) {
      char* to = At(backend, page);
      for (uint64_t k = 0; k < kPage && at < req.size; ++k, ++at) to[k] = ByteAt(i, at);
    }
    if (pool->BatchCommit({PoolCommitRequest{slot, req.key}}).front().commit.success) return true;
    pool->BatchAbort({slot});
    return false;
  }

  // 1 = found and right, 0 = not found, -1 = wrong bytes, 2 = the copy went
  // while it was read, and the pool says so.
  int Check(int i) {
    auto got = pool->BatchResolve({Key(i)}, false, false, ResolveReader::kLocal).front();
    if (!got.resolved.found) return 0;
    auto* backend = registry.Get(got.backend_id);
    std::vector<char> bytes;
    bytes.reserve(got.resolved.pages.size() * kPage);
    for (const auto& page : got.resolved.pages) {
      const char* from = At(backend, page);
      bytes.insert(bytes.end(), from, from + kPage);
    }
    if (!pool->ValidateResolved({got.backend_id}, {Key(i)}, {got.resolved.generation}).front()) {
      return 2;
    }
    if (got.resolved.size != SizeOf(i)) return -1;
    for (uint64_t at = 0; at < SizeOf(i); ++at) {
      if (bytes[at] != ByteAt(i, at)) return -1;
    }
    return 1;
  }

  uint64_t DramUsed() const {
    const auto cap = dram->Capacity();
    return cap.total_bytes - cap.available_bytes;
  }
  bool Quiet(std::chrono::seconds limit = std::chrono::seconds(20)) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < until) {
      const auto m = pool->TransitionMetrics();
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      const auto n = pool->TransitionMetrics();
      if (m.attempted == n.attempted && n.attempted == n.succeeded + n.failed &&
          DramUsed() <= dram->Capacity().total_bytes * 6 / 10) {
        return true;
      }
    }
    return false;
  }

  fs::path dir;
  FaultyWrites* faulty = nullptr;
  CompositeTransferEngine engine;
  BackendRegistry registry;
  MediumBackend* dram = nullptr;
  MediumBackend* ssd = nullptr;
  std::unique_ptr<PeerPool> pool;
};

double Seconds() {
  const char* v = std::getenv("STRESS_SECONDS");
  return v == nullptr ? 3.0 : std::atof(v);
}

using Param = std::tuple<int, bool, PoolOffloadTrigger>;
class ParallelDemotion : public ::testing::TestWithParam<Param> {};

// Room for every key below, nothing deleted: every key put is there at the end.
TEST_P(ParallelDemotion, LosesNothingAgainstRepeatedPutsReadsAndReclaims) {
  const auto [workers, once, trigger] = GetParam();
  Rig rig(/*dram_objects=*/60, /*ssd_objects=*/2000, workers, once, trigger,
          std::chrono::milliseconds(50));
  constexpr int kKeys = 1200;
  // EVICT_ANY=1 also reclaims keys whose put is still running.
  const bool evict_any = std::getenv("EVICT_ANY") != nullptr;
  std::vector<std::atomic<bool>> stored(kKeys);
  for (auto& s : stored) s = false;
  std::atomic<int> next{0};
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> wrong{0}, missing{0}, reads{0}, again{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(t);
      for (int i; (i = next++) < kKeys;) {
        while (!rig.Put(i)) std::this_thread::sleep_for(std::chrono::microseconds(200));
        stored[i] = true;
        // An engine offers again what it holds, whatever tier it is in by now.
        const int old = static_cast<int>(rng() % (i + 1));
        if (stored[old].load()) {
          if (rig.Put(old)) ++again;
        }
      }
    });
  }
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(100 + t);
      while (!stop) {
        const int i = static_cast<int>(rng() % std::min(kKeys, std::max(1, next.load())));
        if (!stored[i].load()) continue;
        const int r = rig.Check(i);
        ++reads;
        if (r < 0) ++wrong;
        // Moving between its two copies a key may be missed once, never twice in a row.
        if (r == 0 && rig.Check(i) == 0 && rig.Check(i) == 0) {
          ++missing;
          const bool in_dram = rig.dram->Contains(Key(i)), on_ssd = rig.ssd->Contains(Key(i));
          std::printf("key %d not found three times; in dram %d, on ssd %d\n", i, in_dram, on_ssd);
        }
      }
    });
  }
  threads.emplace_back([&] {
    std::mt19937 rng(7);
    while (!stop) {
      std::vector<PoolEvictRequest> requests;
      for (int k = 0; k < 8; ++k) {
        // Stored ones only: a reclaim that names a key between its backend
        // commit and its placement (BatchCommit) drops it, with any number of
        // workers.  See EVICT_ANY below.
        const int i = static_cast<int>(rng() % kKeys);
        if (!evict_any && !stored[i].load()) continue;
        requests.push_back(
            PoolEvictRequest{Key(i), TierType::DRAM, rig.registry.BackendId(rig.dram)});
      }
      rig.pool->Evict(requests, PoolEvictMode::kReclaim);
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
  });
  for (int t = 0; t < 4; ++t) threads[t].join();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  stop = true;
  for (size_t t = 4; t < threads.size(); ++t) threads[t].join();
  ASSERT_TRUE(rig.Quiet());
  EXPECT_EQ(wrong, 0u);
  EXPECT_EQ(missing, 0u);
  EXPECT_GT(reads, 0u);
  EXPECT_GT(again, 0u);
  for (int i = 0; i < kKeys; ++i) ASSERT_EQ(rig.Check(i), 1) << i;
  const auto m = rig.pool->TransitionMetrics();
  EXPECT_EQ(m.dropped, 0u);
  EXPECT_GT(m.succeeded, 0u);
}

// Every fifth write to the SSD fails: the DRAM copy must stay until a later
// write lands, so nothing is lost and nothing wrong is ever read.
TEST_P(ParallelDemotion, KeepsTheDramCopyWhenAWriteFails) {
  const auto [workers, once, trigger] = GetParam();
  Rig rig(/*dram_objects=*/60, /*ssd_objects=*/2000, workers, once, trigger,
          std::chrono::milliseconds(50), /*bad_in=*/5);
  constexpr int kKeys = 900;
  std::vector<std::atomic<bool>> stored(kKeys);
  for (auto& s : stored) s = false;
  std::atomic<int> next{0};
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> wrong{0}, missing{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      for (int i; (i = next++) < kKeys;) {
        while (!rig.Put(i)) std::this_thread::sleep_for(std::chrono::microseconds(200));
        stored[i] = true;
      }
    });
  }
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(100 + t);
      while (!stop) {
        const int i = static_cast<int>(rng() % kKeys);
        if (!stored[i].load()) continue;
        const int r = rig.Check(i);
        if (r < 0) ++wrong;
        if (r == 0 && rig.Check(i) == 0 && rig.Check(i) == 0) ++missing;
      }
    });
  }
  for (int t = 0; t < 4; ++t) threads[t].join();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  stop = true;
  for (size_t t = 4; t < threads.size(); ++t) threads[t].join();
  ASSERT_TRUE(rig.Quiet());
  int gone = 0;
  for (int i = 0; i < kKeys; ++i) {
    if (rig.Check(i) != 1 && ++gone <= 5) {
      std::printf("key %d gone: in dram %d, on ssd %d\n", i, rig.dram->Contains(Key(i)),
                  rig.ssd->Contains(Key(i)));
    }
  }
  const auto n = rig.pool->TransitionMetrics();
  std::printf("gone %d; writes failed %llu; demotions failed %llu retried %llu dropped %llu\n",
              gone, (unsigned long long)rig.faulty->failed.load(), (unsigned long long)n.failed,
              (unsigned long long)n.retried, (unsigned long long)n.dropped);
  EXPECT_EQ(wrong, 0u);
  EXPECT_EQ(missing, 0u);
  EXPECT_GT(rig.faulty->failed, 20u);
  for (int i = 0; i < kKeys; ++i) ASSERT_EQ(rig.Check(i), 1) << i;
  const auto m = rig.pool->TransitionMetrics();
  EXPECT_EQ(m.dropped, 0u);
  EXPECT_GT(m.failed, 20u);
}

// The SSD has room for 20 objects and DRAM is over its mark: prints what the
// workers cost while they wait for room.
TEST_P(ParallelDemotion, PrintsWhatAFullSsdCosts) {
  const auto [workers, once, trigger] = GetParam();
  Rig rig(/*dram_objects=*/4000, /*ssd_objects=*/20, workers, once, trigger,
          std::chrono::milliseconds(50));
  int i = 0;
  while (i < 3990 && rig.Put(i)) ++i;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const auto before = rig.pool->TransitionMetrics();
  timespec a, b;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &a);
  const auto t = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::seconds(2));
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &b);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  const double cpu = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
  const auto after = rig.pool->TransitionMetrics();
  std::printf("full SSD, %d workers: %.2f cores busy, %.0f tries/s, moved %llu, DRAM %.0f%% full\n",
              workers, cpu / wall, (after.attempted - before.attempted) / wall,
              (unsigned long long)(after.succeeded - before.succeeded),
              100.0 * rig.DramUsed() / rig.dram->Capacity().total_bytes);
}

// Both tiers too small, keys discarded and the pool cleared at random: what is
// found is right, and the tiers account for exactly the keys they hold.
TEST_P(ParallelDemotion, StaysRightAgainstDiscardsAndClears) {
  const auto [workers, once, trigger] = GetParam();
  Rig rig(/*dram_objects=*/48, /*ssd_objects=*/160, workers, once, trigger,
          std::chrono::milliseconds(50));
  constexpr int kKeys = 300;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> wrong{0}, found{0}, puts{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(t);
      while (!stop) {
        if (rig.Put(static_cast<int>(rng() % kKeys))) {
          ++puts;
        } else {
          std::this_thread::yield();
        }
      }
    });
  }
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(100 + t);
      while (!stop) {
        const int r = rig.Check(static_cast<int>(rng() % kKeys));
        if (r < 0) ++wrong;
        if (r == 1) ++found;
      }
    });
  }
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(200 + t);
      while (!stop) {
        std::vector<std::string> keys;
        for (int k = 0; k < 6; ++k) keys.push_back(Key(static_cast<int>(rng() % kKeys)));
        rig.pool->Evict(keys, t == 0 ? PoolEvictMode::kReclaim : PoolEvictMode::kDiscard);
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
    });
  }
  threads.emplace_back([&] {
    while (!stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(350));
      rig.pool->ClearLocal();
      rig.dram->ClearFullSyncAcked();
      rig.ssd->ClearFullSyncAcked();
    }
  });
  std::this_thread::sleep_for(std::chrono::duration<double>(Seconds()));
  stop = true;
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(wrong, 0u);
  EXPECT_GT(found, 0u);
  EXPECT_GT(puts, 0u);
  ASSERT_TRUE(rig.Quiet());
  for (int i = 0; i < kKeys; ++i) EXPECT_GE(rig.Check(i), 0) << i;
  // Nothing leaks: with every key gone both tiers are empty.
  std::vector<std::string> all;
  for (int i = 0; i < kKeys; ++i) all.push_back(Key(i));
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < until &&
         (rig.dram->OwnedKeyCount() != 0 || rig.ssd->OwnedKeyCount() != 0)) {
    rig.pool->Evict(all, PoolEvictMode::kDiscard);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_EQ(rig.dram->OwnedKeyCount(), 0u);
  EXPECT_EQ(rig.ssd->OwnedKeyCount(), 0u);
  EXPECT_EQ(rig.DramUsed(), 0u) << "pages of no key";
  const auto cap = rig.ssd->Capacity();
  EXPECT_EQ(cap.total_bytes, cap.available_bytes);
  EXPECT_EQ(rig.pool->PlacementCount(), 0u);
}

INSTANTIATE_TEST_SUITE_P(Workers, ParallelDemotion,
                         ::testing::Values(Param{1, false, PoolOffloadTrigger::kOnEvict},
                                           Param{8, true, PoolOffloadTrigger::kOnEvict},
                                           Param{8, false, PoolOffloadTrigger::kOnEvict},
                                           Param{8, true, PoolOffloadTrigger::kWatermark},
                                           Param{16, true, PoolOffloadTrigger::kWatermark}));

}  // namespace
}  // namespace mori::umbp
