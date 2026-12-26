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
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/metrics/client_lookup_metrics.h"
#include "umbp/distributed/pool_client.h"

namespace mori::umbp {
namespace {

class RecordingSink : public MetricSink {
 public:
  using Key = std::tuple<std::string, std::string, std::string>;
  void AddCounter(std::string name, std::string help, Labels labels, double delta) override {
    std::string op, phase;
    for (const auto& [k, v] : labels) {
      if (k == "op") op = v;
      if (k == "phase") phase = v;
    }
    if (name == MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL ||
        name == MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL) {
      EXPECT_EQ(labels.size(), 2u);
      EXPECT_TRUE(op == "exists" || op == "contains");
      EXPECT_TRUE(phase == "total" || phase == "local");
      EXPECT_FALSE(help.empty());
    }
    std::lock_guard<std::mutex> lock(mu_);
    counters_[{name, op, phase}] += delta;
    ++writes_;
    cv_.notify_all();
  }
  void SetGauge(std::string, std::string, Labels, double) override {}
  void Observe(std::string, std::string, Labels, const std::vector<double>&, double) override {}
  double Value(const char* name, const char* op, const char* phase) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = counters_.find({name, op, phase});
    return it == counters_.end() ? -1 : it->second;
  }
  bool WaitCalls(const char* op, double expected_total, double expected_local) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [&] {
      const auto total = counters_.find({MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, op, "total"});
      const auto local = counters_.find({MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, op, "local"});
      return total != counters_.end() && local != counters_.end() &&
             total->second >= expected_total && local->second >= expected_local;
    });
  }
  bool WaitForZeroLookupMetrics() {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [&] {
      for (const char* name : {MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL,
                               MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL}) {
        for (const char* op : {"exists", "contains"}) {
          for (const char* phase : {"total", "local"}) {
            const auto it = counters_.find({name, op, phase});
            if (it == counters_.end() || it->second != 0) return false;
          }
        }
      }
      return true;
    });
  }
  void Clear() {
    std::lock_guard<std::mutex> lock(mu_);
    counters_.clear();
    writes_ = 0;
  }
  size_t Writes() const { return writes_; }  // Called after the publishing thread is joined.

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<Key, double> counters_;
  size_t writes_ = 0;
};

void ExpectCounts(RecordingSink& sink, int exists_total, int exists_local, int contains_total,
                  int contains_local) {
  EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, "exists", "total"),
                   exists_total);
  EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, "exists", "local"),
                   exists_local);
  EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, "contains", "total"),
                   contains_total);
  EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, "contains", "local"),
                   contains_local);
}

PoolClientConfig Config(MetricSink* sink = nullptr) {
  PoolClientConfig cfg;
  cfg.master_config.master_address.clear();
  cfg.master_config.node_id = "lookup-test";
  cfg.io_engine.host.clear();  // Real DRAM and local copies; no RDMA listener or GPU required.
  cfg.medium = TierType::DRAM;
  cfg.dram_page_size = 4096;
  cfg.dram.buffer_sizes = {1ULL << 20};
  cfg.cache_remote_fetches = false;
  cfg.metric_sink = sink;
  return cfg;
}

void Seed(PoolClient& client) {
  // Seed the real backend directly so a recording master needs no Put routing.
  auto* backend = client.Backends().Get(TierType::DRAM);
  ASSERT_NE(backend, nullptr);
  auto slots = backend->BatchAllocate({AllocateRequest{"hit", 4096}});
  ASSERT_EQ(slots.size(), 1u);
  ASSERT_EQ(slots[0].outcome, AllocateOutcome::kSuccessAllocated);
  const auto committed = backend->BatchCommit({CommitRequest{slots[0].slot_id, "hit"}});
  ASSERT_EQ(committed.size(), 1u);
  ASSERT_TRUE(committed[0].success);
}

TEST(ClientLookupCounters, FirstPublishDeltasSecondsAndFreshLifecycle) {
  RecordingSink sink;
  const MetricPublisher::Sink destination{
      [&sink](const char* name, const char* help, const MetricLabels& labels, double delta) {
        sink.AddCounter(name, help, labels, delta);
      },
      {}};
  {
    detail::LookupCounters counters[2][2];
    MetricPublisher publisher;
    const auto publish = [&] {
      publisher.Publish("lookup", {}, detail::SampleLookupMetrics(counters), destination);
    };
    publish();
    ExpectCounts(sink, 0, 0, 0, 0);
    EXPECT_EQ(sink.Writes(), 8u);
    for (const char* op : {"exists", "contains"}) {
      for (const char* phase : {"total", "local"}) {
        EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, phase), 0);
      }
    }
    counters[0][0].calls.fetch_add(3);
    counters[0][0].nanos.fetch_add(1250000000);
    publish();
    ExpectCounts(sink, 3, 0, 0, 0);
    EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, "exists", "total"),
                     1.25);
    const auto writes = sink.Writes();
    publish();
    EXPECT_EQ(sink.Writes(), writes);
    counters[0][0].calls.fetch_add(2);
    counters[0][0].nanos.fetch_add(250000000);
    publish();
    ExpectCounts(sink, 5, 0, 0, 0);
    EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, "exists", "total"),
                     1.5);
  }
  detail::LookupCounters fresh[2][2];
  MetricPublisher publisher;
  fresh[0][0].calls.fetch_add(1);
  publisher.Publish("lookup", {}, detail::SampleLookupMetrics(fresh), destination);
  ExpectCounts(sink, 6, 0, 0, 0);
}

TEST(ClientLookupMetrics, MasterlessResultsLabelsEmptyDuplicatesAndWrapper) {
  RecordingSink sink;
  PoolClient client(Config(&sink));
  EXPECT_EQ(client.BatchExists({"hit"}), std::vector<bool>({false}));
  ASSERT_TRUE(client.Init());
  Seed(client);
  ExpectCounts(sink, 0, 0, 0, 0);  // All bounded series exist before the first lookup.
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(client.BatchExists({"hit"}), std::vector<bool>({true}));
  EXPECT_EQ(client.BatchExists({"hit", "miss"}), std::vector<bool>({true, false}));
  EXPECT_EQ(client.BatchExists({"miss"}), std::vector<bool>({false}));
  EXPECT_EQ(client.BatchExists({"hit", "hit", "miss"}), std::vector<bool>({true, true, false}));
  EXPECT_TRUE(client.Exists("hit"));
  EXPECT_EQ(client.BatchContains({"hit", "miss"}), std::vector<bool>({true, false}));
  EXPECT_TRUE(client.BatchExists({}).empty());
  EXPECT_TRUE(client.BatchContains({}).empty());
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  client.Shutdown();  // Production final tick publishes all completed calls.
  ExpectCounts(sink, 5, 5, 1, 1);
  for (const char* op : {"exists", "contains"}) {
    const double total = sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "total");
    const double local = sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "local");
    EXPECT_GE(total, local);
    EXPECT_GE(local, 0);
    EXPECT_LE(total,
              elapsed);  // Also rejects duplicate timing and nanoseconds exported as seconds.
  }
  EXPECT_FALSE(client.Exists("hit"));
  client.Shutdown();
  ExpectCounts(sink, 5, 5, 1, 1);
  ASSERT_TRUE(client.Init());
  EXPECT_EQ(client.BatchContains({"miss"}), std::vector<bool>({false}));
  client.Shutdown();
  ExpectCounts(sink, 5, 5, 2, 2);
}

TEST(ClientLookupMetrics, ReinitSeedsFreshSinkAndPreservesBorrowedOwnership) {
  class BorrowedSink : public RecordingSink {
   public:
    explicit BorrowedSink(bool& destroyed) : destroyed_(destroyed) {}
    ~BorrowedSink() override { destroyed_ = true; }

   private:
    bool& destroyed_;
  };
  bool destroyed = false;
  auto sink = std::make_unique<BorrowedSink>(destroyed);
  {
    PoolClient client(Config(sink.get()));
    ASSERT_TRUE(client.Init());
    EXPECT_FALSE(client.Exists("miss"));
    EXPECT_FALSE(client.Exists("miss"));
    client.Shutdown();
    EXPECT_FALSE(destroyed);
    if (destroyed) {
      sink.release();  // Avoid deleting it twice if PoolClient incorrectly took ownership.
      return;
    }
    ExpectCounts(*sink, 2, 2, 0, 0);

    // Model a fresh metrics destination while reusing this PoolClient and its baselines.
    sink->Clear();
    ASSERT_TRUE(client.Init());
    for (const char* name : {MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL,
                             MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL}) {
      for (const char* op : {"exists", "contains"}) {
        for (const char* phase : {"total", "local"}) {
          EXPECT_DOUBLE_EQ(sink->Value(name, op, phase), 0);
        }
      }
    }
    EXPECT_FALSE(client.Exists("miss"));
    client.Shutdown();
    ExpectCounts(*sink, 1, 1, 0, 0);
  }
  EXPECT_FALSE(destroyed);
  sink.reset();
  EXPECT_TRUE(destroyed);
}

TEST(ClientLookupMetrics, MasterlessRouteFirstHasNoLocalSample) {
  RecordingSink sink;
  auto cfg = Config(&sink);
  cfg.local_first = false;
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  Seed(client);
  EXPECT_FALSE(client.Exists("hit"));  // Preserve the current route-first/masterless behavior.
  EXPECT_EQ(client.BatchContains({"hit"}), std::vector<bool>({false}));
  client.Shutdown();
  ExpectCounts(sink, 1, 0, 1, 0);
  EXPECT_DOUBLE_EQ(sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, "exists", "local"), 0);
}

TEST(ClientLookupMetrics, DisabledCollectionPreservesResults) {
  PoolClient client(Config());
  ASSERT_TRUE(client.Init());
  Seed(client);
  EXPECT_EQ(client.BatchExists({"hit", "miss"}), std::vector<bool>({true, false}));
  EXPECT_EQ(client.BatchContains({"hit", "hit"}), std::vector<bool>({true, true}));
}

TEST(ClientLookupMetrics, ConcurrentLookupsCountBatches) {
  RecordingSink sink;
  PoolClient client(Config(&sink));
  ASSERT_TRUE(client.Init());
  Seed(client);
  constexpr int kThreads = 4, kCalls = 200;
  std::vector<std::thread> threads;
  const auto start = std::chrono::steady_clock::now();
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < kCalls; ++i) {
        EXPECT_EQ(client.BatchExists({"hit", "miss", "hit"}),
                  std::vector<bool>({true, false, true}));
        EXPECT_EQ(client.BatchContains({"hit", "miss"}), std::vector<bool>({true, false}));
      }
    });
  }
  for (auto& thread : threads) thread.join();
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  client.Shutdown();
  ExpectCounts(sink, kThreads * kCalls, kThreads * kCalls, kThreads * kCalls, kThreads * kCalls);
  for (const char* op : {"exists", "contains"}) {
    const double total = sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "total");
    const double local = sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "local");
    EXPECT_GE(total, local);
    EXPECT_LE(total, kThreads * elapsed);
  }
}

TEST(ClientLookupMetrics, PeriodicPublishingShipsOnlyNewCalls) {
  RecordingSink sink;
  PoolClient client(Config(&sink));
  ASSERT_TRUE(client.Init());
  EXPECT_FALSE(client.Exists("miss"));
  ASSERT_TRUE(sink.WaitCalls("exists", 1, 1));
  EXPECT_EQ(client.BatchContains({"miss"}), std::vector<bool>({false}));
  ASSERT_TRUE(sink.WaitCalls("contains", 1, 1));  // A later tick must not re-ship the exists call.
  ExpectCounts(sink, 1, 1, 1, 1);
  client.Shutdown();
  ExpectCounts(sink, 1, 1, 1, 1);
}

TEST(ClientLookupMetrics, ContainsDoesNotLeaseAndExistsStillDoes) {
  RecordingSink sink;
  PoolClient client(Config(&sink));
  ASSERT_TRUE(client.Init());
  Seed(client);
  EXPECT_EQ(client.BatchContains({"hit"}), std::vector<bool>({true}));
  EXPECT_EQ(client.BatchRemove({"hit"}), 1u);
  Seed(client);
  EXPECT_TRUE(client.Exists("hit"));
  EXPECT_EQ(client.BatchRemove({"hit"}), 0u);
  client.Shutdown();
  ExpectCounts(sink, 1, 1, 1, 1);
}

TEST(ClientLookupMetrics, NativeHbmPutLookupAndReadPreserveBytes) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "No GPU";
  RecordingSink sink;
  auto cfg = Config(&sink);
  cfg.medium = TierType::HBM;
  cfg.hbm.device = 0;
  cfg.hbm.buffer_sizes = {1ULL << 20};
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  std::vector<char> payload(4096, 42), readback(4096);
  ASSERT_EQ(client.BatchPut({"hbm-hit"}, {payload.data()}, {payload.size()}),
            std::vector<bool>({true}));
  EXPECT_EQ(client.BatchExists({"hbm-hit", "miss"}), std::vector<bool>({true, false}));
  EXPECT_EQ(client.BatchContains({"hbm-hit"}), std::vector<bool>({true}));
  ASSERT_EQ(client.BatchGet({"hbm-hit"}, {readback.data()}, {readback.size()}),
            std::vector<bool>({true}));
  EXPECT_EQ(readback, payload);
  client.Shutdown();
  ExpectCounts(sink, 1, 1, 1, 1);
}

class LookupMaster : public ::umbp::UMBPMaster::Service {
 public:
  RecordingSink sink;
  std::atomic<int> mode{0};  // success, RPC failure, malformed response
  std::atomic<int> calls{0};
  std::atomic<uint64_t> server_nanos{0};
  std::atomic<int> rpc_count{0};
  grpc::Status RegisterClient(grpc::ServerContext*, const ::umbp::RegisterClientRequest*,
                              ::umbp::RegisterClientResponse* out) override {
    out->set_heartbeat_interval_ms(60000);
    return grpc::Status::OK;
  }
  grpc::Status UnregisterClient(grpc::ServerContext*, const ::umbp::UnregisterClientRequest*,
                                ::umbp::UnregisterClientResponse*) override {
    return grpc::Status::OK;
  }
  grpc::Status Heartbeat(grpc::ServerContext*, const ::umbp::HeartbeatRequest*,
                         ::umbp::HeartbeatResponse* out) override {
    out->set_status(::umbp::CLIENT_STATUS_ALIVE);
    return grpc::Status::OK;
  }
  grpc::Status BatchLookup(grpc::ServerContext*, const ::umbp::BatchLookupRequest* req,
                           ::umbp::BatchLookupResponse* out) override {
    ++calls;
    const auto start = std::chrono::steady_clock::now();
    // Measured server work provides a lower bound independent of sleep thresholds.
    for (int i = 0; i < 10000; ++i) work_.fetch_add(1, std::memory_order_relaxed);
    if (mode == 0)
      for (const auto& key : req->keys()) out->add_found(key == "remote");
    server_nanos.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count());
    return mode == 1 ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "test") : grpc::Status::OK;
  }
  grpc::Status ReportMetrics(grpc::ServerContext*, const ::umbp::ReportMetricsRequest* req,
                             ::umbp::ReportMetricsResponse*) override {
    for (const auto& sample : req->metrics()) {
      MetricSink::Labels labels;
      for (const auto& l : sample.labels()) labels.emplace_back(l.name(), l.value());
      sink.AddCounter(sample.name(), sample.help(), labels, sample.counter_delta());
      if (sample.name() == "mori_umbp_master_client_rpc_latency_seconds") {
        bool lookup = false;
        for (const auto& l : labels)
          if (l.first == "rpc" && l.second == "BatchLookup") lookup = true;
        if (lookup) rpc_count.fetch_add(sample.histogram_aggregate().count());
      }
    }
    return grpc::Status::OK;
  }

 private:
  std::atomic<uint64_t> work_{0};
};

TEST(ClientLookupMetrics, MasterBackedReinitSeedsFreshDestinationWithoutHistory) {
  LookupMaster service;
  grpc::ServerBuilder builder;
  int port = 0;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(&service);
  auto server = builder.BuildAndStart();
  ASSERT_NE(server, nullptr);
  auto cfg = Config();
  cfg.master_config.master_address = "127.0.0.1:" + std::to_string(port);
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  EXPECT_FALSE(client.Exists("miss"));
  EXPECT_FALSE(client.Exists("miss"));
  client.Shutdown();
  ExpectCounts(service.sink, 2, 2, 0, 0);

  service.sink.Clear();
  ASSERT_TRUE(client.Init());
  ASSERT_TRUE(service.sink.WaitForZeroLookupMetrics());
  for (const char* name :
       {MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL, MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL}) {
    for (const char* op : {"exists", "contains"}) {
      for (const char* phase : {"total", "local"}) {
        EXPECT_DOUBLE_EQ(service.sink.Value(name, op, phase), 0);
      }
    }
  }
  EXPECT_FALSE(client.Exists("miss"));
  client.Shutdown();
  ExpectCounts(service.sink, 1, 1, 0, 0);
  server->Shutdown();
}

class ClientLookupRpcTest : public ::testing::TestWithParam<std::tuple<bool, bool, int>> {};
TEST_P(ClientLookupRpcTest, LocalAndRpcPhasesPreservePartialResults) {
  const bool local_first = std::get<0>(GetParam());
  const bool lease = std::get<1>(GetParam());
  const int mode = std::get<2>(GetParam());
  LookupMaster service;
  service.mode = mode;
  grpc::ServerBuilder builder;
  int port = 0;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(&service);
  auto server = builder.BuildAndStart();
  ASSERT_NE(server, nullptr);
  auto cfg = Config();
  cfg.master_config.master_address = "127.0.0.1:" + std::to_string(port);
  cfg.local_first = local_first;
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  Seed(client);
  const auto start = std::chrono::steady_clock::now();
  auto query = [&](std::vector<std::string> keys) {
    return lease ? client.BatchExists(keys) : client.BatchContains(keys);
  };
  EXPECT_EQ(query({"hit", "hit"}), std::vector<bool>(2, local_first));
  EXPECT_EQ(query({"hit", "remote", "miss"}), std::vector<bool>({local_first, mode == 0, false}));
  EXPECT_EQ(query({"remote", "miss"}), std::vector<bool>({mode == 0, false}));
  EXPECT_TRUE(query({}).empty());
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  client.Shutdown();
  const int local_calls = local_first ? 3 : 0;
  ExpectCounts(service.sink, lease ? 3 : 0, lease ? local_calls : 0, lease ? 0 : 3,
               lease ? 0 : local_calls);
  EXPECT_EQ(service.calls, local_first ? 2 : 3);
  EXPECT_EQ(service.rpc_count, service.calls);  // Existing RPC histogram still records once.
  const char* op = lease ? "exists" : "contains";
  const double total =
      service.sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "total");
  const double local =
      service.sink.Value(MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL, op, "local");
  EXPECT_GE(total, local + service.server_nanos.load() * 1e-9);
  EXPECT_LE(total, elapsed);
  server->Shutdown();
}
INSTANTIATE_TEST_SUITE_P(Modes, ClientLookupRpcTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                            ::testing::Range(0, 3)));

}  // namespace
}  // namespace mori::umbp
