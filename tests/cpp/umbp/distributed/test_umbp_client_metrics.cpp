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

// Three test suites:
//
// 1. MasterClientMetricsTest — unit tests for MasterClient::AddCounter,
//    SetGauge, and Observe buffering.  Uses a fake recording server that
//    captures ReportMetrics calls. main() sets the metrics reporting interval
//    to 10ms so buffering semantics can be verified without one-second waits.
//
// 2. PoolClientLocalByteTrackingTest — integration test verifying that a
//    single-node PoolClient reports correct Put/Get byte counts (traffic=local)
//    through the full pipeline: PoolClient → MasterClient buffer →
//    ReportMetrics RPC → MasterServer → Prometheus HTTP endpoint.
//
// 3. MasterReaperMetricsTest — integration test verifying that the master's
//    client count drops when the reaper expires a node that stopped
//    heartbeating without unregistering.
//
// Suites 2 and 3 share RealMasterTest, a MasterServer with a Prometheus port.
//
// main() shortens the independently configured heartbeat and metrics intervals
// before either suite constructs a client.

#include <arpa/inet.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/server_builder.h>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool/policy_config.h"
#include "umbp/distributed/pool_client.h"

namespace mori::umbp {
namespace {

static uint16_t AllocPort() {
  // Bind to :0 and let the kernel pick a free port, then close immediately.
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error("AllocPort socket() failed");
  }
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    throw std::runtime_error("AllocPort bind() failed");
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) != 0) {
    ::close(fd);
    throw std::runtime_error("AllocPort getsockname() failed");
  }
  ::close(fd);
  return ntohs(addr.sin_port);
}

// ============================================================
//  Fake gRPC server that captures ReportMetrics calls.
//  RegisterClient returns a short heartbeat interval; the independent
//  metrics cadence is controlled by UMBP_METRICS_REPORT_INTERVAL_MS in main().
// ============================================================
class RecordingMasterService final : public ::umbp::UMBPMaster::Service {
 public:
  grpc::Status RegisterClient(grpc::ServerContext*, const ::umbp::RegisterClientRequest*,
                              ::umbp::RegisterClientResponse* resp) override {
    resp->set_heartbeat_interval_ms(100);
    return grpc::Status::OK;
  }

  grpc::Status UnregisterClient(grpc::ServerContext*, const ::umbp::UnregisterClientRequest*,
                                ::umbp::UnregisterClientResponse*) override {
    return grpc::Status::OK;
  }

  grpc::Status Heartbeat(grpc::ServerContext*, const ::umbp::HeartbeatRequest*,
                         ::umbp::HeartbeatResponse* resp) override {
    resp->set_status(::umbp::CLIENT_STATUS_ALIVE);
    return grpc::Status::OK;
  }

  grpc::Status ReportMetrics(grpc::ServerContext*, const ::umbp::ReportMetricsRequest* req,
                             ::umbp::ReportMetricsResponse*) override {
    std::lock_guard<std::mutex> lock(mu_);
    requests_.push_back(*req);
    cv_.notify_all();
    return grpc::Status::OK;
  }

  bool WaitForReport(std::chrono::milliseconds timeout = std::chrono::milliseconds(2000)) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, timeout, [this] { return !requests_.empty(); });
  }

  std::vector<::umbp::ReportMetricsRequest> Requests() {
    std::lock_guard<std::mutex> lock(mu_);
    return requests_;
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mu_);
    requests_.clear();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<::umbp::ReportMetricsRequest> requests_;
};

// Flatten all MetricSamples across all captured requests.
static std::vector<::umbp::MetricSample> CollectSamples(
    const std::vector<::umbp::ReportMetricsRequest>& reqs) {
  std::vector<::umbp::MetricSample> out;
  for (const auto& r : reqs)
    for (const auto& s : r.metrics()) out.push_back(s);
  return out;
}

// Sum counter_delta across samples matching name and optional traffic label.
static double SumCounterDelta(const std::vector<::umbp::MetricSample>& samples,
                              const std::string& name, const std::string& traffic = "") {
  double total = 0.0;
  for (const auto& s : samples) {
    if (s.name() != name) continue;
    if (s.value_case() != ::umbp::MetricSample::kCounterDelta) continue;
    if (!traffic.empty()) {
      bool match = false;
      for (const auto& l : s.labels())
        if (l.name() == "traffic" && l.value() == traffic) {
          match = true;
          break;
        }
      if (!match) continue;
    }
    total += s.counter_delta();
  }
  return total;
}

// ============================================================
//  Suite 1: MasterClient metrics API buffering (unit tests)
// ============================================================
class MasterClientMetricsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    service_ = std::make_unique<RecordingMasterService>();

    grpc::ServerBuilder builder;
    int selected_port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &selected_port);
    builder.RegisterService(service_.get());
    server_ = builder.BuildAndStart();
    ASSERT_NE(server_, nullptr);
    ASSERT_GT(selected_port, 0);
    port_ = static_cast<uint16_t>(selected_port);
    address_ = "127.0.0.1:" + std::to_string(port_);

    UMBPMasterClientConfig cfg;
    cfg.node_id = "metrics-test-node";
    cfg.node_address = "127.0.0.1";
    cfg.master_address = address_;
    client_ = std::make_unique<MasterClient>(cfg);

    std::map<TierType, TierCapacity> caps;
    caps[TierType::DRAM] = {1 << 20, 1 << 20};
    auto status = client_->RegisterSelf(caps);
    ASSERT_TRUE(status.ok()) << status.error_message();
  }

  void TearDown() override {
    client_.reset();
    if (server_) {
      server_->Shutdown(std::chrono::system_clock::now() + std::chrono::milliseconds(500));
      server_->Wait();
    }
  }

  uint16_t port_ = 0;
  std::string address_;
  std::unique_ptr<RecordingMasterService> service_;
  std::unique_ptr<grpc::Server> server_;
  std::unique_ptr<MasterClient> client_;
};

// Three AddCounter calls with the same name+labels are accumulated and sent
// as a single delta equal to their sum in the next flush.
TEST_F(MasterClientMetricsTest, AddCounterAccumulatesDeltas) {
  service_->Clear();
  client_->AddCounter("test_counter", "help", {{"traffic", "local"}}, 100.0);
  client_->AddCounter("test_counter", "help", {{"traffic", "local"}}, 200.0);
  client_->AddCounter("test_counter", "help", {{"traffic", "local"}}, 50.0);

  ASSERT_TRUE(service_->WaitForReport(std::chrono::milliseconds(2000)));
  auto samples = CollectSamples(service_->Requests());
  EXPECT_DOUBLE_EQ(SumCounterDelta(samples, "test_counter", "local"), 350.0);
}

// AddCounter calls with different label values produce separate entries.
TEST_F(MasterClientMetricsTest, AddCounterDistinctLabelsAreSeparate) {
  service_->Clear();
  client_->AddCounter("test_bytes", "help", {{"traffic", "local"}}, 1024.0);
  client_->AddCounter("test_bytes", "help", {{"traffic", "remote"}}, 2048.0);

  ASSERT_TRUE(service_->WaitForReport(std::chrono::milliseconds(2000)));
  auto samples = CollectSamples(service_->Requests());
  EXPECT_DOUBLE_EQ(SumCounterDelta(samples, "test_bytes", "local"), 1024.0);
  EXPECT_DOUBLE_EQ(SumCounterDelta(samples, "test_bytes", "remote"), 2048.0);
}

// Multiple SetGauge calls for the same series collapse: only the last value
// is present in the flushed request.
TEST_F(MasterClientMetricsTest, SetGaugeLastWriteWins) {
  service_->Clear();
  client_->SetGauge("test_gauge", "help", {}, 10.0);
  client_->SetGauge("test_gauge", "help", {}, 20.0);
  client_->SetGauge("test_gauge", "help", {}, 30.0);

  ASSERT_TRUE(service_->WaitForReport(std::chrono::milliseconds(2000)));
  auto samples = CollectSamples(service_->Requests());

  int count = 0;
  double last_val = 0.0;
  for (const auto& s : samples) {
    if (s.name() == "test_gauge" && s.value_case() == ::umbp::MetricSample::kGaugeValue) {
      last_val = s.gauge_value();
      ++count;
    }
  }
  EXPECT_EQ(count, 1) << "Three SetGauge calls must collapse to one sample";
  EXPECT_DOUBLE_EQ(last_val, 30.0);
}

// Observe flushes a histogram_aggregate with correct bounds, count, sum, and
// cumulative bucket_counts.  For value=3.5 against bounds {1, 5, 10} the
// cumulative encoding is {0, 1, 1} (3.5 falls into the bucket le=5 and
// every bucket whose upper bound >= 3.5 gets +1).
TEST_F(MasterClientMetricsTest, ObserveHistogramFlushed) {
  service_->Clear();
  client_->Observe("test_hist", "help", {}, {1.0, 5.0, 10.0}, 3.5);

  ASSERT_TRUE(service_->WaitForReport(std::chrono::milliseconds(2000)));
  auto samples = CollectSamples(service_->Requests());

  bool found = false;
  for (const auto& s : samples) {
    if (s.name() == "test_hist" && s.value_case() == ::umbp::MetricSample::kHistogramAggregate) {
      const auto& a = s.histogram_aggregate();
      ASSERT_EQ(a.bounds_size(), 3);
      EXPECT_DOUBLE_EQ(a.bounds(0), 1.0);
      EXPECT_DOUBLE_EQ(a.bounds(1), 5.0);
      EXPECT_DOUBLE_EQ(a.bounds(2), 10.0);
      ASSERT_EQ(a.bucket_counts_size(), 3);
      EXPECT_EQ(a.bucket_counts(0), 0u);
      EXPECT_EQ(a.bucket_counts(1), 1u);
      EXPECT_EQ(a.bucket_counts(2), 1u);
      EXPECT_EQ(a.count(), 1u);
      EXPECT_DOUBLE_EQ(a.sum(), 3.5);
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found) << "histogram_aggregate sample not found in flushed request";
}

// Every ReportMetrics request must carry the client's own node_id so the
// master can inject it as the Prometheus "node" label.
TEST_F(MasterClientMetricsTest, NodeIdSetInRequest) {
  service_->Clear();
  client_->AddCounter("probe_counter", "help", {}, 1.0);

  ASSERT_TRUE(service_->WaitForReport(std::chrono::milliseconds(2000)));
  for (const auto& req : service_->Requests()) {
    EXPECT_EQ(req.node_id(), "metrics-test-node");
  }
}

// ============================================================
//  Suite 2: PoolClient local-path byte tracking (integration)
//  Uses a real MasterServer with Prometheus metrics port.
//  UMBP_HEARTBEAT_TTL_SEC=1 (set in main) → ≈500ms flush interval.
// ============================================================

static std::string FetchPrometheusMetrics(int port) {
  int sock = ::socket(AF_INET, SOCK_STREAM, 0);
  if (sock < 0) return "";
  struct timeval tv{3, 0};
  ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(sock);
    return "";
  }
  const char* req = "GET /metrics HTTP/1.0\r\nHost: localhost\r\n\r\n";
  ::send(sock, req, strlen(req), 0);
  std::string resp;
  char buf[8192];
  ssize_t n;
  while ((n = ::recv(sock, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
  ::close(sock);
  return resp;
}

// Scan Prometheus text for a line matching name and label_substr.
// Returns the trailing numeric value, or -1.0 if not found.
static double ParseMetricValue(const std::string& body, const std::string& name,
                               const std::string& label_substr) {
  size_t pos = 0;
  while (pos < body.size()) {
    size_t nl = body.find('\n', pos);
    std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
    pos = (nl == std::string::npos) ? body.size() : nl + 1;
    if (line.empty() || line.front() == '#') continue;
    if (line.find(name) == std::string::npos) continue;
    if (!label_substr.empty() && line.find(label_substr) == std::string::npos) continue;
    size_t sp = line.rfind(' ');
    if (sp == std::string::npos) continue;
    try {
      return std::stod(line.substr(sp + 1));
    } catch (...) {
    }
  }
  return -1.0;
}

constexpr size_t kLocalPageSize = 4096;
constexpr size_t kLocalBufSize = 8 << 20;

// A real MasterServer with a Prometheus port, run on its own thread. Fixtures
// adjust its configuration through ConfigureMaster().
class RealMasterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The master's gRPC port is requested as 0 and read back, so it is never
    // reserved and released. metrics_port_ cannot be: MasterServerConfig takes
    // it as a number, treats 0 as "no metrics server", and exposes no accessor
    // for what it bound. Losing AllocPort's reserve-close-rebind race throws
    // inside MetricsServer's constructor on the Run() thread, which is
    // std::terminate rather than a test failure, so retry the whole server on
    // a fresh port instead.
    constexpr int kMaxAttempts = 8;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
      metrics_port_ = AllocPort();

      MasterServerConfig master_cfg;
      // Short TTL so the recommended heartbeat/metrics interval is ≈100ms.
      master_cfg.registry_config.heartbeat_ttl = std::chrono::seconds(1);
      master_cfg.listen_address = "0.0.0.0:0";
      master_cfg.metrics_port = metrics_port_;
      ConfigureMaster(&master_cfg);
      master_ = std::make_unique<MasterServer>(std::move(master_cfg));
      run_failed_.store(false);
      server_thread_ = std::thread([this] {
        try {
          master_->Run();
        } catch (const std::exception&) {
          run_failed_.store(true);
        }
      });

      // Wait for the assigned port rather than sleeping a fixed interval and
      // hoping: it has to be read back anyway, and it is only non-zero once the
      // server is actually listening.
      bool ready = false;
      for (int i = 0; i < 500; ++i) {
        if (master_->GetBoundPort() != 0) {
          ready = true;
          break;
        }
        if (run_failed_.load()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (ready && !run_failed_.load()) break;

      master_->Shutdown();
      if (server_thread_.joinable()) server_thread_.join();
      master_.reset();
    }
    ASSERT_NE(master_, nullptr);
    ASSERT_FALSE(run_failed_.load()) << "MasterServer::Run() kept failing to bind a metrics port";
    ASSERT_NE(master_->GetBoundPort(), 0);
    master_port_ = static_cast<uint16_t>(master_->GetBoundPort());
  }

  // Lets a fixture change the master's configuration before it starts.
  virtual void ConfigureMaster(MasterServerConfig* /*config*/) {}

  void TearDown() override {
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
  }

  std::string MasterAddress() const { return "localhost:" + std::to_string(master_port_); }

  uint16_t master_port_ = 0;
  uint16_t metrics_port_ = 0;
  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  std::atomic<bool> run_failed_{false};
};

class PoolClientLocalByteTrackingTest : public RealMasterTest {
 protected:
  void SetUp() override {
    src_ = std::malloc(kLocalPageSize);
    dst_ = std::malloc(kLocalPageSize);
    ASSERT_NE(src_, nullptr);
    ASSERT_NE(dst_, nullptr);
    std::memset(src_, 0xAB, kLocalPageSize);
    std::memset(dst_, 0, kLocalPageSize);

    RealMasterTest::SetUp();
    if (HasFatalFailure()) return;

    PoolClientConfig cfg;
    cfg.master_config.node_id = "node-local";
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = MasterAddress();
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.dram_page_size = kLocalPageSize;
    ConfigureClient(&cfg);
    client_ = std::make_unique<PoolClient>(std::move(cfg));
    ASSERT_TRUE(client_->Init());
  }

  // Lets a fixture put a richer topology behind the same master bring-up. The
  // base case is the one flat DRAM backend the byte-tracking tests expect.
  virtual void ConfigureClient(PoolClientConfig* config) {
    config->dram.buffer_sizes = {kLocalBufSize};
  }

  void TearDown() override {
    if (client_) client_->Shutdown();
    RealMasterTest::TearDown();
    std::free(src_);
    std::free(dst_);
  }

  void* src_ = nullptr;
  void* dst_ = nullptr;
  std::unique_ptr<PoolClient> client_;
};

// Single-node Put + Get: both must appear as local traffic in Prometheus.
// With UMBP_HEARTBEAT_TTL_SEC=1, the flush interval is ≈500ms; sleeping 1.5s
// ensures at least one complete flush cycle.
TEST_F(PoolClientLocalByteTrackingTest, LocalPutGetBytesCounted) {
  const std::string key = "metric-tracking-key";

  ASSERT_TRUE(client_->Put(key, src_, kLocalPageSize));
  ASSERT_TRUE(client_->Get(key, dst_, kLocalPageSize));

  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  std::string body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty()) << "Could not fetch Prometheus metrics from port " << metrics_port_;

  double put_outbound_local =
      ParseMetricValue(body, "mori_umbp_client_outbound_put_bytes_total", "local");
  double get_outbound_local =
      ParseMetricValue(body, "mori_umbp_client_outbound_get_bytes_total", "local");
  double put_inbound_local =
      ParseMetricValue(body, "mori_umbp_client_inbound_put_bytes_total", "local");
  double get_inbound_local =
      ParseMetricValue(body, "mori_umbp_client_inbound_get_bytes_total", "local");

  auto parse_hist_sum = [&](const std::string& name, const std::string& traffic) {
    return ParseMetricValue(body, name + "_sum", "traffic=\"" + traffic + "\"");
  };
  auto parse_hist_count = [&](const std::string& name, const std::string& traffic) {
    return ParseMetricValue(body, name + "_count", "traffic=\"" + traffic + "\"");
  };

  EXPECT_GE(put_outbound_local, static_cast<double>(kLocalPageSize))
      << "Expected >= " << kLocalPageSize << " local outbound put bytes; Prometheus shows "
      << put_outbound_local;
  EXPECT_GE(put_inbound_local, static_cast<double>(kLocalPageSize))
      << "Expected >= " << kLocalPageSize << " local inbound put bytes; Prometheus shows "
      << put_inbound_local;

  EXPECT_GE(get_outbound_local, static_cast<double>(kLocalPageSize))
      << "Expected >= " << kLocalPageSize << " local outbound get bytes; Prometheus shows "
      << get_outbound_local;
  EXPECT_GE(get_inbound_local, static_cast<double>(kLocalPageSize))
      << "Expected >= " << kLocalPageSize << " local inbound get bytes; Prometheus shows "
      << get_inbound_local;

  const double batch_put_local_sum =
      parse_hist_sum("mori_umbp_client_batch_put_bandwidth_gibps", "local");
  const double batch_put_local_count =
      parse_hist_count("mori_umbp_client_batch_put_bandwidth_gibps", "local");
  const double batch_get_local_sum =
      parse_hist_sum("mori_umbp_client_batch_get_bandwidth_gibps", "local");
  const double batch_get_local_count =
      parse_hist_count("mori_umbp_client_batch_get_bandwidth_gibps", "local");

  EXPECT_GT(batch_put_local_sum, 0.0)
      << "Expected local batch-put bandwidth sum > 0; Prometheus shows " << batch_put_local_sum;
  EXPECT_GT(batch_put_local_count, 0.0)
      << "Expected local batch-put bandwidth count > 0; Prometheus shows " << batch_put_local_count;
  EXPECT_GT(batch_get_local_sum, 0.0)
      << "Expected local batch-get bandwidth sum > 0; Prometheus shows " << batch_get_local_sum;
  EXPECT_GT(batch_get_local_count, 0.0)
      << "Expected local batch-get bandwidth count > 0; Prometheus shows " << batch_get_local_count;

  // Single-node setup must not move any remote bytes.  The remote series
  // exist from startup at zero (so a first remote transfer is an increment
  // Prometheus can see), and must still read zero here.
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_outbound_put_bytes_total", "remote"), 0.0)
      << "Unexpected remote outbound put bytes in single-node setup";
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_outbound_get_bytes_total", "remote"), 0.0)
      << "Unexpected remote outbound get bytes in single-node setup";
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_inbound_put_bytes_total", "remote"), 0.0)
      << "Unexpected remote inbound put bytes in single-node setup";
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_inbound_get_bytes_total", "remote"), 0.0)
      << "Unexpected remote inbound get bytes in single-node setup";

  EXPECT_EQ(parse_hist_sum("mori_umbp_client_batch_put_bandwidth_gibps", "remote"), -1.0)
      << "Unexpected remote batch-put bandwidth series in single-node setup";
  EXPECT_EQ(parse_hist_sum("mori_umbp_client_batch_get_bandwidth_gibps", "remote"), -1.0)
      << "Unexpected remote batch-get bandwidth series in single-node setup";
}

// The ranged siblings get their OWN histograms, and the reason they are worth a
// test is that they are the only bandwidth series with early returns between
// the first byte and the observation: a batch served entirely from the local
// medium returns before the remote phase exists.  If ScopedBatchBandwidth ever
// stops covering that path, the tree-connector panels silently render empty
// while ranged I/O runs at full rate.
TEST_F(PoolClientLocalByteTrackingTest, LocalRangedPutGetBandwidthCounted) {
  const std::string key = "ranged-metric-key";
  constexpr size_t kHalf = kLocalPageSize / 2;

  // A put must TILE its object; a get may take any subset.
  const std::vector<std::vector<const void*>> put_srcs = {
      {src_, static_cast<const char*>(src_) + kHalf}};
  const std::vector<std::vector<size_t>> put_sizes = {{kHalf, kHalf}};
  const std::vector<std::vector<size_t>> put_offsets = {{0, kHalf}};
  ASSERT_TRUE(
      client_->BatchPutRanges({key}, {kLocalPageSize}, put_srcs, put_sizes, put_offsets).front());

  const std::vector<std::vector<void*>> get_dsts = {{dst_}};
  const std::vector<std::vector<size_t>> get_sizes = {{kHalf}};
  const std::vector<std::vector<size_t>> get_offsets = {{kHalf}};
  ASSERT_TRUE(client_->BatchGetRanges({key}, get_dsts, get_sizes, get_offsets).front());
  EXPECT_EQ(std::memcmp(dst_, static_cast<const char*>(src_) + kHalf, kHalf), 0)
      << "Ranged get did not return the bytes the ranged put committed";

  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  const std::string body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty()) << "Could not fetch Prometheus metrics from port " << metrics_port_;

  auto hist = [&](const std::string& name, const std::string& suffix, const std::string& traffic) {
    return ParseMetricValue(body, name + suffix, "traffic=\"" + traffic + "\"");
  };

  for (const char* name : {"mori_umbp_client_batch_put_ranges_bandwidth_gibps",
                           "mori_umbp_client_batch_get_ranges_bandwidth_gibps"}) {
    EXPECT_GT(hist(name, "_sum", "local"), 0.0)
        << "Expected local " << name << " sum > 0; Prometheus shows "
        << hist(name, "_sum", "local");
    EXPECT_GT(hist(name, "_count", "local"), 0.0)
        << "Expected local " << name << " count > 0; Prometheus shows "
        << hist(name, "_count", "local");
    EXPECT_EQ(hist(name, "_sum", "remote"), -1.0)
        << "Unexpected remote " << name << " series in single-node setup";
  }

  // Distinct series from the whole-object families: a ranged call moves a
  // subset, so folding them together would make bytes-per-call meaningless.
  EXPECT_EQ(hist("mori_umbp_client_batch_get_bandwidth_gibps", "_count", "local"), -1.0)
      << "Ranged get leaked into the whole-object BatchGet bandwidth histogram";
}

// End-to-end proof that the refactored data plane is still wired to Prometheus:
// a Put and a Get on the live path must show up as the GENERIC backend and
// transfer series, carrying the medium and the engine as labels.
//
// This is the test that fails if someone unwires the instrumentation decorator
// in PoolClient::Init, or reintroduces medium-specific metric names — either of
// which leaves the dashboard rendering an empty panel while the system runs
// perfectly, which is exactly how the SSD panels ended up dead.
TEST_F(PoolClientLocalByteTrackingTest, BackendAndTransferSeriesReachPrometheus) {
  ASSERT_TRUE(client_->Put("generic-metrics-key", src_, kLocalPageSize));
  ASSERT_TRUE(client_->Get("generic-metrics-key", dst_, kLocalPageSize));

  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  const std::string body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty()) << "Could not fetch Prometheus metrics from port " << metrics_port_;

  // ParseMetricValue matches ONE substring, and label order in the rendered
  // line follows insertion order (node, tags, source labels, sample labels), so
  // match every label independently rather than betting on that order.
  auto value_with = [&body](const std::string& name,
                            const std::vector<std::string>& label_substrs) -> double {
    size_t pos = 0;
    while (pos < body.size()) {
      const size_t nl = body.find('\n', pos);
      const std::string line =
          body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
      pos = (nl == std::string::npos) ? body.size() : nl + 1;
      if (line.empty() || line.front() == '#') continue;
      if (line.rfind(name, 0) != 0) continue;  // metric name starts the line
      bool all = true;
      for (const auto& sub : label_substrs) {
        if (line.find(sub) == std::string::npos) {
          all = false;
          break;
        }
      }
      if (!all) continue;
      const size_t sp = line.rfind(' ');
      if (sp == std::string::npos) continue;
      try {
        return std::stod(line.substr(sp + 1));
      } catch (...) {
      }
    }
    return -1.0;
  };

  // The medium and named backend instance are labels on shared metric names.
  // Legacy one-backend configuration lowers to the stable instance name
  // "dram"; explicit multi-backend policies use their configured names.
  const std::vector<std::string> dram = {"tier=\"DRAM\"", "backend=\"dram\""};

  auto with = [&dram](std::vector<std::string> extra) {
    std::vector<std::string> out = dram;
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
  };

  EXPECT_GE(value_with("mori_umbp_backend_ops_total", with({"op=\"allocate\"", "status=\"ok\""})),
            1.0)
      << "no allocate recorded for the live medium";
  EXPECT_GE(value_with("mori_umbp_backend_ops_total", with({"op=\"commit\"", "status=\"ok\""})),
            1.0);
  EXPECT_GE(value_with("mori_umbp_backend_ops_total", with({"op=\"resolve\"", "status=\"ok\""})),
            1.0);
  EXPECT_GE(value_with("mori_umbp_backend_bytes_total", with({"op=\"commit\""})),
            static_cast<double>(kLocalPageSize));
  EXPECT_GE(value_with("mori_umbp_backend_bytes_total", with({"op=\"resolve\""})),
            static_cast<double>(kLocalPageSize));
  EXPECT_GE(value_with("mori_umbp_backend_batches_total", with({"op=\"commit\""})), 1.0);
  EXPECT_GT(value_with("mori_umbp_backend_op_seconds_total", with({"op=\"commit\""})), 0.0);

  // The transfer layer, charged to whichever engine carried the plans.  Both
  // endpoints are on this node, so the local engine took them.
  EXPECT_GE(value_with("mori_umbp_transfer_bytes_total",
                       {"engine=\"LocalCopyEngine\"", "direction=\"local\""}),
            static_cast<double>(kLocalPageSize));
  EXPECT_GE(value_with("mori_umbp_transfer_ops_total",
                       {"engine=\"LocalCopyEngine\"", "direction=\"local\"", "status=\"ok\""}),
            1.0);

  // Nothing may be published under a name that spells the medium: such a metric
  // needs its own panel, and one panel per medium is the arrangement the single
  // dashboard replaced.
  EXPECT_EQ(body.find("mori_umbp_dram_"), std::string::npos);
  EXPECT_EQ(body.find("mori_umbp_ssd_"), std::string::npos);
  EXPECT_EQ(body.find("mori_umbp_hbm_"), std::string::npos);
}

// Verifies that the four per-(node,tier) capacity gauges (total / available /
// used / utilization_ratio) reach Prometheus via the heartbeat path, and that
// available/used/utilization react to an allocation.
TEST_F(PoolClientLocalByteTrackingTest, TierCapacityGaugesPublished) {
  // First heartbeat must reach the master so the allocator snapshot lands in
  // ClientRecord.tier_capacities and the gauges fire.
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  std::string body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty()) << "Could not fetch Prometheus metrics from port " << metrics_port_;

  // Prometheus text exposition rounds doubles to ~6 significant digits, so an
  // 8 MiB byte count round-trips with up to ~10-byte error.  Tolerances below
  // are sized accordingly.
  const std::string dram_label = "tier=\"DRAM\"";
  const double total0 = ParseMetricValue(body, "mori_umbp_client_capacity_total_bytes", dram_label);
  const double avail0 =
      ParseMetricValue(body, "mori_umbp_client_capacity_available_bytes", dram_label);
  const double used0 = ParseMetricValue(body, "mori_umbp_client_capacity_used_bytes", dram_label);
  const double util0 =
      ParseMetricValue(body, "mori_umbp_client_capacity_utilization_ratio", dram_label);

  // All four gauges must be present (-1.0 sentinel = not found in scrape).
  ASSERT_GE(total0, 0.0) << "capacity_total_bytes missing from /metrics";
  ASSERT_GE(avail0, 0.0) << "capacity_available_bytes missing from /metrics";
  ASSERT_GE(used0, 0.0) << "capacity_used_bytes missing from /metrics";
  ASSERT_GE(util0, 0.0) << "capacity_utilization_ratio missing from /metrics";

  // Pristine state: nothing allocated yet.  Exact zero round-trips losslessly;
  // total/available are at buf-size scale, so allow %g rounding slack.
  EXPECT_NEAR(total0, static_cast<double>(kLocalBufSize), 16.0);
  EXPECT_NEAR(avail0, static_cast<double>(kLocalBufSize), 16.0);
  EXPECT_EQ(used0, 0.0);
  EXPECT_EQ(util0, 0.0);

  // Allocate one page via Put; the next heartbeat must reflect the drop.
  ASSERT_TRUE(client_->Put("capacity-metric-key", src_, kLocalPageSize));
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty());

  const double total1 = ParseMetricValue(body, "mori_umbp_client_capacity_total_bytes", dram_label);
  const double avail1 =
      ParseMetricValue(body, "mori_umbp_client_capacity_available_bytes", dram_label);
  const double used1 = ParseMetricValue(body, "mori_umbp_client_capacity_used_bytes", dram_label);
  const double util1 =
      ParseMetricValue(body, "mori_umbp_client_capacity_utilization_ratio", dram_label);

  EXPECT_NEAR(total1, total0, 16.0) << "total must not change after Put";
  EXPECT_LT(avail1, avail0) << "available must drop after allocating a page";
  EXPECT_GT(used1, 0.0) << "used must be positive after allocating a page";
  EXPECT_GT(util1, 0.0);
  EXPECT_LT(util1, 1.0);
  // Invariants the gauge formulas guarantee.  Tolerances absorb %g rounding.
  EXPECT_NEAR(used1 + avail1, total1, 16.0) << "used + available must equal total";
  EXPECT_NEAR(util1, used1 / total1, 1e-3) << "utilization must equal used / total";
}

// Two DRAM backends in different logical tiers, which is the case the
// per-medium gauges cannot describe: both are tier="DRAM", so they land on one
// series and the hierarchy is unreadable.
class PoolClientLogicalTierMetricsTest : public PoolClientLocalByteTrackingTest {
 protected:
  static constexpr uint64_t kHotBytes = 1ULL << 20;
  static constexpr uint64_t kColdBytes = 4ULL << 20;

  void ConfigureClient(PoolClientConfig* config) override {
    static constexpr char kPolicy[] = R"json({
      "schema_version": 1,
      "entry_tier": "hot",
      "backends": {
        "dram_hot": {"type": "dram", "capacity": "1MiB"},
        "dram_cold": {"type": "dram", "capacity": "4MiB"}
      },
      "tiers": [
        {
          "name": "hot",
          "backends": {"dram_hot": 100},
          "offload_to": ["cold"],
          "offload_trigger": "watermark",
          "high_watermark": 0.9,
          "low_watermark": 0.7
        },
        {"name": "cold", "backends": {"dram_cold": 100}, "promote_trigger": "on_read"}
      ]
    })json";
    auto loaded = LoadBackendPolicyJson(kPolicy);
    ASSERT_TRUE(loaded.ok()) << loaded.error;
    std::string error;
    ASSERT_TRUE(ApplyBackendPolicy(*loaded.config, config, &error)) << error;
  }
};

// Each logical tier has to reach Prometheus as its own series, carrying the
// name the policy gave it. Without this a two-DRAM-tier policy publishes one
// tier="DRAM" series holding the sum, which cannot answer where a key sits, or
// whether a drain reached its low watermark, or which tiers take new PUTs.
TEST_F(PoolClientLogicalTierMetricsTest, PublishesCapacityPerLogicalTier) {
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  const std::string body = FetchPrometheusMetrics(metrics_port_);
  ASSERT_FALSE(body.empty()) << "Could not fetch Prometheus metrics from port " << metrics_port_;

  const std::string hot = "logical_tier=\"hot\"";
  const std::string cold = "logical_tier=\"cold\"";
  const double hot_total =
      ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_total_bytes", hot);
  const double cold_total =
      ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_total_bytes", cold);
  ASSERT_GE(hot_total, 0.0) << "hot tier missing from /metrics";
  ASSERT_GE(cold_total, 0.0) << "cold tier missing from /metrics";

  // Cold is its own backends' sum. The entry tier is not: its capacity covers
  // everything a PUT addressed to it can spill into, because that is what the
  // router needs. Pinning both shapes keeps the difference from being read as
  // one tier's occupancy.
  EXPECT_NEAR(cold_total, static_cast<double>(kColdBytes), 16.0);
  EXPECT_NEAR(hot_total, static_cast<double>(kHotBytes + kColdBytes), 16.0)
      << "entry tier capacity should aggregate every offload-reachable tier";

  for (const std::string& tier : {hot, cold}) {
    const double avail =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_available_bytes", tier);
    const double used =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_used_bytes", tier);
    const double total =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_total_bytes", tier);
    const double util =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_capacity_utilization_ratio", tier);
    const double eligible =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_put_eligible", tier);
    const double peak =
        ParseMetricValue(body, "mori_umbp_client_logical_tier_peak_member_utilization_ratio", tier);
    ASSERT_GE(avail, 0.0) << tier << " available missing";
    ASSERT_GE(used, 0.0) << tier << " used missing";
    ASSERT_GE(util, 0.0) << tier << " utilization missing";
    ASSERT_GE(eligible, 0.0) << tier << " put_eligible missing";
    // The watermark comparison reads this one, so its absence is what made a
    // drain unobservable even with the aggregate gauges present.
    ASSERT_GE(peak, 0.0) << tier << " peak_member_utilization missing";
    EXPECT_LE(peak, 1.0);
    EXPECT_NEAR(used + avail, total, 16.0);
    EXPECT_NEAR(util, used / total, 1e-3);
  }

  // Only the entry tier takes new PUTs; cold is reachable by offload alone.
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_logical_tier_put_eligible", hot), 1.0);
  EXPECT_EQ(ParseMetricValue(body, "mori_umbp_client_logical_tier_put_eligible", cold), 0.0);
}

// ============================================================
//  Suite 3: master client count after a reaper expiry (integration)
//  Uses a real MasterServer with Prometheus metrics port.
// ============================================================

class MasterReaperMetricsTest : public RealMasterTest {
 protected:
  // Expire a node 2 s after its last heartbeat and erase it 1 s after that,
  // checked every second.
  void ConfigureMaster(MasterServerConfig* config) override {
    config->registry_config.max_missed_heartbeats = 2;
    config->registry_config.reaper_interval = std::chrono::seconds(1);
    config->registry_config.expired_client_retention = std::chrono::seconds(1);
  }

  std::unique_ptr<MasterClient> Register(const std::string& node_id) {
    UMBPMasterClientConfig cfg;
    cfg.node_id = node_id;
    cfg.node_address = "127.0.0.1";
    cfg.master_address = MasterAddress();
    auto client = std::make_unique<MasterClient>(cfg);
    auto status = client->RegisterSelf({{TierType::DRAM, {1 << 20, 1 << 20}}});
    EXPECT_TRUE(status.ok()) << status.error_message();
    return client;
  }

  double ClientCount() const {
    return ParseMetricValue(FetchPrometheusMetrics(metrics_port_), "mori_umbp_client_count", "");
  }

  // Whether /metrics still exports any series labelled node=<node_id>.
  bool Exported(const std::string& node_id) const {
    return FetchPrometheusMetrics(metrics_port_).find("node=\"" + node_id + "\"") !=
           std::string::npos;
  }

  // Requests a MasterClient would not send as they are (it re-registers when
  // the master answers UNKNOWN), straight through the master's gRPC stub.
  std::unique_ptr<::umbp::UMBPMaster::Stub> Stub() const {
    return ::umbp::UMBPMaster::NewStub(
        grpc::CreateChannel(MasterAddress(), grpc::InsecureChannelCredentials()));
  }

  // A heartbeat carrying everything the master turns into node state: capacity,
  // a live-key count, an event and the peer-driven eviction flag.
  ::umbp::HeartbeatResponse Heartbeat(const std::string& node_id, bool full_sync) const {
    ::umbp::HeartbeatRequest req;
    req.set_node_id(node_id);
    req.set_is_full_sync(full_sync);
    req.set_peer_driven_eviction(true);
    auto* cap = req.add_tier_capacities();
    cap->set_tier(::umbp::TIER_DRAM);
    cap->set_total_capacity_bytes(1 << 20);
    cap->set_available_capacity_bytes(1 << 20);
    auto* count = req.add_tier_kv_counts();
    count->set_tier(::umbp::TIER_DRAM);
    count->set_count(1);
    ::umbp::HeartbeatResponse resp;
    grpc::ClientContext ctx;
    const auto status = Stub()->Heartbeat(&ctx, req, &resp);
    EXPECT_TRUE(status.ok()) << status.error_message();
    return resp;
  }

  void ReportGauge(const std::string& node_id) const {
    ::umbp::ReportMetricsRequest req;
    req.set_node_id(node_id);
    auto* sample = req.add_metrics();
    sample->set_name("mori_umbp_test_gauge");
    sample->set_help("test");
    sample->set_gauge_value(1);
    ::umbp::ReportMetricsResponse resp;
    grpc::ClientContext ctx;
    const auto status = Stub()->ReportMetrics(&ctx, req, &resp);
    EXPECT_TRUE(status.ok()) << status.error_message();
  }

  void TearDown() override {
    // Clients unregister on destruction, which needs the master still up.
    clients_.clear();
    RealMasterTest::TearDown();
  }

  std::vector<std::unique_ptr<MasterClient>> clients_;
};

// A server that dies without unregistering (OOM kill, lost node) is expired by
// the reaper; mori_umbp_client_count must count it out then, not only on a
// graceful UnregisterClient.
TEST_F(MasterReaperMetricsTest, ReaperExpiryUpdatesClientCount) {
  clients_.push_back(Register("stays"));
  clients_.push_back(Register("crashes"));
  clients_[0]->StartHeartbeat();  // "crashes" never heartbeats
  EXPECT_EQ(ClientCount(), 2.0);

  double count = -1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline && (count = ClientCount()) != 1.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  EXPECT_EQ(count, 1.0) << "the expired server is still counted";
}

// With a new node id on every server start, each crash used to leave its
// capacity series behind for good. Once the expired node's retention runs out
// the master erases it and stops exporting it; a live node keeps its series.
TEST_F(MasterReaperMetricsTest, ErasedNodeIsNoLongerExported) {
  clients_.push_back(Register("stays"));
  clients_.push_back(Register("crashes"));
  clients_[0]->StartHeartbeat();
  ASSERT_TRUE(Exported("crashes"));

  bool exported = true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
  while (std::chrono::steady_clock::now() < deadline && (exported = Exported("crashes"))) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  EXPECT_FALSE(exported) << "the erased node's series are still exported";
  EXPECT_TRUE(Exported("stays"));
}

// A server that shuts down cleanly unregisters; its series go at once and do
// not come back. The client's metrics thread is still running here (it stops
// only on destruction) and reports the unregister RPC's own latency under
// node="leaves" within one 10 ms interval; the master must drop that report.
TEST_F(MasterReaperMetricsTest, UnregisteredNodeIsNoLongerExported) {
  clients_.push_back(Register("leaves"));
  ASSERT_TRUE(Exported("leaves"));
  ASSERT_TRUE(clients_[0]->UnregisterSelf().ok());
  for (int i = 0; i < 10; ++i) {
    EXPECT_FALSE(Exported("leaves")) << "after " << i * 100 << " ms";
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

// A node the master has no record of (never registered, unregistered, or
// erased) gets UNKNOWN for its heartbeats and must not gain series from them or
// from its metric reports: nothing would ever remove those.
TEST_F(MasterReaperMetricsTest, NodeTheMasterDoesNotKnowIsNotExported) {
  EXPECT_EQ(Heartbeat("ghost", /*full_sync=*/false).status(), ::umbp::CLIENT_STATUS_UNKNOWN);
  EXPECT_EQ(Heartbeat("ghost", /*full_sync=*/true).status(), ::umbp::CLIENT_STATUS_UNKNOWN);
  ReportGauge("ghost");
  EXPECT_FALSE(Exported("ghost"));
}

// Writers other than heartbeats and reports also label series with a node id
// the master may not know, e.g. a rejected external-KV report. Nothing ever
// removed those either.
TEST_F(MasterReaperMetricsTest, UnknownNodeSeriesFromOtherWritersAreSweptAway) {
  ::umbp::ReportExternalKvBlocksRequest req;
  req.set_node_id("stranger");
  req.add_hashes("h1");
  req.set_tier(::umbp::TIER_DRAM);
  ::umbp::ReportExternalKvBlocksResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(Stub()->ReportExternalKvBlocks(&ctx, req, &resp).ok());

  bool exported = true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline && (exported = Exported("stranger"))) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  EXPECT_FALSE(exported) << "series for a node the master does not know are never removed";
}

// Long enough a retention that an expired node is still there to come back.
class MasterRevivalMetricsTest : public MasterReaperMetricsTest {
 protected:
  void ConfigureMaster(MasterServerConfig* config) override {
    MasterReaperMetricsTest::ConfigureMaster(config);
    config->registry_config.expired_client_retention = std::chrono::seconds(60);
  }
};

// The reaper counts an expired node out; a full-sync heartbeat revives its
// record, and the count must take it back in.
TEST_F(MasterRevivalMetricsTest, NodeRevivedByFullSyncIsCountedAgain) {
  clients_.push_back(Register("returns"));  // never heartbeats on its own
  ASSERT_EQ(ClientCount(), 1.0);
  double count = -1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline && (count = ClientCount()) != 0.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  ASSERT_EQ(count, 0.0) << "the node was never expired";

  EXPECT_EQ(Heartbeat("returns", /*full_sync=*/true).status(), ::umbp::CLIENT_STATUS_ALIVE);
  EXPECT_EQ(ClientCount(), 1.0) << "the revived node is not counted";
}

// A node the reaper expired is still on record until its retention ends, and
// may come back. Its metric reports must be kept meanwhile: the client has
// already handed those counter deltas over and will not send them again.
TEST_F(MasterRevivalMetricsTest, ExpiredNodeReportsAreKept) {
  clients_.push_back(Register("quiet"));  // never heartbeats on its own
  double count = -1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline && (count = ClientCount()) != 0.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  ASSERT_EQ(count, 0.0) << "the node was never expired";

  ReportGauge("quiet");
  EXPECT_NE(FetchPrometheusMetrics(metrics_port_).find("mori_umbp_test_gauge{node=\"quiet\"}"),
            std::string::npos);
}

}  // namespace
}  // namespace mori::umbp

int main(int argc, char** argv) {
  // Must be set before any GetEnvSeconds("UMBP_HEARTBEAT_TTL_SEC") static
  // is initialized. TTL=1s keeps the real-server heartbeat tests short.
  ::setenv("UMBP_HEARTBEAT_TTL_SEC", "1", 1);
  // MetricsReportIntervalMs() caches this on the first MasterClient
  // construction. A short interval keeps the mock-server buffering tests
  // deterministic without sleeping for the production default of one second.
  ::setenv("UMBP_METRICS_REPORT_INTERVAL_MS", "10", 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
