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
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mori/metrics/prometheus_metrics_server.hpp"

namespace mori::metrics {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Perform a single HTTP GET on the given path and return the full response.
static std::string httpGet(int port, const std::string& path) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

  EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  std::string request = "GET " + path + " HTTP/1.0\r\nHost: localhost\r\n\r\n";
  ::write(fd, request.data(), request.size());

  std::string response;
  char buf[4096];
  ssize_t n;
  while ((n = ::read(fd, buf, sizeof(buf))) > 0) response.append(buf, static_cast<std::size_t>(n));

  ::close(fd);
  return response;
}

// Extract the HTTP body (everything after the blank line).
static std::string httpBody(const std::string& response) {
  auto pos = response.find("\r\n\r\n");
  if (pos == std::string::npos) return response;
  return response.substr(pos + 4);
}

// Extract the HTTP status line (first line).
static std::string httpStatus(const std::string& response) {
  auto pos = response.find("\r\n");
  return response.substr(0, pos);
}

// Pick an ephemeral port by binding to :0 and immediately closing.
static int freePort() {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = 0;
  ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));

  socklen_t len = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
  int port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

// ---------------------------------------------------------------------------
// Fixture: one server instance per test, on a fresh ephemeral port.
// ---------------------------------------------------------------------------
class PrometheusMetricsServerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    port_ = freePort();
    server_ = std::make_unique<MetricsServer>(port_);
    // Give the accept loop a moment to start.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  void TearDown() override { server_.reset(); }

  std::string scrape() { return httpBody(httpGet(port_, "/metrics")); }
  std::string scrapeRaw() { return httpGet(port_, "/metrics"); }
  std::string scrapeRaw(const std::string& path) { return httpGet(port_, path); }

  int port_{};
  std::unique_ptr<MetricsServer> server_;
};

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, StartsAndStopsCleanly) {
  EXPECT_TRUE(server_->running());
  EXPECT_EQ(server_->port(), port_);
}

TEST_F(PrometheusMetricsServerTest, EmptyResponseIsValid) {
  // An empty registry should still return 200 OK with an empty body.
  auto raw = scrapeRaw();
  EXPECT_NE(raw.find("200 OK"), std::string::npos);
  EXPECT_TRUE(httpBody(raw).empty());
}

// ---------------------------------------------------------------------------
// GET routing
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, UnknownPathReturns404) {
  auto raw = scrapeRaw("/unknown");
  EXPECT_NE(httpStatus(raw).find("404"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, RootPathReturns404) {
  auto raw = scrapeRaw("/");
  EXPECT_NE(httpStatus(raw).find("404"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, MetricsPathReturns200) {
  auto raw = scrapeRaw("/metrics");
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Gauge
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, GaugeAppearsInOutput) {
  server_->setGauge("test_gauge", "A test gauge", 42.0);
  auto body = scrape();
  EXPECT_NE(body.find("# TYPE test_gauge gauge"), std::string::npos);
  EXPECT_NE(body.find("test_gauge 42"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, GaugeHelpAppearsInOutput) {
  server_->setGauge("test_gauge_help", "My help text", 1.0);
  auto body = scrape();
  EXPECT_NE(body.find("# HELP test_gauge_help My help text"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, GaugeOverwritesPreviousValue) {
  server_->setGauge("overwrite_gauge", "Gauge", 1.0);
  server_->setGauge("overwrite_gauge", "Gauge", 99.5);
  auto body = scrape();
  EXPECT_NE(body.find("overwrite_gauge 99.5"), std::string::npos);
  // Old value must not appear.
  EXPECT_EQ(body.find("overwrite_gauge 1"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, MultipleGauges) {
  server_->setGauge("gauge_a", "Gauge A", 1.0);
  server_->setGauge("gauge_b", "Gauge B", 2.0);
  auto body = scrape();
  EXPECT_NE(body.find("gauge_a"), std::string::npos);
  EXPECT_NE(body.find("gauge_b"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Counter
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, CounterAppearsInOutput) {
  server_->addCounter("test_counter", "A test counter");
  auto body = scrape();
  EXPECT_NE(body.find("# TYPE test_counter counter"), std::string::npos);
  EXPECT_NE(body.find("test_counter 1"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, CounterDefaultDeltaIsOne) {
  server_->addCounter("delta_counter", "Delta counter");
  server_->addCounter("delta_counter", "Delta counter");
  auto body = scrape();
  EXPECT_NE(body.find("delta_counter 2"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, CounterCustomDelta) {
  server_->addCounter("big_counter", "Big counter", 100);
  auto body = scrape();
  EXPECT_NE(body.find("big_counter 100"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, CounterAccumulatesAcrossCalls) {
  server_->addCounter("accum_counter", "Accum", 3);
  server_->addCounter("accum_counter", "Accum", 7);
  auto body = scrape();
  EXPECT_NE(body.find("accum_counter 10"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Histogram
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, HistogramAppearsInOutput) {
  server_->observe("test_hist", "A histogram", {0.1, 1.0, 10.0}, 0.5);
  auto body = scrape();
  EXPECT_NE(body.find("# TYPE test_hist histogram"), std::string::npos);
  EXPECT_NE(body.find("test_hist_bucket"), std::string::npos);
  EXPECT_NE(body.find("test_hist_sum"), std::string::npos);
  EXPECT_NE(body.find("test_hist_count"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, HistogramInfBucketEqualsCount) {
  server_->observe("inf_hist", "Inf bucket", {0.1, 1.0}, 0.5);
  server_->observe("inf_hist", "Inf bucket", {0.1, 1.0}, 0.05);
  auto body = scrape();
  EXPECT_NE(body.find("inf_hist_bucket{le=\"+Inf\"} 2"), std::string::npos);
  EXPECT_NE(body.find("inf_hist_count 2"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, HistogramBucketsAreCumulative) {
  // Observation 0.05 falls into bucket le=0.1 but not le=0.01.
  server_->observe("cum_hist", "Cumulative", {0.01, 0.1, 1.0}, 0.05);
  auto body = scrape();
  EXPECT_NE(body.find("cum_hist_bucket{le=\"0.01\"} 0"), std::string::npos);
  EXPECT_NE(body.find("cum_hist_bucket{le=\"0.1\"} 1"), std::string::npos);
  EXPECT_NE(body.find("cum_hist_bucket{le=\"1\"} 1"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, HistogramSumAndCount) {
  server_->observe("sum_hist", "Sum/count", {1.0, 10.0}, 2.0);
  server_->observe("sum_hist", "Sum/count", {1.0, 10.0}, 3.0);
  auto body = scrape();
  EXPECT_NE(body.find("sum_hist_sum 5"), std::string::npos);
  EXPECT_NE(body.find("sum_hist_count 2"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, HistogramBoundsInitialisedOnFirstCall) {
  // Subsequent calls with different bounds should use the original layout.
  server_->observe("init_hist", "Init", {1.0}, 0.5);
  // Pass different bounds — should be silently ignored.
  server_->observe("init_hist", "Init", {999.0}, 0.5);
  auto body = scrape();
  // The original bound 1.0 must be present, 999 must not.
  EXPECT_NE(body.find("le=\"1\""), std::string::npos);
  EXPECT_EQ(body.find("le=\"999\""), std::string::npos);
}

// ---------------------------------------------------------------------------
// Thread safety (smoke test)
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, ConcurrentUpdatesDoNotCrash) {
  constexpr int kThreads = 8;
  constexpr int kIters = 500;

  std::vector<std::thread> threads;
  threads.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kIters; ++i) {
        server_->setGauge("concurrent_gauge", "Concurrent gauge",
                          static_cast<double>(t * kIters + i));
        server_->addCounter("concurrent_counter", "Concurrent counter");
        server_->observe("concurrent_hist", "Concurrent histogram", {0.1, 1.0, 10.0},
                         static_cast<double>(i % 10) * 0.1);
      }
    });
  }

  for (auto& th : threads) th.join();

  // After all writers finish, a scrape must succeed without crashing.
  auto body = scrape();
  EXPECT_NE(body.find("concurrent_gauge"), std::string::npos);
  EXPECT_NE(body.find("concurrent_counter"), std::string::npos);
  EXPECT_NE(body.find("concurrent_hist"), std::string::npos);

  // Counter must equal kThreads * kIters.
  const uint64_t expected = static_cast<uint64_t>(kThreads) * kIters;
  EXPECT_NE(body.find("concurrent_counter " + std::to_string(expected)), std::string::npos);
}

// ---------------------------------------------------------------------------
// Multiple sequential scrapes
// ---------------------------------------------------------------------------

TEST_F(PrometheusMetricsServerTest, MultipleScrapes) {
  server_->setGauge("stable_gauge", "Stable", 7.0);
  for (int i = 0; i < 5; ++i) {
    auto body = scrape();
    EXPECT_NE(body.find("stable_gauge 7"), std::string::npos);
  }
}

// ---------------------------------------------------------------------------
// Request framing and the route handler
// ---------------------------------------------------------------------------

// Connects with a client-side receive timeout, so a server that never
// answers fails the test instead of hanging it; from `from` (a 127.x.y.z
// address, so the server sees another client) when given. -1 on failure.
static int connectTo(int port, const char* from = nullptr) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (from != nullptr) {
    sockaddr_in src{};
    src.sin_family = AF_INET;
    ::inet_pton(AF_INET, from, &src.sin_addr);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&src), sizeof(src)) != 0) {
      ::close(fd);
      return -1;
    }
  }
  timeval tv{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));  // bounds connect() too
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

// Sends the request in `pieces`, 100 ms apart (one TCP segment each), and
// returns the whole response ("" when none arrived).
static std::string httpPieces(int port, const std::vector<std::string>& pieces) {
  int fd = connectTo(port);
  if (fd < 0) return "";
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ::send(fd, pieces[i].data(), pieces[i].size(), MSG_NOSIGNAL);
  }
  std::string response;
  char buf[4096];
  ssize_t n;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
    response.append(buf, static_cast<std::size_t>(n));
  }
  ::close(fd);
  return response;
}

// A route handler that echoes the method and target.
static bool echoRoute(std::string_view method, std::string_view target,
                      MetricsServer::HttpResponse* out) {
  out->content_type = "application/json";
  out->body = std::string(method) + " " + std::string(target);
  return true;
}

TEST_F(PrometheusMetricsServerTest, RouteHandlerServesNonMetricsTargets) {
  server_->setRouteHandler(echoRoute);
  auto raw = scrapeRaw("/admin/v1/key?key=a%2Fb");
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos) << raw;
  EXPECT_NE(raw.find("Content-Type: application/json"), std::string::npos) << raw;
  EXPECT_EQ(httpBody(raw), "GET /admin/v1/key?key=a%2Fb");
  // /metrics stays the server's own.
  EXPECT_NE(httpStatus(scrapeRaw("/metrics")).find("200"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, RemovedRouteHandlerFallsBackTo404) {
  server_->setRouteHandler(echoRoute);
  server_->setRouteHandler(nullptr);
  EXPECT_NE(httpStatus(scrapeRaw("/admin/v1/key?key=k")).find("404"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, ThrowingRouteHandlerIs500) {
  server_->setRouteHandler(
      [](std::string_view, std::string_view, MetricsServer::HttpResponse*) -> bool {
        throw std::runtime_error("boom");
      });
  auto raw = scrapeRaw("/admin/v1/nodes");
  EXPECT_NE(httpStatus(raw).find("500"), std::string::npos) << raw;
  EXPECT_NE(httpBody(raw).find("boom"), std::string::npos) << raw;
}

// A failing handler's 500 carries none of the headers it set before failing.
TEST_F(PrometheusMetricsServerTest, ThrowingRouteHandlerDropsItsHeaders) {
  server_->setRouteHandler(
      [](std::string_view, std::string_view, MetricsServer::HttpResponse* out) -> bool {
        out->headers = {{"Allow", "GET"}};
        throw std::runtime_error("boom");
      });
  const auto raw = scrapeRaw("/admin/v1/nodes");
  EXPECT_NE(httpStatus(raw).find("500"), std::string::npos) << raw;
  EXPECT_EQ(raw.find("Allow:"), std::string::npos) << raw;
}

// Whatever a handler throws is a 500. Anything escaping the connection thread
// would call std::terminate and end the process hosting the server.
TEST_F(PrometheusMetricsServerTest, HandlerThrowingANonStdExceptionIs500) {
  server_->setRouteHandler(
      [](std::string_view, std::string_view, MetricsServer::HttpResponse*) -> bool { throw 42; });
  const auto raw = scrapeRaw("/admin/v1/nodes");
  EXPECT_NE(httpStatus(raw).find("500"), std::string::npos) << raw;
  EXPECT_NE(httpStatus(scrapeRaw("/metrics")).find("200"), std::string::npos);
}

TEST_F(PrometheusMetricsServerTest, RequestLineSplitAcrossSegments) {
  server_->setRouteHandler(echoRoute);
  auto raw = httpPieces(port_, {"GET /admin/v1/no", "de?node_id=n HTTP/1.0\r\n\r\n"});
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos) << raw;
  EXPECT_EQ(httpBody(raw), "GET /admin/v1/node?node_id=n");
}

TEST_F(PrometheusMetricsServerTest, RequestLineOver16KiBIs414) {
  server_->setRouteHandler(echoRoute);
  // Far past the limit, and just past it with the newline in the same read.
  for (size_t length : {size_t{100000}, size_t{16 * 1024 + 100}}) {
    auto raw = httpPieces(port_, {"GET /" + std::string(length, 'k') + " HTTP/1.0\r\n\r\n"});
    EXPECT_NE(httpStatus(raw).find("414"), std::string::npos)
        << length << ": " << raw.substr(0, 80);
  }
  // At the limit it is served.
  const std::string target = "/" + std::string(16 * 1024 - 20, 'k');
  auto raw = httpPieces(port_, {"GET " + target + " HTTP/1.0\r\n\r\n"});
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos) << raw.substr(0, 80);
}

TEST_F(PrometheusMetricsServerTest, IdleConnectionDoesNotBlockOtherRequests) {
  // A port probe that connects and never sends must not hold the server.
  int idle = connectTo(port_);
  ASSERT_GE(idle, 0);
  const auto t0 = std::chrono::steady_clock::now();
  auto raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(6));
  ::close(idle);
}

TEST_F(PrometheusMetricsServerTest, SlowDripRequestDoesNotBlockOtherRequests) {
  // One byte a second never trips a per-read timeout; the whole request must
  // still be bounded, or it holds its connection slot forever.
  int slow = connectTo(port_);
  ASSERT_GE(slow, 0);
  std::atomic<bool> stop{false};
  std::thread drip([&] {
    const std::string request = "GET /metrics HTTP/1.0\r\n\r\n";
    for (size_t i = 0; i < request.size() && !stop; ++i) {
      if (::send(slow, &request[i], 1, MSG_NOSIGNAL) <= 0) break;
      for (int t = 0; t < 10 && !stop; ++t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const auto t0 = std::chrono::steady_clock::now();
  auto raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});
  const auto waited = std::chrono::steady_clock::now() - t0;
  stop = true;
  drip.join();
  ::close(slow);
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
  EXPECT_LT(waited, std::chrono::seconds(6));
}

TEST_F(PrometheusMetricsServerTest, StalledReaderDoesNotBlockOtherRequests) {
  // A client that asks for a large response and then stops reading fills the
  // socket buffers; the write must be bounded too, or it holds its connection
  // slot forever.
  server_->setRouteHandler(
      [](std::string_view, std::string_view target, MetricsServer::HttpResponse* out) {
        if (target != "/big") return false;
        out->body.assign(64u << 20, 'x');
        return true;
      });
  int stalled = connectTo(port_);
  ASSERT_GE(stalled, 0);
  int small = 4096;
  ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
  const std::string request = "GET /big HTTP/1.0\r\n\r\n";
  ASSERT_GT(::send(stalled, request.data(), request.size(), MSG_NOSIGNAL), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the write is under way
  const auto t0 = std::chrono::steady_clock::now();
  auto raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});
  const auto waited = std::chrono::steady_clock::now() - t0;
  ::close(stalled);
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
  EXPECT_LT(waited, std::chrono::seconds(8));
}

// The tests above pass with a thread per connection alone; these check that
// the server itself ends a connection at the request and response deadlines,
// and that its destructor does not wait for them.

static void setRecvTimeout(int fd, int seconds) {
  timeval tv{seconds, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

// Connects, shrinks the receive buffer, asks for /big and never reads.
static int stalledBigRequest(int port) {
  int fd = connectTo(port);
  if (fd < 0) return fd;
  int small = 4096;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
  const std::string request = "GET /big HTTP/1.0\r\n\r\n";
  if (::send(fd, request.data(), request.size(), MSG_NOSIGNAL) <= 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

static void serveBig(MetricsServer* server, size_t bytes) {
  server->setRouteHandler(
      [bytes](std::string_view, std::string_view target, MetricsServer::HttpResponse* out) {
        if (target != "/big") return false;
        out->body.assign(bytes, 'x');
        return true;
      });
}

TEST_F(PrometheusMetricsServerTest, IdleConnectionIsClosedAtTheRequestDeadline) {
  int idle = connectTo(port_);
  ASSERT_GE(idle, 0);
  setRecvTimeout(idle, 10);
  const auto t0 = std::chrono::steady_clock::now();
  char c;
  const ssize_t n = ::recv(idle, &c, 1, 0);
  const auto waited = std::chrono::steady_clock::now() - t0;
  ::close(idle);
  EXPECT_EQ(n, 0) << "expected the server to close the connection, not our 10 s timeout";
  EXPECT_GE(waited, std::chrono::seconds(2));
  EXPECT_LT(waited, std::chrono::seconds(6));
}

TEST_F(PrometheusMetricsServerTest, SteadyReaderGetsTheWholeReply) {
  // A reader taking 64 KiB every 10 ms needs about 10 s for 64 MiB, longer
  // than the 5 s deadline. It keeps taking bytes, so it must get them all: a
  // scrape over a slow link is not a stalled client.
  constexpr size_t kBig = 64u << 20;
  serveBig(server_.get(), kBig);
  int slow = connectTo(port_);
  ASSERT_GE(slow, 0);
  setRecvTimeout(slow, 10);
  const std::string request = "GET /big HTTP/1.0\r\n\r\n";
  ASSERT_GT(::send(slow, request.data(), request.size(), MSG_NOSIGNAL), 0);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<char> buf(64 << 10);
  size_t total = 0;
  ssize_t n;
  while ((n = ::recv(slow, buf.data(), buf.size(), 0)) > 0 &&
         std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60)) {
    total += static_cast<size_t>(n);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ::close(slow);
  EXPECT_EQ(n, 0) << "expected the whole reply and EOF";
  EXPECT_GT(total, kBig) << "headers + body; got " << total << " bytes in "
                         << std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count()
                         << " ms";
  EXPECT_GT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
}

TEST_F(PrometheusMetricsServerTest, ReaderThatStopsIsCutAfterTheIdleDeadline) {
  // A reader that stops taking bytes for longer than the 5 s deadline gives
  // up its connection: when it reads again, the reply ends short.
  constexpr size_t kBig = 64u << 20;
  serveBig(server_.get(), kBig);
  int fd = connectTo(port_);
  ASSERT_GE(fd, 0);
  setRecvTimeout(fd, 10);
  const std::string request = "GET /big HTTP/1.0\r\n\r\n";
  ASSERT_GT(::send(fd, request.data(), request.size(), MSG_NOSIGNAL), 0);
  std::vector<char> buf(64 << 10);
  size_t total = 0;
  ssize_t n = 1;
  while (total < (1u << 20) && (n = ::recv(fd, buf.data(), buf.size(), 0)) > 0) total += n;
  ASSERT_GT(n, 0);
  std::this_thread::sleep_for(std::chrono::seconds(8));  // stopped past the deadline
  while ((n = ::recv(fd, buf.data(), buf.size(), 0)) > 0) total += static_cast<size_t>(n);
  const int err = errno;
  ::close(fd);
  EXPECT_EQ(n, 0) << "expected EOF; errno " << err << " (" << std::strerror(err) << ")";
  EXPECT_LT(total, kBig) << "the whole reply arrived: nothing cut it short";
}

TEST_F(PrometheusMetricsServerTest, LongRequestWithHeadersGetsItsWholeReply) {
  // A request line near 4 KiB plus headers in one segment: the server reads
  // up to the end of the line, so the header bytes after it are still unread
  // when it closes. Closing with unread input sends a reset, which discards
  // whatever of the reply is still in the server's send buffer; an 8 MiB
  // reply the client starts reading late is still partly there.
  constexpr size_t kBody = 8u << 20;
  server_->setRouteHandler(
      [](std::string_view, std::string_view target, MetricsServer::HttpResponse* out) {
        if (target.substr(0, 3) != "/k?") return false;
        out->body.assign(kBody, 'v');
        return true;
      });
  const std::string request = "GET /k?key=" + std::string(4050, 'x') +
                              " HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: test\r\n"
                              "Accept: */*\r\nX-Pad: " +
                              std::string(300, 'p') + "\r\nConnection: close\r\n\r\n";
  for (int i = 0; i < 5; ++i) {
    int fd = connectTo(port_);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::send(fd, request.data(), request.size(), MSG_NOSIGNAL),
              static_cast<ssize_t>(request.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    setRecvTimeout(fd, 5);
    std::string reply;
    std::vector<char> chunk(1 << 16);
    ssize_t n;
    while ((n = ::recv(fd, chunk.data(), chunk.size(), 0)) > 0) reply.append(chunk.data(), n);
    const int err = errno;
    ::close(fd);
    ASSERT_NE(httpStatus(reply).find("200"), std::string::npos)
        << "attempt " << i << ": errno " << err << " (" << std::strerror(err) << ")";
    ASSERT_EQ(httpBody(reply).size(), kBody)
        << "attempt " << i << ": errno " << err << " (" << std::strerror(err) << ")";
  }
}

TEST_F(PrometheusMetricsServerTest, DestructorDoesNotWaitForOpenConnections) {
  serveBig(server_.get(), 64u << 20);
  int idle = connectTo(port_);
  int stalled = stalledBigRequest(port_);
  ASSERT_GE(idle, 0);
  ASSERT_GE(stalled, 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // both are being served
  const auto t0 = std::chrono::steady_clock::now();
  server_.reset();
  const auto waited = std::chrono::steady_clock::now() - t0;
  ::close(idle);
  ::close(stalled);
  // The deadlines are 3 s and 5 s; the destructor cuts both connections instead.
  EXPECT_LT(waited, std::chrono::seconds(1));
}

TEST_F(PrometheusMetricsServerTest, SlowSendersDoNotQueueOtherRequests) {
  // Eight clients that send a request a byte at a time, over and over. Each
  // stays within the request deadline, so it is served in the end; meanwhile
  // it must not hold up anyone else.
  std::atomic<bool> stop{false};
  std::vector<std::thread> slow;
  for (int i = 0; i < 8; ++i) {
    slow.emplace_back([&] {
      const std::string request = "GET /metrics HTTP/1.0\r\n\r\n";
      while (!stop) {
        int fd = connectTo(port_);
        if (fd < 0) break;
        for (size_t k = 0; k < request.size() && !stop; ++k) {
          if (::send(fd, &request[k], 1, MSG_NOSIGNAL) <= 0) break;
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        ::close(fd);
      }
    });
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::chrono::steady_clock::duration slowest{};
  for (int i = 0; i < 20; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    auto raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});
    slowest = std::max(slowest, std::chrono::steady_clock::now() - t0);
    EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
  }
  stop = true;
  for (auto& t : slow) t.join();
  EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(slowest).count(), 500);
}

TEST_F(PrometheusMetricsServerTest, ConnectionsBeyondTheCapAreClosedAtOnce) {
  // Every slot taken by a connection that sends nothing: one more is closed
  // unanswered right away instead of waiting behind them, and the server
  // answers again as soon as they go.
  // From several clients, as one may hold only kMaxConnectionsPerClient.
  std::vector<int> idle;
  const auto burst_start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < MetricsServer::kMaxConnections; ++i) {
    const std::string from =
        "127.0.0." + std::to_string(10 + i / MetricsServer::kMaxConnectionsPerClient);
    int fd = connectTo(port_, from.c_str());
    ASSERT_GE(fd, 0);
    idle.push_back(fd);
  }
  // A full listen queue drops SYNs, which TCP resends a second later.
  EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                  burst_start)
                .count(),
            1000);
  // Each idle connection holds its slot for the 3 s request deadline. Until
  // the server has accepted all of them a probe still gets a slot (and then
  // waits out the deadline), so probe with a short timeout until one is
  // closed at once.
  bool closed_at_once = false;
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (!closed_at_once && std::chrono::steady_clock::now() < give_up) {
    int probe = connectTo(port_, "127.0.0.200");  // a client holding no slot yet
    ASSERT_GE(probe, 0);
    timeval tv{0, 200000};
    ::setsockopt(probe, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char c;
    closed_at_once = ::recv(probe, &c, 1, 0) == 0;  // EOF, not a timeout
    ::close(probe);
  }
  EXPECT_TRUE(closed_at_once);
  for (int fd : idle) ::close(fd);
  // Their slots free as soon as the server sees them go.
  std::string raw;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (std::chrono::steady_clock::now() < deadline) {
    raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});
    if (httpStatus(raw).find("200") != std::string::npos) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos);
}

// One client (address) can hold only kMaxConnectionsPerClient slots: one more
// from it is closed unanswered, counted, and others are still served.
TEST_F(PrometheusMetricsServerTest, OneClientCannotTakeEverySlot) {
  std::vector<int> idle;
  for (size_t i = 0; i < MetricsServer::kMaxConnectionsPerClient; ++i) {
    int fd = connectTo(port_, "127.0.0.2");
    ASSERT_GE(fd, 0);
    idle.push_back(fd);
  }
  bool closed_at_once = false;
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (!closed_at_once && std::chrono::steady_clock::now() < give_up) {
    int probe = connectTo(port_, "127.0.0.2");
    ASSERT_GE(probe, 0);
    timeval tv{0, 200000};
    ::setsockopt(probe, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char c;
    closed_at_once = ::recv(probe, &c, 1, 0) == 0;  // EOF, not a timeout
    ::close(probe);
  }
  EXPECT_TRUE(closed_at_once) << "a client took more than its share of slots";
  const auto raw = httpPieces(port_, {"GET /metrics HTTP/1.0\r\n\r\n"});  // from 127.0.0.1
  EXPECT_NE(httpStatus(raw).find("200"), std::string::npos) << raw;
  EXPECT_NE(
      httpBody(raw).find("mori_metrics_server_rejected_connections_total{reason=\"client_limit\"}"),
      std::string::npos)
      << httpBody(raw);
  for (int fd : idle) ::close(fd);
}

// A status the server has no line for is a plain 500: none of the handler's
// body, content type or headers goes out under it.
TEST_F(PrometheusMetricsServerTest, UnknownRouteStatusIsAPlain500) {
  server_->setRouteHandler(
      [](std::string_view, std::string_view, MetricsServer::HttpResponse* out) -> bool {
        out->status = 299;
        out->content_type = "application/json";
        out->body = "handler body";
        out->headers = {{"X-Handler", "1"}};
        return true;
      });
  const auto raw = scrapeRaw("/admin/v1/nodes");
  EXPECT_NE(httpStatus(raw).find("500"), std::string::npos) << raw;
  EXPECT_EQ(raw.find("handler body"), std::string::npos) << raw;
  EXPECT_EQ(raw.find("X-Handler"), std::string::npos) << raw;
  EXPECT_EQ(raw.find("application/json"), std::string::npos) << raw;
}

TEST_F(PrometheusMetricsServerTest, ClientResetBeforeTheReplyIsHarmless) {
  // Writing to a connection the client reset must not raise SIGPIPE, whose
  // default action would end the process.
  server_->setRouteHandler(echoRoute);
  for (int i = 0; i < 20; ++i) {
    int fd = connectTo(port_);
    ASSERT_GE(fd, 0);
    const std::string request = "GET /admin/v1/nodes HTTP/1.0\r\n\r\n";
    ::send(fd, request.data(), request.size(), MSG_NOSIGNAL);
    linger lg{1, 0};  // close with RST
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  }
  EXPECT_NE(httpStatus(scrapeRaw("/admin/v1/nodes")).find("200"), std::string::npos);
}

// A route can add headers to its reply, e.g. the Allow header RFC 9110
// requires on every 405.
TEST_F(PrometheusMetricsServerTest, RouteHandlerHeadersAreSent) {
  server_->setRouteHandler(
      [](std::string_view, std::string_view, MetricsServer::HttpResponse* out) -> bool {
        out->status = 405;
        out->headers = {{"Allow", "GET"}};
        return true;
      });
  const auto raw = scrapeRaw("/admin/v1/key?key=k");
  EXPECT_NE(httpStatus(raw).find("405"), std::string::npos) << raw;
  EXPECT_NE(raw.find("\r\nAllow: GET\r\n"), std::string::npos) << raw;
}

// /metrics is that path exactly (one trailing slash and a query string
// allowed), not every target that starts with it: the rest goes to the route
// handler like any other path.
TEST_F(PrometheusMetricsServerTest, MetricsPathIsMatchedExactly) {
  server_->setGauge("exact_gauge", "Exact", 1.0);
  server_->setRouteHandler(echoRoute);
  EXPECT_NE(httpBody(scrapeRaw("/metrics?x=1")).find("exact_gauge 1"), std::string::npos);
  EXPECT_NE(httpBody(scrapeRaw("/metrics/")).find("exact_gauge 1"), std::string::npos);
  EXPECT_NE(httpBody(scrapeRaw("/metrics/?x=1")).find("exact_gauge 1"), std::string::npos);
  EXPECT_EQ(httpBody(scrapeRaw("/metrics-admin")), "GET /metrics-admin");
  EXPECT_EQ(httpBody(scrapeRaw("/metrics/v2")), "GET /metrics/v2");
}

// Out of file descriptors, accept() fails until one frees. The accept thread
// must back off instead of retrying at once, which spins a core (and logs a
// warning per try) for as long as it lasts; once one frees it serves again.
TEST_F(PrometheusMetricsServerTest, AcceptBacksOffWhenOutOfFileDescriptors) {
  rlimit saved{};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &saved), 0);
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  timeval tv{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  // accept() takes the lowest free descriptor: cap the limit just below it.
  const int lowest_free = ::dup(0);
  ASSERT_GE(lowest_free, 0);
  ::close(lowest_free);
  rlimit low = saved;
  low.rlim_cur = static_cast<rlim_t>(lowest_free);
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &low), 0);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port_));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  const bool connected = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
  rusage before{}, after{};
  ::getrusage(RUSAGE_SELF, &before);
  std::this_thread::sleep_for(std::chrono::seconds(1));
  ::getrusage(RUSAGE_SELF, &after);
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &saved), 0);
  ASSERT_TRUE(connected);

  auto seconds = [](const timeval& t) { return t.tv_sec + t.tv_usec / 1e6; };
  const double cpu = seconds(after.ru_utime) - seconds(before.ru_utime) + seconds(after.ru_stime) -
                     seconds(before.ru_stime);
  EXPECT_LT(cpu, 0.3) << "the accept thread spun for " << cpu << " s of CPU in 1 s";

  const std::string request = "GET /metrics HTTP/1.0\r\n\r\n";
  ::send(fd, request.data(), request.size(), MSG_NOSIGNAL);
  std::string response;
  char buf[4096];
  ssize_t n;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) response.append(buf, static_cast<size_t>(n));
  ::close(fd);
  EXPECT_NE(httpStatus(response).find("200"), std::string::npos) << response;
}

}  // namespace mori::metrics
