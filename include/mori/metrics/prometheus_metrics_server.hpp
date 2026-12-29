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
#pragma once

#include <atomic>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace mori {
namespace metrics {

// ---------------------------------------------------------------------------
// MetricsServer
//
// Embeds a minimal HTTP server that serves Prometheus text-format metrics on
// GET /metrics.  Designed to be instantiated once at process start and live
// for the duration of the process.
//
// Usage:
//   mori::metrics::MetricsServer srv(9091);   // start once
//
//   // anywhere in mori:
//   srv.set_gauge("mori_rdma_throughput_gbps", "RDMA write throughput", val);
//   srv.add_counter("mori_requests_total", "Completed requests");
//   srv.observe("mori_latency_seconds", "End-to-end latency",
//               {0.001, 0.01, 0.1, 0.5, 1.0, 5.0}, measured_sec);
// ---------------------------------------------------------------------------
class MetricsServer {
 public:
  // Create and immediately start the server on `port`.
  // Throws std::runtime_error if the socket cannot be bound.
  explicit MetricsServer(int port = 9091);

  // Stop the accept loop and join the background thread.
  ~MetricsServer();

  MetricsServer(const MetricsServer&) = delete;
  MetricsServer& operator=(const MetricsServer&) = delete;
  MetricsServer(MetricsServer&&) = delete;
  MetricsServer& operator=(MetricsServer&&) = delete;

  // ------------------------------------------------------------------
  // Utility
  // ------------------------------------------------------------------

  // Sanitize a string for use as part of a Prometheus metric name.
  // Replaces any character outside [a-zA-Z0-9_] with '_'.
  static std::string SanitizeName(std::string_view s);

  // ------------------------------------------------------------------
  // Metric update API (all methods are thread-safe)
  // ------------------------------------------------------------------

  using Labels = std::vector<std::pair<std::string, std::string>>;

  // Overwrite the current value of a gauge.
  void setGauge(std::string_view name, std::string_view help, double value);
  void setGauge(std::string_view name, std::string_view help, const Labels& labels, double value);

  // Add `delta` to a monotonically-increasing counter (default delta = 1).
  //
  // `delta` is a double because a Prometheus counter is a double, and because
  // not every counter counts whole things: a *_seconds_total accumulates
  // fractions of a second, and taking a uint64 here silently floored every one
  // of them to zero.  Whole-number counters are unaffected — see FormatValue in
  // the .cpp, which serialises an integral double exactly rather than through
  // the six-significant-digit default that would round a byte total.
  void addCounter(std::string_view name, std::string_view help, double delta = 1);
  void addCounter(std::string_view name, std::string_view help, const Labels& labels,
                  double delta = 1);

  // Record one histogram observation.
  // `bounds` is an ascending list of finite upper-bound values; the implicit
  // +Inf bucket is always appended automatically.  On the first call for a
  // given `name`, `bounds` initialises the bucket layout; later calls ignore
  // `bounds` and reuse the stored layout.
  void observe(std::string_view name, std::string_view help, const std::vector<double>& bounds,
               double value);

  // Record one histogram observation into a LABELED series (e.g.
  // {node=...}). Same first-write-wins bucket layout as the unlabeled
  // observe(); reuses the labeled-histogram storage that observeAggregated uses.
  void observe(std::string_view name, std::string_view help, const Labels& labels,
               const std::vector<double>& bounds, double value);

  // Merge a pre-aggregated histogram batch into a labeled series.
  // `bucket_counts` is CUMULATIVE (bucket_counts[i] = #obs with value <=
  // bounds[i]) and is added per-bucket into the stored series; `count` and
  // `sum` are added to the running totals.  First-write-wins on `bounds`:
  // a size mismatch on a subsequent call logs a one-shot WARN and returns,
  // strengthening the silent first-write-wins of `observe()`.
  // Used by master_server.cpp to ingest client-side aggregated histogram
  // samples (umbp.proto's HistogramAggregate); the resulting series state is
  // byte-equivalent to N back-to-back per-observation `observe()` calls.
  void observeAggregated(std::string_view name, std::string_view help, const Labels& labels,
                         const std::vector<double>& bounds,
                         const std::vector<uint64_t>& bucket_counts, uint64_t count, double sum);

  // ------------------------------------------------------------------
  // Extra routes
  // ------------------------------------------------------------------

  struct HttpResponse {
    int status{200};  // 200, 400, 404, 405, 414, 500 or 503
    std::string content_type{"text/plain; charset=utf-8"};
    std::string body;
    // Further headers, as (name, value), e.g. the Allow header of a 405.
    std::vector<std::pair<std::string, std::string>> headers;
  };

  // Called for every request whose target is not /metrics, with the request
  // method and raw request-target (path plus query string). Returns true when
  // it produced `*out`; false falls through to the built-in 404. Each
  // connection is served on its own thread, so the handler can run on several
  // threads at once.
  using RouteHandler =
      std::function<bool(std::string_view method, std::string_view target, HttpResponse* out)>;

  // At most this many connections are served at once, and at most
  // kMaxConnectionsPerClient from one client address, so one client cannot
  // take every slot; one more is closed unanswered until one of them finishes,
  // and counted in mori_metrics_server_rejected_connections_total{reason}.
  static constexpr size_t kMaxConnections = 64;
  static constexpr size_t kMaxConnectionsPerClient = 16;

  // Install (or, with an empty function, remove) the route handler.
  // Thread-safe; takes effect from the next request.
  void setRouteHandler(RouteHandler handler);

  // ------------------------------------------------------------------
  // Accessors
  // ------------------------------------------------------------------
  int port() const noexcept { return port_; }
  bool running() const noexcept { return running_.load(std::memory_order_relaxed); }

 private:
  // ---- per-metric storage -------------------------------------------

  struct GaugeEntry {
    std::string help;
    double value{0.0};
  };

  struct CounterEntry {
    std::string help;
    double value{0.0};
  };

  struct LabeledCounterFamily {
    std::string help;
    std::map<std::string, double> series;
  };

  struct LabeledGaugeFamily {
    std::string help;
    std::map<std::string, double> series;
  };

  struct HistogramEntry {
    std::string help;
    std::vector<double> bounds;           // explicit upper bounds (sorted)
    std::vector<uint64_t> bucket_counts;  // cumulative counts per bound
    uint64_t count{0};
    double sum{0.0};
  };

  struct LabeledHistogramFamily {
    std::string help;
    struct Series {
      std::vector<double> bounds;
      std::vector<uint64_t> bucket_counts;
      uint64_t count{0};
      double sum{0.0};
    };
    std::map<std::string, Series> series;
  };

  // ---- internal helpers ---------------------------------------------

  // Format the supplied metric maps as Prometheus text. Pure function: the
  // caller is responsible for snapshotting the maps under mutex_ and then
  // invoking this without holding the lock, so that scrape-time formatting
  // never blocks concurrent metric updates.
  static std::string SerializeMaps(
      const std::map<std::string, GaugeEntry>& gauges,
      const std::map<std::string, CounterEntry>& counters,
      const std::map<std::string, HistogramEntry>& histograms,
      const std::map<std::string, LabeledGaugeFamily>& labeled_gauges,
      const std::map<std::string, LabeledCounterFamily>& labeled_counters,
      const std::map<std::string, LabeledHistogramFamily>& labeled_histograms);

  // One connection being served on its own thread. fd is closed and set to -1
  // under conn_mutex_, so the destructor can shut down the ones still open.
  struct Connection {
    int fd{-1};
    bool done{false};
    std::string peer;  // client address
    std::thread thread;
  };

  // Main loop running in accept_thread_.
  void acceptLoop();

  // A connection's thread: handleClient, then close the fd.
  void serveConnection(Connection* conn);

  // Handle a single connected client fd (read request, write response).
  void handleClient(int client_fd);

  // Hand a non-/metrics request to the route handler, if one is installed.
  bool handleRoute(const char* request, HttpResponse* out);
  // "200 OK" etc. for a status the server sends; empty for any other.
  static std::string StatusLine(int status);

  // ---- member data --------------------------------------------------

  const int port_;
  int server_fd_{-1};
  std::atomic<bool> running_{false};
  std::thread accept_thread_;

  std::mutex conn_mutex_;
  std::list<std::unique_ptr<Connection>> connections_;
  uint64_t rejected_connections_{0};

  std::mutex route_mutex_;
  std::shared_ptr<const RouteHandler> route_handler_;

  mutable std::mutex mutex_;
  std::map<std::string, GaugeEntry> gauges_;
  std::map<std::string, CounterEntry> counters_;
  std::map<std::string, HistogramEntry> histograms_;
  std::map<std::string, LabeledGaugeFamily> labeled_gauges_;
  std::map<std::string, LabeledCounterFamily> labeled_counters_;
  std::map<std::string, LabeledHistogramFamily> labeled_histograms_;
};

}  // namespace metrics
}  // namespace mori
