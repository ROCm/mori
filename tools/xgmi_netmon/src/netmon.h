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
// xgmi-netmon in three parts:
//   xgmi.h    MI355X-class GPUs: XGMI links, the counters are in sysfs gpu_metrics
//   ualoe.h   MI455X-class GPUs: UALoE links, the counters are in the IFoE firmware telemetry
//   netmon.h  what both use and the commands that work on both: small helpers, the HTTP client
//             and the VictoriaMetrics calls, `xgmi-netmon record` and `xgmi-netmon import`
#pragma once

#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// Helpers

// What the interval rules counted (XgmiRateCalc in xgmi.h, UaloeRateCalc in ualoe.h).
struct RateStats {
  uint64_t intervals = 0;
  uint64_t points = 0;       // points added
  uint64_t stale = 0;        // firmware_timestamp did not advance
  uint64_t decreases = 0;    // link-direction intervals dropped: counter went down
  uint64_t implausible = 0;  // link-direction intervals dropped: rate > kImplausibleFactor x max
};

// A rate above this many times the maximum of the link (or port) is not physical: the interval
// gives no point for that link and direction.
constexpr double kImplausibleFactor = 2;
// The clocks are read in ns; the time of a point is in ms (what VictoriaMetrics imports).
constexpr uint64_t kNsPerMs = 1000000;
constexpr uint64_t kNsPerSecond = 1000000000;

// Where the kernel lists the GPUs (the DRM cards) and where the telemetry devices of UALoE GPUs
// are. The tests use a fake tree instead.
constexpr char kDrmRoot[] = "/sys/class/drm";
constexpr char kDevRoot[] = "/dev";

// A JSON string literal, with quotes.
std::string JsonString(const std::string& text);
// PromQL label value escaping (\, ", newline), for selectors.
std::string EscapeLabel(const std::string& value);

// write() until done; false with *error on failure.
bool WriteAll(int fd, const void* data, size_t size, std::string* error);

// "card<N>": a DRM device in /sys/class/drm (not one of its connectors, "card0-DP-1").
bool IsCardName(const std::string& name);

// Fills the fixed-size text field `field` of a file header with `text`: cut to fit, zero-padded
// and always terminated.
template <size_t N>
void CopyString(char (&field)[N], const std::string& text) {
  std::memset(field, 0, N);
  std::memcpy(field, text.data(), std::min(text.size(), N - 1));
}

// The value of type T stored at `bytes`, unaligned. gpu_metrics and the firmware telemetry are
// little-endian, as the hosts this runs on.
template <typename T>
T Load(const uint8_t* bytes) {
  T value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

// ---------------------------------------------------------------------------------------------
// Bounded single-producer single-consumer ring. Push never blocks and never allocates:
// when full it returns false and the caller counts the drop.

template <typename T>
class SpscRing {
 public:
  explicit SpscRing(size_t capacity) : buf_(capacity + 1) {}

  bool Push(const T& value) {
    const size_t head = head_.load(std::memory_order_relaxed);
    const size_t next = (head + 1) % buf_.size();
    if (next == tail_.load(std::memory_order_acquire)) return false;
    buf_[head] = value;
    head_.store(next, std::memory_order_release);
    return true;
  }

  // Moves up to `max` items into `out`; returns how many.
  size_t PopMany(T* out, size_t max) {
    size_t tail = tail_.load(std::memory_order_relaxed);
    const size_t head = head_.load(std::memory_order_acquire);
    size_t count = 0;
    while (tail != head && count < max) {
      out[count++] = buf_[tail];
      tail = (tail + 1) % buf_.size();
    }
    tail_.store(tail, std::memory_order_release);
    return count;
  }

 private:
  std::vector<T> buf_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
};

// ---------------------------------------------------------------------------------------------
// Minimal blocking HTTP/1.0 client (plain http only), enough for VictoriaMetrics.
// HTTP/1.0 keeps responses simple: no chunked encoding, the server closes the connection.

struct Url {
  std::string host;
  std::string port;
  std::string prefix;  // path prefix without a trailing '/', usually empty
};

bool ParseUrl(const std::string& text, Url* out, std::string* error);
std::string UrlEncode(const std::string& text);

// Sends one request. `idle_ms` bounds the connect and every wait without progress (a slow link
// that keeps moving data is not cut off); `total_ms` > 0 also bounds the whole request.
// Returns the HTTP status, or -1 with *error set. The response body is cut at 1 MiB.
int HttpRequest(const Url& url, const std::string& method, const std::string& path_and_query,
                const std::string& body, int idle_ms, int total_ms, std::string* response,
                std::string* error);

// ---------------------------------------------------------------------------------------------
// The VictoriaMetrics calls xgmi-netmon makes.

bool VmHealthy(const Url& url, std::string* error);
// 1: VictoriaMetrics has xgmi_* or ualoe_* series for this experiment and host, 0: none,
// -1: error (*error set).
int VmHasSeries(const Url& url, const std::string& experiment, const std::string& host,
                std::string* error);
// Deletes every xgmi_* and ualoe_* series of this experiment and host.
bool VmDeleteSeries(const Url& url, const std::string& experiment, const std::string& host,
                    std::string* error);
// POSTs JSON lines (the Flush of XgmiRateCalc or UaloeRateCalc) to /api/v1/import. `idle_ms` /
// `total_ms` as HttpRequest.
bool VmImport(const Url& url, const std::string& body, int idle_ms, int total_ms,
              std::string* error);
// Imported historical data is not visible to cached queries until this is called.
void VmResetCache(const Url& url);

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record`

struct RecordOptions {
  std::string output_dir;  // may contain {host}
  double duration_s = 0;   // 0: until SIGINT / SIGTERM
  uint64_t period_ns = 0;  // 0: the default, 2 ms for XGMI GPUs and 50 ms for UALoE GPUs
  std::string push_url;    // empty: no live push
  std::string experiment;  // empty: name of the parent directory of output_dir
  std::string host_id;     // empty: the hostname
  std::string drm_root = kDrmRoot;
  std::string dev_root = kDevRoot;  // where the cbl-cfg-ifoe.cfg.<K> devices of UALoE GPUs are
  // UALoE GPUs, run through sudo: once the root-only telemetry devices are open, continue as the
  // user who ran sudo. Only the command line sets it: the change is for the whole process and
  // cannot be undone.
  bool drop_sudo_privileges = false;
};

// Records the UALoE GPUs if the machine has any (RunUaloeRecord in ualoe.h), else the XGMI GPUs
// (RunXgmiRecord in xgmi.h).
int RunRecord(const RecordOptions& options);

// ---------------------------------------------------------------------------------------------
// What `xgmi-netmon record` does the same way for XGMI GPUs and for UALoE GPUs.

// The threads next to the samplers: the writer drains the rings into the files every
// kWriterPeriodMs and the push thread sends the new points every kPushPeriodMs. While it waits, a
// thread looks every kStopPollMs whether the recording has ended.
constexpr int kWriterPeriodMs = 100;
constexpr int kPushPeriodMs = 1000;
constexpr int kStopPollMs = 50;

uint64_t NowNs(clockid_t clock);

struct RecordTarget {
  std::string host;
  std::string dir;
  std::string experiment;
  bool push = false;
  Url url;
};

// Resolves the host id, the output directory (created; it must not hold xgmi* files) and the
// experiment, checks VictoriaMetrics when pushing, and takes DIR/xgmi.lock. Prints the error and
// returns false on failure.
bool PrepareRecording(const RecordOptions& options, RecordTarget* out);

// SIGINT / SIGTERM end the recording.
void InstallStopHandlers();
bool StopRequested();

struct PushStats {
  uint64_t requests = 0;
  uint64_t failed_requests = 0;
  uint64_t pushed_points = 0;
  uint64_t failed_points = 0;
  RateStats rates;
  std::string last_error;
};

// A request of the live push gives up after kPushIdleTimeoutMs without progress or after
// kPushTotalTimeoutMs in total (as ainic-netmon's exporter). Failed requests are reported at most
// every kPushWarnPeriodNs.
constexpr int kPushIdleTimeoutMs = 2000;
constexpr int kPushTotalTimeoutMs = 3000;
constexpr uint64_t kPushWarnPeriodNs = 10000000000ull;  // 10 s

// POSTs `body` (holding `points` points) to VictoriaMetrics. A request that failed may have been
// written in part, so it is dropped and counted, never resent.
void PushBody(const Url& url, const std::string& body, uint64_t points, PushStats* stats,
              uint64_t* last_warn_ns);
// The line `  "push": {...},` of xgmi_meta.json.
std::string PushStatsJson(const std::string& push_url, const PushStats& stats);

// Writes DIR/xgmi_meta.json atomically (temporary file, then rename).
bool WriteMetaFile(const std::string& dir, const std::string& json, std::string* error);

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon import`: writes recordings into VictoriaMetrics with the same rules as the live
// push.
//
// An experiment's host is imported as a whole: xgmi_gpu<N>.bin (XGMI GPUs) and
// xgmi_ualoe_gpu<N>.bin (UALoE GPUs). If VictoriaMetrics already has xgmi_* or ualoe_* series for
// an experiment and host (e.g. from the live push), the import is refused unless --replace is
// given; --replace deletes only those series of that experiment and host first.

struct ImportOptions {
  std::vector<std::string> dirs;
  std::string url = "http://127.0.0.1:8428";
  std::string experiment;  // empty: the one stored in the recordings
  bool replace = false;
};

int RunImport(const ImportOptions& options);

}  // namespace mori::xgmi_netmon
