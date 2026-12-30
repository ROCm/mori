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
#include "netmon.h"

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/sockios.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "ualoe.h"
#include "xgmi.h"

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// Helpers

std::string JsonString(const std::string& text) {
  std::string out = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out += static_cast<char>(c);
    }
  }
  return out + "\"";
}

std::string EscapeLabel(const std::string& value) {
  std::string out;
  for (char c : value) {
    if (c == '\\' || c == '"') {
      out += '\\';
      out += c;
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out += c;
    }
  }
  return out;
}

bool WriteAll(int fd, const void* data, size_t size, std::string* error) {
  const char* cursor = static_cast<const char*>(data);
  while (size > 0) {
    const ssize_t written = write(fd, cursor, size);
    if (written < 0) {
      if (errno == EINTR) continue;
      *error = std::string("write: ") + std::strerror(errno);
      return false;
    }
    cursor += written;
    size -= static_cast<size_t>(written);
  }
  return true;
}

bool IsCardName(const std::string& name) {
  if (name.size() <= 4 || name.compare(0, 4, "card") != 0) return false;
  return std::all_of(name.begin() + 4, name.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// ---------------------------------------------------------------------------------------------
// HTTP client

namespace {

constexpr size_t kMaxResponseBytes = 1 << 20;

int64_t NowMs() {
  timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

// Waits for `events` on fd until the deadline; false on timeout or error.
bool WaitFd(int fd, short events, int64_t deadline_ms) {
  for (;;) {
    const int64_t left_ms = deadline_ms - NowMs();
    if (left_ms <= 0) return false;
    pollfd pfd{fd, events, 0};
    const int ready = poll(&pfd, 1, static_cast<int>(left_ms));
    if (ready > 0) return true;
    if (ready == 0) return false;
    if (errno != EINTR) return false;
  }
}

// WaitFd, but a timeout while the kernel is still sending queued bytes (SIOCOUTQ went down) is
// progress: on a slow link POLLOUT only comes back once half the send buffer is free.
bool WaitWithProgress(int fd, short events, int64_t* deadline_ms, int idle_ms,
                      int64_t hard_deadline_ms) {
  for (;;) {
    int queued_before = 0;
    int queued_after = 0;
    ioctl(fd, SIOCOUTQ, &queued_before);
    if (WaitFd(fd, events, *deadline_ms)) return true;
    if (ioctl(fd, SIOCOUTQ, &queued_after) != 0 || queued_after >= queued_before ||
        NowMs() >= hard_deadline_ms) {
      return false;
    }
    *deadline_ms = std::min(NowMs() + idle_ms, hard_deadline_ms);
  }
}

int Connect(const Url& url, int64_t deadline_ms, std::string* error) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* addresses = nullptr;
  const int rc = getaddrinfo(url.host.c_str(), url.port.c_str(), &hints, &addresses);
  if (rc != 0) {
    *error = "resolve " + url.host + ": " + gai_strerror(rc);
    return -1;
  }
  int fd = -1;
  for (addrinfo* address = addresses; address; address = address->ai_next) {
    fd = socket(address->ai_family, address->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC,
                address->ai_protocol);
    if (fd < 0) continue;
    if (connect(fd, address->ai_addr, address->ai_addrlen) == 0) break;
    if (errno == EINPROGRESS && WaitFd(fd, POLLOUT, deadline_ms)) {
      int socket_error = 0;
      socklen_t socket_error_size = sizeof(socket_error);
      if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &socket_error, &socket_error_size) == 0 &&
          socket_error == 0) {
        break;
      }
      errno = socket_error;
    }
    *error =
        "connect " + url.host + ":" + url.port + ": " + (errno ? std::strerror(errno) : "timeout");
    close(fd);
    fd = -1;
  }
  freeaddrinfo(addresses);
  return fd;
}

}  // namespace

bool ParseUrl(const std::string& text, Url* out, std::string* error) {
  const std::string scheme = "http://";
  if (text.compare(0, scheme.size(), scheme) != 0) {
    *error = "URL must start with http:// (got \"" + text + "\")";
    return false;
  }
  std::string rest = text.substr(scheme.size());
  const size_t slash = rest.find('/');
  std::string host_port = rest.substr(0, slash);
  out->prefix = slash == std::string::npos ? "" : rest.substr(slash);
  while (!out->prefix.empty() && out->prefix.back() == '/') out->prefix.pop_back();
  out->port = "80";
  if (!host_port.empty() && host_port[0] == '[') {  // [v6addr]:port
    const size_t bracket = host_port.find(']');
    if (bracket == std::string::npos) {
      *error = "cannot parse URL \"" + text + "\"";
      return false;
    }
    out->host = host_port.substr(1, bracket - 1);
    if (bracket + 1 < host_port.size() && host_port[bracket + 1] == ':') {
      out->port = host_port.substr(bracket + 2);
    }
  } else {
    const size_t colon = host_port.rfind(':');
    out->host = host_port.substr(0, colon);
    if (colon != std::string::npos) out->port = host_port.substr(colon + 1);
  }
  if (out->host.empty() || out->port.empty()) {
    *error = "cannot parse URL \"" + text + "\"";
    return false;
  }
  return true;
}

std::string UrlEncode(const std::string& text) {
  std::string out;
  char buf[4];
  for (unsigned char c : text) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += static_cast<char>(c);
    } else {
      std::snprintf(buf, sizeof(buf), "%%%02X", c);
      out += buf;
    }
  }
  return out;
}

int HttpRequest(const Url& url, const std::string& method, const std::string& path_and_query,
                const std::string& body, int idle_ms, int total_ms, std::string* response,
                std::string* error) {
  // Inactivity timeout: every byte sent or received moves the deadline, so a slow but working
  // link (e.g. an ssh tunnel) is not cut off; a stalled one is.
  const int64_t hard_deadline_ms = total_ms > 0 ? NowMs() + total_ms : INT64_MAX;
  int64_t deadline_ms = std::min(NowMs() + idle_ms, hard_deadline_ms);
  const int fd = Connect(url, deadline_ms, error);
  if (fd < 0) return -1;
  std::string request =
      method + " " + url.prefix + path_and_query + " HTTP/1.0\r\nHost: " + url.host + ":" +
      url.port +
      "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\n\r\n";
  request += body;
  size_t sent = 0;
  while (sent < request.size()) {
    const ssize_t written = send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
    if (written > 0) {
      sent += static_cast<size_t>(written);
      deadline_ms = std::min(NowMs() + idle_ms, hard_deadline_ms);
    } else if (written < 0 && errno == EINTR) {
      continue;
    } else if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
               WaitWithProgress(fd, POLLOUT, &deadline_ms, idle_ms, hard_deadline_ms)) {
      continue;
    } else {
      *error = std::string("send: ") +
               (written < 0 && errno != EAGAIN ? std::strerror(errno) : "timeout");
      close(fd);
      return -1;
    }
  }
  std::string reply;
  char buf[65536];
  for (;;) {
    const ssize_t received = recv(fd, buf, sizeof(buf), 0);
    if (received > 0) {
      deadline_ms = std::min(NowMs() + idle_ms, hard_deadline_ms);
      if (reply.size() < kMaxResponseBytes) {
        reply.append(buf, static_cast<size_t>(std::min<ssize_t>(received, kMaxResponseBytes)));
      }
      continue;
    }
    if (received == 0) break;
    if (errno == EINTR) continue;
    if ((errno == EAGAIN || errno == EWOULDBLOCK) &&
        WaitWithProgress(fd, POLLIN, &deadline_ms, idle_ms, hard_deadline_ms)) {
      continue;
    }
    *error = std::string("receive: ") +
             (errno == EAGAIN || errno == EWOULDBLOCK ? "timeout" : std::strerror(errno));
    close(fd);
    return -1;
  }
  close(fd);
  int status = 0;
  if (std::sscanf(reply.c_str(), "HTTP/%*d.%*d %d", &status) != 1) {
    *error = "malformed HTTP response";
    return -1;
  }
  const size_t header_end = reply.find("\r\n\r\n");
  if (response) *response = header_end == std::string::npos ? "" : reply.substr(header_end + 4);
  return status;
}

// ---------------------------------------------------------------------------------------------
// VictoriaMetrics

namespace {

// How long a call may take, in ms, both without progress and in total. The live push has its
// own limits (netmon.h); the import of a recording has no limit in total.
constexpr int kHealthTimeoutMs = 2000;
constexpr int kQueryTimeoutMs = 5000;  // /api/v1/series and the reset of the cache
constexpr int kDeleteTimeoutMs = 30000;
constexpr int kImportIdleTimeoutMs = 120000;

// The series of this tool for one experiment and host: xgmi_<suffix> (XGMI GPUs) and
// ualoe_<suffix> (UALoE GPUs); `suffix` is a regular expression.
std::string Selector(const std::string& suffix, const std::string& experiment,
                     const std::string& host) {
  return "{__name__=~\"(xgmi|ualoe)_" + suffix + "\",experiment=\"" + EscapeLabel(experiment) +
         "\",host=\"" + EscapeLabel(host) + "\"}";
}

}  // namespace

bool VmHealthy(const Url& url, std::string* error) {
  std::string response;
  const int status =
      HttpRequest(url, "GET", "/health", "", kHealthTimeoutMs, kHealthTimeoutMs, &response, error);
  if (status == 200) return true;
  if (status > 0) *error = "/health returned HTTP " + std::to_string(status);
  return false;
}

int VmHasSeries(const Url& url, const std::string& experiment, const std::string& host,
                std::string* error) {
  std::string response;
  // Without start/end VictoriaMetrics only looks at the last few minutes, and start=0 counts as
  // unset: ask for all time (data stamped a little in the future included).
  const std::string query = "/api/v1/series?limit=1&start=1&end=4102444800&match[]=" +
                            UrlEncode(Selector("interval_seconds", experiment, host));
  const int status =
      HttpRequest(url, "GET", query, "", kQueryTimeoutMs, kQueryTimeoutMs, &response, error);
  if (status != 200) {
    if (status > 0) {
      *error =
          "/api/v1/series returned HTTP " + std::to_string(status) + ": " + response.substr(0, 200);
    }
    return -1;
  }
  if (response.find("\"status\":\"success\"") == std::string::npos) {
    *error = "/api/v1/series: unexpected answer: " + response.substr(0, 200);
    return -1;
  }
  return response.find("\"data\":[]") == std::string::npos ? 1 : 0;
}

bool VmDeleteSeries(const Url& url, const std::string& experiment, const std::string& host,
                    std::string* error) {
  std::string response;
  const std::string selector = Selector(".*", experiment, host);
  const int status =
      HttpRequest(url, "POST", "/api/v1/admin/tsdb/delete_series?match[]=" + UrlEncode(selector),
                  "", kDeleteTimeoutMs, kDeleteTimeoutMs, &response, error);
  if (status / 100 == 2) return true;
  if (status > 0) {
    *error =
        "delete_series returned HTTP " + std::to_string(status) + ": " + response.substr(0, 200);
  }
  return false;
}

bool VmImport(const Url& url, const std::string& body, int idle_ms, int total_ms,
              std::string* error) {
  std::string response;
  const int status =
      HttpRequest(url, "POST", "/api/v1/import", body, idle_ms, total_ms, &response, error);
  if (status / 100 == 2) return true;
  if (status > 0) {
    *error = "import returned HTTP " + std::to_string(status) + ": " + response.substr(0, 200);
  }
  return false;
}

void VmResetCache(const Url& url) {
  std::string response;
  std::string error;
  HttpRequest(url, "GET", "/internal/resetRollupResultCache", "", kQueryTimeoutMs, kQueryTimeoutMs,
              &response, &error);
}

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record`

int RunRecord(const RecordOptions& options) {
  std::string error;
  std::vector<UaloeGpu> ualoe_gpus;
  if (!DiscoverUaloeGpus(options.drm_root, options.dev_root, &ualoe_gpus, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  if (!ualoe_gpus.empty()) {
    return RunUaloeRecord(options, ualoe_gpus);  // MI455X class: no XGMI ports
  }

  std::vector<XgmiGpu> xgmi_gpus;
  if (!DiscoverXgmiGpus(options.drm_root, &xgmi_gpus, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  if (xgmi_gpus.empty()) {
    std::fprintf(stderr, "error: no GPU with XGMI or UALoE links under %s\n",
                 options.drm_root.c_str());
    return 1;
  }
  return RunXgmiRecord(options, xgmi_gpus);
}

// ---------------------------------------------------------------------------------------------
// What `xgmi-netmon record` does the same way for XGMI GPUs and for UALoE GPUs

namespace {

std::atomic<bool> g_stop_requested{false};
void OnSignal(int) { g_stop_requested.store(true); }

std::string Hostname() {
  char name[256] = {};
  gethostname(name, sizeof(name) - 1);
  return name;
}

// mkdir -p; the leaf may hold files of other tools (ainic-netmon's nic_*), but no xgmi_* file
// (a recording is never overwritten).
bool PrepareDir(const std::string& dir, std::string* error) {
  for (size_t i = 1; i <= dir.size(); ++i) {
    if (i < dir.size() && dir[i] != '/') continue;
    const std::string prefix = dir.substr(0, i);
    if (mkdir(prefix.c_str(), 0755) != 0 && errno != EEXIST) {
      *error = "mkdir " + prefix + ": " + std::strerror(errno);
      return false;
    }
  }
  if (DIR* handle = opendir(dir.c_str())) {
    while (dirent* entry = readdir(handle)) {
      if (std::strncmp(entry->d_name, "xgmi", 4) == 0) {
        closedir(handle);
        *error = dir + " has xgmi-netmon files already (a recording is never overwritten)";
        return false;
      }
    }
    closedir(handle);
  }
  return true;
}

std::string Replace(std::string text, const std::string& from, const std::string& to) {
  for (size_t pos = text.find(from); pos != std::string::npos;
       pos = text.find(from, pos + to.size())) {
    text.replace(pos, from.size(), to);
  }
  return text;
}

}  // namespace

uint64_t NowNs(clockid_t clock) {
  timespec now;
  clock_gettime(clock, &now);
  return static_cast<uint64_t>(now.tv_sec) * kNsPerSecond + static_cast<uint64_t>(now.tv_nsec);
}

bool PrepareRecording(const RecordOptions& options, RecordTarget* out) {
  out->host = options.host_id.empty() ? Hostname() : options.host_id;
  if (out->host.empty() || out->host.size() > kMaxHostLength) {
    std::fprintf(stderr, "error: host id must be 1..%zu characters\n", kMaxHostLength);
    return false;
  }
  std::string dir = Replace(options.output_dir, "{host}", out->host);
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  std::string error;
  if (!PrepareDir(dir, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return false;
  }
  char absolute[PATH_MAX];
  if (!realpath(dir.c_str(), absolute)) {
    std::fprintf(stderr, "error: %s: %s\n", dir.c_str(), std::strerror(errno));
    return false;
  }
  out->dir = absolute;
  out->experiment = options.experiment;
  if (out->experiment.empty()) {
    const std::string parent = out->dir.substr(0, out->dir.find_last_of('/'));
    out->experiment = parent.substr(parent.find_last_of('/') + 1);
  }
  if (out->experiment.empty() || out->experiment.size() > kMaxExperimentLength) {
    std::fprintf(stderr, "error: experiment name must be 1..%zu characters (--experiment)\n",
                 kMaxExperimentLength);
    return false;
  }

  out->push = !options.push_url.empty();
  if (out->push) {
    if (!ParseUrl(options.push_url, &out->url, &error) || !VmHealthy(out->url, &error)) {
      std::fprintf(stderr, "error: VictoriaMetrics at %s: %s\n", options.push_url.c_str(),
                   error.c_str());
      return false;
    }
    const int existing = VmHasSeries(out->url, out->experiment, out->host, &error);
    if (existing != 0) {
      if (existing < 0) {
        std::fprintf(stderr, "error: VictoriaMetrics at %s: %s\n", options.push_url.c_str(),
                     error.c_str());
      } else {
        std::fprintf(
            stderr,
            "error: VictoriaMetrics already has xgmi data for experiment \"%s\", host \"%s\"; "
            "record into another experiment, or import with --replace\n",
            out->experiment.c_str(), out->host.c_str());
      }
      return false;
    }
  }

  const int lock_fd =
      open((out->dir + "/xgmi.lock").c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (lock_fd < 0) {
    std::fprintf(stderr, "error: %s/xgmi.lock: %s\n", out->dir.c_str(), std::strerror(errno));
    return false;
  }
  const std::string lock_text = "pid " + std::to_string(getpid()) + "\nhost " + out->host +
                                "\nstart_real_ns " + std::to_string(NowNs(CLOCK_REALTIME)) + "\n";
  WriteAll(lock_fd, lock_text.data(), lock_text.size(), &error);
  close(lock_fd);
  return true;
}

void InstallStopHandlers() {
  struct sigaction action{};
  action.sa_handler = OnSignal;
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
}

bool StopRequested() { return g_stop_requested.load(); }

void PushBody(const Url& url, const std::string& body, uint64_t points, PushStats* stats,
              uint64_t* last_warn_ns) {
  std::string error;
  ++stats->requests;
  if (VmImport(url, body, kPushIdleTimeoutMs, kPushTotalTimeoutMs, &error)) {
    stats->pushed_points += points;
    return;
  }
  ++stats->failed_requests;
  stats->failed_points += points;
  stats->last_error = error;
  const uint64_t now_ns = NowNs(CLOCK_MONOTONIC);
  if (now_ns - *last_warn_ns > kPushWarnPeriodNs) {
    std::fprintf(stderr, "push failed, %llu points dropped (recording continues): %s\n",
                 static_cast<unsigned long long>(points), error.c_str());
    *last_warn_ns = now_ns;
  }
}

std::string PushStatsJson(const std::string& push_url, const PushStats& stats) {
  return "  \"push\": {\"url\": " + JsonString(push_url) +
         ", \"requests\": " + std::to_string(stats.requests) +
         ", \"failed_requests\": " + std::to_string(stats.failed_requests) +
         ", \"pushed_points\": " + std::to_string(stats.pushed_points) +
         ", \"failed_points\": " + std::to_string(stats.failed_points) +
         ", \"counter_decreases\": " + std::to_string(stats.rates.decreases) +
         ", \"implausible\": " + std::to_string(stats.rates.implausible) +
         ", \"last_error\": " + JsonString(stats.last_error) + "},\n";
}

bool WriteMetaFile(const std::string& dir, const std::string& json, std::string* error) {
  const std::string tmp_path = dir + "/xgmi_meta.json.tmp";
  const int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    *error = tmp_path + ": " + std::strerror(errno);
    return false;
  }
  const bool ok = WriteAll(fd, json.data(), json.size(), error);
  close(fd);
  if (!ok) return false;
  if (rename(tmp_path.c_str(), (dir + "/xgmi_meta.json").c_str()) != 0) {
    *error = std::string("rename xgmi_meta.json: ") + std::strerror(errno);
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon import`

namespace {

struct XgmiFile {
  std::string path;
  XgmiFileHeader header;
  std::vector<XgmiRecord> records;
  size_t partial_bytes = 0;
};

struct UaloeFile {
  std::string path;
  UaloeRecording recording;
};

// One recording directory: the files of one host, one file per GPU.
struct HostRecording {
  std::string dir;
  std::string host;
  std::vector<XgmiFile> xgmi_files;    // XGMI GPUs
  std::vector<UaloeFile> ualoe_files;  // UALoE GPUs
};

bool IsRecordingFileName(const std::string& name, const char* prefix) {
  const size_t prefix_size = std::char_traits<char>::length(prefix);
  return name.compare(0, prefix_size, prefix) == 0 && name.size() > prefix_size + 4 &&
         name.compare(name.size() - 4, 4, ".bin") == 0;
}

bool ReadHostRecording(const std::string& dir, HostRecording* out, std::string* error) {
  DIR* handle = opendir(dir.c_str());
  if (!handle) {
    *error = "cannot open " + dir;
    return false;
  }
  std::vector<std::string> xgmi_paths;
  std::vector<std::string> ualoe_paths;
  while (dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    // xgmi_gpu<N>.bin; gpu<N>.bin is the name of the first version
    if (IsRecordingFileName(name, "xgmi_gpu") || IsRecordingFileName(name, "gpu")) {
      xgmi_paths.push_back(dir + "/" + name);
    } else if (IsRecordingFileName(name, "xgmi_ualoe_gpu")) {
      ualoe_paths.push_back(dir + "/" + name);
    }
  }
  closedir(handle);
  if (xgmi_paths.empty() && ualoe_paths.empty()) {
    *error = dir + ": no xgmi_gpu<N>.bin or xgmi_ualoe_gpu<N>.bin files";
    return false;
  }
  std::sort(xgmi_paths.begin(), xgmi_paths.end());
  std::sort(ualoe_paths.begin(), ualoe_paths.end());
  out->dir = dir;
  for (const std::string& path : ualoe_paths) {
    UaloeFile ualoe_file;
    ualoe_file.path = path;
    if (!ReadUaloeRecording(path, &ualoe_file.recording, error)) return false;
    const std::string host = ualoe_file.recording.header.host;
    if (!out->host.empty() && host != out->host) {
      *error = dir + ": files of different hosts (" + out->host + ", " + host + ")";
      return false;
    }
    out->host = host;
    out->ualoe_files.push_back(std::move(ualoe_file));
  }
  for (const std::string& path : xgmi_paths) {
    XgmiFile xgmi_file;
    xgmi_file.path = path;
    if (!ReadXgmiRecording(path, &xgmi_file.header, &xgmi_file.records, &xgmi_file.partial_bytes,
                           error)) {
      return false;
    }
    const std::string host = xgmi_file.header.host;
    if (!out->host.empty() && host != out->host) {
      *error = dir + ": files of different hosts (" + out->host + ", " + host + ")";
      return false;
    }
    out->host = host;
    out->xgmi_files.push_back(std::move(xgmi_file));
  }
  return true;
}

std::string UtcTime(uint64_t real_ns) {
  const time_t seconds = static_cast<time_t>(real_ns / kNsPerSecond);
  tm utc;
  gmtime_r(&seconds, &utc);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%d %H:%M:%S", &utc);
  return text;
}

}  // namespace

int RunImport(const ImportOptions& options) {
  std::string error;
  std::vector<HostRecording> host_recordings(options.dirs.size());
  std::string experiment = options.experiment;
  std::set<std::string> seen_hosts;
  for (size_t i = 0; i < options.dirs.size(); ++i) {
    if (!ReadHostRecording(options.dirs[i], &host_recordings[i], &error)) {
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return 1;
    }
    if (!seen_hosts.insert(host_recordings[i].host).second) {
      std::fprintf(stderr, "error: host \"%s\" appears in more than one recording\n",
                   host_recordings[i].host.c_str());
      return 1;
    }
    std::vector<std::string> experiments;
    for (const XgmiFile& file : host_recordings[i].xgmi_files) {
      experiments.push_back(file.header.experiment);
    }
    for (const UaloeFile& file : host_recordings[i].ualoe_files) {
      experiments.push_back(file.recording.header.experiment);
    }
    for (const std::string& name : experiments) {
      if (options.experiment.empty() && !experiment.empty() && name != experiment) {
        std::fprintf(
            stderr,
            "error: recordings of different experiments (\"%s\", \"%s\"); use --experiment\n",
            experiment.c_str(), name.c_str());
        return 1;
      }
      if (options.experiment.empty()) experiment = name;
    }
  }

  Url url;
  if (!ParseUrl(options.url, &url, &error) || !VmHealthy(url, &error)) {
    std::fprintf(stderr, "error: VictoriaMetrics at %s: %s\n", options.url.c_str(), error.c_str());
    return 1;
  }
  for (const HostRecording& host_recording : host_recordings) {
    const int existing = VmHasSeries(url, experiment, host_recording.host, &error);
    if (existing < 0) {
      std::fprintf(stderr, "error: VictoriaMetrics: %s\n", error.c_str());
      return 1;
    }
    if (existing && !options.replace) {
      std::fprintf(
          stderr,
          "error: VictoriaMetrics already has xgmi data for experiment \"%s\", host \"%s\" "
          "(e.g. from the live push); use --replace to replace it\n",
          experiment.c_str(), host_recording.host.c_str());
      return 1;
    }
    if (existing && !VmDeleteSeries(url, experiment, host_recording.host, &error)) {
      std::fprintf(stderr, "error: VictoriaMetrics: %s\n", error.c_str());
      return 1;
    }
  }

  constexpr size_t kBodyLimitBytes = 16 << 20;
  constexpr uint64_t kFlushPoints = 1000000;
  RateStats total_stats;
  uint64_t num_records = 0;
  uint64_t first_real_ns = UINT64_MAX;
  uint64_t last_real_ns = 0;
  std::string body;
  auto flush = [&]() {
    if (body.empty()) return true;
    if (!VmImport(url, body, kImportIdleTimeoutMs, /*total_ms=*/0, &error)) return false;
    body.clear();
    return true;
  };
  for (const HostRecording& host_recording : host_recordings) {
    for (const XgmiFile& file : host_recording.xgmi_files) {
      XgmiRateCalc calc(experiment, host_recording.host, file.header.gpu_index, file.header.peer,
                        file.header.link_max, (file.header.flags & kXgmiFlagPcie) != 0);
      for (const XgmiRecord& record : file.records) {
        calc.Add(record);
        if (calc.pending() >= kFlushPoints) calc.Flush(&body);
        if (body.size() > kBodyLimitBytes && !flush()) {
          std::fprintf(stderr, "error: import incomplete, rerun with --replace: %s\n",
                       error.c_str());
          return 1;
        }
      }
      calc.Flush(&body);
      num_records += file.records.size();
      if (!file.records.empty()) {
        first_real_ns = std::min(first_real_ns, file.records.front().real_ns);
        last_real_ns = std::max(last_real_ns, file.records.back().real_ns);
      }
      if (file.partial_bytes) {
        std::fprintf(stderr, "note: %s ends with a partial record (%zu bytes, dropped)\n",
                     file.path.c_str(), file.partial_bytes);
      }
      const RateStats& stats = calc.stats();
      total_stats.intervals += stats.intervals;
      total_stats.points += stats.points;
      total_stats.stale += stats.stale;
      total_stats.decreases += stats.decreases;
      total_stats.implausible += stats.implausible;
    }
    auto record = std::make_unique<UaloeRecord>();
    for (const UaloeFile& file : host_recording.ualoe_files) {
      const UaloeFileHeader& header = file.recording.header;
      UaloeRateCalc calc(experiment, host_recording.host, header.gpu_index, UaloePortsOf(header),
                         header.port_max);
      for (size_t i = 0; i < file.recording.count; ++i) {
        file.recording.Get(i, record.get());
        calc.Add(*record);
        if (calc.pending() >= kFlushPoints) calc.Flush(&body);
        if (body.size() > kBodyLimitBytes && !flush()) {
          std::fprintf(stderr, "error: import incomplete, rerun with --replace: %s\n",
                       error.c_str());
          return 1;
        }
        if (i == 0) first_real_ns = std::min(first_real_ns, record->real_ns);
        if (i + 1 == file.recording.count) last_real_ns = std::max(last_real_ns, record->real_ns);
      }
      calc.Flush(&body);
      num_records += file.recording.count;
      if (file.recording.partial_bytes) {
        std::fprintf(stderr, "note: %s ends with a partial record (%zu bytes, dropped)\n",
                     file.path.c_str(), file.recording.partial_bytes);
      }
      const RateStats& stats = calc.stats();
      total_stats.intervals += stats.intervals;
      total_stats.points += stats.points;
      total_stats.stale += stats.stale;
      total_stats.decreases += stats.decreases;
      total_stats.implausible += stats.implausible;
    }
  }
  if (!flush()) {
    std::fprintf(stderr, "error: import incomplete, rerun with --replace: %s\n", error.c_str());
    return 1;
  }
  VmResetCache(url);
  std::fprintf(stderr, "imported experiment \"%s\": %zu host(s), %llu records, %llu points\n",
               experiment.c_str(), host_recordings.size(),
               static_cast<unsigned long long>(num_records),
               static_cast<unsigned long long>(total_stats.points));
  if (num_records) {
    std::fprintf(stderr, "time range (UTC): %s .. %s\n", UtcTime(first_real_ns).c_str(),
                 UtcTime(last_real_ns).c_str());
  }
  std::fprintf(
      stderr,
      "dropped intervals: %llu counter decreases, %llu implausible, %llu stale timestamps\n",
      static_cast<unsigned long long>(total_stats.decreases),
      static_cast<unsigned long long>(total_stats.implausible),
      static_cast<unsigned long long>(total_stats.stale));
  return 0;
}

}  // namespace mori::xgmi_netmon
