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
#include "umbp/common/flow_capture.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mori::umbp::flow {
namespace {
using namespace std::chrono;
constexpr const char* names[] = {"probe",       "lookup",      "fetch",      "load",
                                 "ahead",       "eviction",    "local_copy", "peer_copy",
                                 "store_read",  "store_write", "duplicate",  "dram_resolve",
                                 "ssd_resolve", "dram_commit", "ssd_commit", "dram_evict",
                                 "ssd_evict",   "demote",      "promote"};
static_assert(std::size(names) == static_cast<size_t>(Event::Count));
constexpr size_t other = Batch::kEndpoints - 1;
std::mutex lifecycle;
std::shared_ptr<Ledger> active;

std::string Env(const char* key) {
  const char* p = std::getenv(key);
  return p ? p : "";
}
void Require(bool ok) {
  if (!ok) throw std::invalid_argument("check UMBP_FLOW configuration");
}
void Label(const std::string& s) {
  Require(
      !s.empty() && s.size() <= 32 && s != "other" &&
      s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") ==
          std::string::npos);
}
std::vector<std::string> List(const char* name) {
  const std::string raw = Env(name);
  Require(raw.size() <= 4096 && (raw.empty() || raw.back() != ','));
  std::istringstream in(raw);
  std::vector<std::string> v;
  std::string token;
  while (std::getline(in, token, ',')) {
    Require(!token.empty() && v.size() < Batch::kMaxPeers);
    v.push_back(token);
  }
  return v;
}
uint64_t Sum(uint64_t a, uint64_t b) {
  return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max()
                                                      : a + b;
}
void Merge(Delta& dst, const Delta& x) {
  dst.ok = Sum(dst.ok, x.ok);
  dst.bytes = Sum(dst.bytes, x.bytes);
  dst.miss = Sum(dst.miss, x.miss);
  dst.failed = Sum(dst.failed, x.failed);
  dst.busy = Sum(dst.busy, x.busy);
}
bool Empty(const Delta& v) { return !(v.ok || v.bytes || v.miss || v.failed || v.busy); }
}  // namespace

std::atomic<bool> enabled{false};

struct Ledger {
  using Counters = std::array<std::array<Delta, Batch::kEndpoints>, std::size(names)>;
  std::mutex mutex;
  Counters counters{};
  bool sealed = false;
  // Only validated display aliases ever reach the file.
  std::array<std::string, Batch::kEndpoints> labels;
  std::vector<std::pair<std::string, size_t>> nodes;
  std::vector<size_t> peers;
  size_t Endpoint(const std::string& alias) {
    Label(alias);
    Require(alias != labels[0]);
    for (size_t i = 1; i < other; ++i) {
      if (labels[i].empty()) labels[i] = alias;
      if (labels[i] == alias) return i;
    }
    throw std::invalid_argument("too many UMBP_FLOW peer aliases");
  }
};

// The common single-endpoint path needs no routing table or scratch array.
void RecordLocal(Event event, Delta delta) noexcept {
  if (static_cast<size_t>(event) >= std::size(names) || Empty(delta)) return;
  auto ledger = std::atomic_load(&active);
  if (!ledger) return;
  std::lock_guard<std::mutex> hold(ledger->mutex);
  if (!ledger->sealed) Merge(ledger->counters[static_cast<size_t>(event)][0], delta);
}

Batch::Batch(Event event) noexcept : event_(event) {
  if (Enabled() && static_cast<size_t>(event) < std::size(names)) {
    ledger_ = std::atomic_load(&active);
    if (ledger_) totals_.emplace();
  }
}
Batch::~Batch() {
  if (!dirty_) return;
  std::lock_guard<std::mutex> hold(ledger_->mutex);
  if (ledger_->sealed) return;
  auto& row = ledger_->counters[static_cast<size_t>(event_)];
  for (size_t i = 0; i < totals_->size(); ++i)
    if (!Empty((*totals_)[i])) Merge(row[i], (*totals_)[i]);
}
void Batch::Add(std::string_view node, Delta delta) noexcept {
  if (!ledger_) return;
  dirty_ = true;
  size_t index = node.empty() ? 0 : other;
  for (const auto& p : ledger_->nodes)
    if (node == p.first) {
      index = p.second;
      break;
    }
  Merge((*totals_)[index], delta);
}
void Batch::Peer(size_t peer_index, Delta delta) noexcept {
  if (!ledger_) return;
  dirty_ = true;
  Merge((*totals_)[peer_index < ledger_->peers.size() ? ledger_->peers[peer_index] : other], delta);
}

struct Session::Writer {
  std::shared_ptr<Ledger> ledger = std::make_shared<Ledger>();
  std::string run = Env("UMBP_FLOW_RUN"), id = Env("UMBP_FLOW_INSTANCE"),
              role = Env("UMBP_FLOW_ROLE");
  int period = 1000;
  int fd = -1;
  uint64_t seq = 0, bytes = 0;
  std::thread worker;
  std::mutex mutex;
  std::condition_variable cv;
  bool stopping = false;
  bool installed = false;

  void Open(const std::string& path) {
    Label(id);
    Label(run);
    Require(role == "prefill" || role == "decode");
    const auto ms = Env("UMBP_FLOW_MS");
    if (!ms.empty()) {
      const auto parsed = std::from_chars(ms.data(), ms.data() + ms.size(), period);
      Require(parsed.ec == std::errc{} && parsed.ptr == ms.data() + ms.size() && period >= 100 &&
              period <= 60000);
    }
    ledger->labels[0] = id;
    ledger->labels[other] = "other";
    for (const auto& alias : List("UMBP_FLOW_L1_PEERS"))
      ledger->peers.push_back(ledger->Endpoint(alias));
    for (const auto& entry : List("UMBP_FLOW_STORE_NODES")) {
      const auto pos = entry.find('=');
      Require(pos != std::string::npos && pos > 0);
      const auto raw = entry.substr(0, pos);
      for (const auto& p : ledger->nodes) Require(p.first != raw);
      ledger->nodes.emplace_back(raw, ledger->Endpoint(entry.substr(pos + 1)));
    }
    fd = ::open(path.c_str(), O_EXCL | O_CREAT | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("cannot exclusively create UMBP_FLOW_PATH");
    if (!Snapshot("start")) throw std::runtime_error("cannot write initial snapshot");
    worker = std::thread([this] { Loop(); });
  }

  bool Snapshot(const char* phase) noexcept {
    try {
      Ledger::Counters copy;
      int64_t wall, mono;
      {
        // Never hold a metrics lock while formatting or writing a snapshot.
        std::lock_guard<std::mutex> hold(ledger->mutex);
        wall = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
        mono = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
        copy = ledger->counters;
      }
      std::ostringstream s;
      s.imbue(std::locale::classic());
      s << "{\"schema\":1,\"run\":\"" << run << "\",\"instance\":\"" << id << "\",\"role\":\""
        << role << "\",\"period_ms\":" << period << ",\"seq\":" << seq++ << ",\"wall_us\":" << wall
        << ",\"mono_us\":" << mono << ",\"phase\":\"" << phase << "\"";
      if (std::string_view(phase) == "start") {
        s << ",\"peers\":[";
        for (size_t i = 0; i < ledger->peers.size(); ++i)
          s << (i ? ",\"" : "\"") << ledger->labels[ledger->peers[i]] << "\"";
        s << "],\"nodes\":[";
        for (size_t i = 0; i < ledger->nodes.size(); ++i)
          s << (i ? ",\"" : "\"") << ledger->labels[ledger->nodes[i].second] << "\"";
        s << "]";
      }
      s << ",\"rows\":[";
      bool comma = false;
      for (size_t e = 0; e < copy.size(); ++e) {
        for (size_t j = 0; j < copy[e].size(); ++j) {
          const auto& v = copy[e][j];
          if (Empty(v)) continue;
          if (comma) s << ',';
          comma = true;
          s << "[\"" << names[e] << "\",\"" << ledger->labels[j] << "\"," << v.ok << ',' << v.bytes
            << ',' << v.miss << ',' << v.failed << ',' << v.busy << ']';
        }
      }
      s << "]}\n";
      const auto line = s.str();
      if (bytes + line.size() > 64ULL * 1024 * 1024) return false;
      for (size_t i = 0; i < line.size();) {
        const auto done = ::write(fd, line.data() + i, line.size() - i);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) return false;
        i += static_cast<size_t>(done);
      }
      bytes += line.size();
      return true;
    } catch (...) {
      return false;
    }
  }

  void Loop() noexcept {
    std::unique_lock<std::mutex> guard(mutex);
    while (!stopping) {
      // Align regular samples to UTC boundaries. Duration calculations use
      // the actual steady clock, including the first and last partial bins.
      const auto ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
      if (cv.wait_for(guard, milliseconds(period - ms % period), [this] { return stopping; }))
        break;
      guard.unlock();
      if (!Snapshot("tick")) {
        enabled.store(false, std::memory_order_relaxed);
        std::fputs("[UMBP flow] capture stopped at size limit or write failure\n", stderr);
        return;
      }
      guard.lock();
    }
    guard.unlock();
    if (!Snapshot("stop")) std::fputs("[UMBP flow] final snapshot failed\n", stderr);
  }

  ~Writer() {
    // Serialize a successful installation through its final snapshot. On
    // failed startup Open is still running under the same lifecycle lock.
    std::unique_lock<std::mutex> lock(lifecycle, std::defer_lock);
    if (installed) {
      lock.lock();
      enabled.store(false, std::memory_order_relaxed);
      std::atomic_store(&active, std::shared_ptr<Ledger>{});
      std::lock_guard<std::mutex> hold(ledger->mutex);
      ledger->sealed = true;
    }
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> guard(mutex);
        stopping = true;
      }
      cv.notify_one();
      worker.join();
    }
    if (fd >= 0) ::close(fd);
  }
};

Session::Session() : writer_(std::make_unique<Writer>()) {}
Session::~Session() = default;
std::unique_ptr<Session> Session::StartFromEnv() noexcept {
  try {
    const auto path = Env("UMBP_FLOW_PATH");
    if (path.empty()) return nullptr;
    std::lock_guard<std::mutex> lock(lifecycle);
    if (std::atomic_load(&active)) throw std::runtime_error("another capture is active");
    auto out = std::unique_ptr<Session>(new Session);
    out->writer_->Open(path);
    out->writer_->installed = true;
    std::atomic_store(&active, out->writer_->ledger);
    enabled.store(true, std::memory_order_relaxed);
    return out;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[UMBP flow] capture disabled: %s\n", e.what());
  } catch (...) {
    std::fputs("[UMBP flow] capture disabled\n", stderr);
  }
  return nullptr;
}
}  // namespace mori::umbp::flow
