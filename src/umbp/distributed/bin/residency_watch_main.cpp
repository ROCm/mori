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

// umbp_residency_watch: example consumer of the master's residency event
// stream (src/umbp/doc/residency-events.md).
//
//   umbp_residency_watch <master host:port> [--duration SEC] [--quiet]
//
// Subscribes with a snapshot, applies every event to a ResidencyView (the set
// of (key, node, tier, logical tier) locations plus the node table), and
// prints each event as one JSON line. When the stream breaks it resumes after
// the last sequence number it applied; when the master no longer has those
// events (or restarted) it starts over from a fresh snapshot. On exit (after
// --duration, or on SIGINT / SIGTERM) it prints the location set it holds,
// with "complete": false and exit status 3 if it stopped before a snapshot
// finished (that set is only part of the state), or exit status 4 if nothing
// ever came back from the master (not reachable, or never answered).

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/master/residency_view.h"
#include "umbp/distributed/tier_proto.h"
#include "umbp/distributed/types.h"

namespace {

// std::atomic rather than volatile sig_atomic_t: the canceller thread reads it
// too. A lock-free atomic is safe to set from a signal handler.
std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop = true; }

int Usage(const char* argv0, const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "%s\n", error.c_str());
  std::fprintf(stderr,
               "usage: %s <master host:port> [--duration SEC] [--quiet]\n"
               "exit status: 0; 1 if the master refuses the subscription or has no\n"
               "stream; 3 if stopped before a snapshot finished (the printed set is\n"
               "then partial); 4 if nothing ever came back from the master\n",
               argv0);
  return 2;
}

// A finite, non-negative number of seconds, or false.
bool ParseSeconds(const char* text, double* out) {
  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(text, &end);
  if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) || value < 0) {
    return false;
  }
  *out = value;
  return true;
}

std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
      continue;
    }
    out.push_back(c);
  }
  return out + "\"";
}

void PrintEvent(const ::umbp::ResidencyEvent& ev) {
  std::string line = "{\"seq\":" + std::to_string(ev.seq()) + ",\"kind\":\"" +
                     ::umbp::ResidencyEvent::Kind_Name(ev.kind()) + "\",\"reason\":\"" +
                     ::umbp::ResidencyEvent::Reason_Name(ev.reason()) + "\"";
  switch (ev.kind()) {
    case ::umbp::ResidencyEvent::PUT:
    case ::umbp::ResidencyEvent::EVICT:
      line += ",\"key\":" + Quote(ev.key()) + ",\"node_id\":" + Quote(ev.node_id()) +
              ",\"tier\":\"" + mori::umbp::TierTypeName(mori::umbp::TierFromProto(ev.tier())) +
              "\",\"logical_tier\":" + Quote(ev.logical_tier()) +
              ",\"size\":" + std::to_string(ev.size());
      break;
    case ::umbp::ResidencyEvent::NODE_UP:
    case ::umbp::ResidencyEvent::NODE_DOWN:
      line +=
          ",\"node_id\":" + Quote(ev.node_id()) + ",\"peer_address\":" + Quote(ev.peer_address());
      break;
    default:
      break;
  }
  if (ev.time_ms() != 0) line += ",\"time_ms\":" + std::to_string(ev.time_ms());
  std::printf("%s}\n", line.c_str());
  std::fflush(stdout);
}

// `complete` is false while a snapshot is still arriving: the view then holds
// only part of the state.
void PrintView(const mori::umbp::ResidencyView& view, bool complete) {
  std::printf("{\"complete\":%s,\"nodes\":{", complete ? "true" : "false");
  bool first = true;
  for (const auto& [node, peer] : view.Nodes()) {
    std::printf("%s%s:%s", first ? "" : ",", Quote(node).c_str(), Quote(peer).c_str());
    first = false;
  }
  std::printf("},\"locations\":{");
  first = true;
  for (const auto& [key, copies] : view.Locations()) {
    std::printf("%s%s:[", first ? "" : ",", Quote(key).c_str());
    bool first_copy = true;
    for (const auto& [copy, size] : copies) {
      std::printf("%s[%s,\"%s\",%s,%llu]", first_copy ? "" : ",", Quote(copy.node_id).c_str(),
                  mori::umbp::TierTypeName(mori::umbp::TierFromProto(copy.tier)),
                  Quote(copy.logical_tier).c_str(), static_cast<unsigned long long>(size));
      first_copy = false;
    }
    std::printf("]");
    first = false;
  }
  std::printf("}}\n");
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
    return Usage(argv[0], "");
  }
  const std::string master = argv[1];
  double duration_sec = 0;
  bool quiet = false;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--duration") == 0) {
      if (i + 1 >= argc || !ParseSeconds(argv[++i], &duration_sec)) {
        return Usage(argv[0], "--duration expects a number of seconds");
      }
    } else if (std::strcmp(argv[i], "--quiet") == 0) {
      quiet = true;
    } else {
      return Usage(argv[0], std::string("unknown option: ") + argv[i]);
    }
  }
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(static_cast<int64_t>(duration_sec * 1000));
  auto expired = [&] { return duration_sec > 0 && std::chrono::steady_clock::now() >= deadline; };

  auto stub =
      ::umbp::UMBPMaster::NewStub(grpc::CreateChannel(master, grpc::InsecureChannelCredentials()));
  mori::umbp::ResidencyView view;
  uint64_t last_seq = 0;
  uint64_t epoch = 0;
  bool need_snapshot = true;
  bool heard = false;  // anything at all came back from the master
  // Consecutive streams that ended without progress: no live event, no
  // finished snapshot, and open for less than kSettled.
  int failures = 0;
  constexpr auto kSettled = std::chrono::seconds(30);

  while (!g_stop && !expired()) {
    ::umbp::WatchResidencyRequest req;
    if (need_snapshot) {
      req.set_snapshot(true);
      view.Clear();  // the snapshot is the whole state
    } else {
      req.set_after_seq(last_seq);
      req.set_epoch(epoch);
    }
    grpc::ClientContext ctx;
    std::atomic<bool> done{false};
    // Cancels the call on SIGINT or at the deadline; Read() then returns false.
    std::thread canceller([&] {
      while (!done && !g_stop && !expired())
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      ctx.TryCancel();
    });
    // Joined on every way out of this iteration, an exception included (a
    // joinable std::thread destroyed would end the process).
    struct JoinCanceller {
      std::atomic<bool>* done;
      std::thread* thread;
      ~JoinCanceller() {
        *done = true;
        if (thread->joinable()) thread->join();
      }
    } join_canceller{&done, &canceller};
    const auto opened = std::chrono::steady_clock::now();
    auto reader = stub->WatchResidency(&ctx, req);
    ::umbp::ResidencyEvent ev;
    while (reader->Read(&ev)) {
      heard = true;
      epoch = ev.epoch();
      if (ev.kind() == ::umbp::ResidencyEvent::SNAPSHOT_END) {
        last_seq = ev.seq();
        need_snapshot = false;
        failures = 0;
      } else {
        view.Apply(ev);
        if (ev.seq() != 0) {
          last_seq = ev.seq();
          failures = 0;
        }
      }
      if (!quiet) PrintEvent(ev);
    }
    const grpc::Status status = reader->Finish();
    done = true;
    canceller.join();
    // A server-side answer (not UNAVAILABLE) means the master was reached.
    if (status.error_code() != grpc::StatusCode::UNAVAILABLE &&
        status.error_code() != grpc::StatusCode::DEADLINE_EXCEEDED &&
        status.error_code() != grpc::StatusCode::CANCELLED) {
      heard = true;
    }
    // A stream that stayed open that long was no failure loop (an idle master
    // sends nothing), so its end does not lengthen the next pause.
    if (std::chrono::steady_clock::now() - opened >= kSettled) failures = 0;
    if (g_stop || expired()) break;
    std::fprintf(stderr, "[watch] stream ended: %d %s\n", static_cast<int>(status.error_code()),
                 status.error_message().c_str());
    // Refusals no retry changes: the stream is off, the request is invalid,
    // or the master predates WatchResidency.
    if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
      std::fprintf(stderr,
                   "[watch] the master has no residency stream (older than WatchResidency)\n");
      return 1;
    }
    if (status.error_code() == grpc::StatusCode::FAILED_PRECONDITION ||
        status.error_code() == grpc::StatusCode::INVALID_ARGUMENT) {
      return 1;
    }
    // Lost our place (too far behind, or a restarted master): start over.
    if (status.error_code() == grpc::StatusCode::OUT_OF_RANGE) need_snapshot = true;
    // Back off while nothing gets through, e.g. a buffer too small to cover
    // one snapshot: 1s, 2s, 4s, ... up to 30s.
    const auto pause = std::chrono::seconds(std::min(30, 1 << std::min(failures, 5)));
    ++failures;
    const auto resume = std::chrono::steady_clock::now() + pause;
    while (!g_stop && !expired() && std::chrono::steady_clock::now() < resume) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  PrintView(view, !need_snapshot);
  if (!heard) {
    std::fprintf(stderr, "[watch] nothing came back from %s: is the master reachable?\n",
                 master.c_str());
    return 4;
  }
  if (need_snapshot) {
    std::fprintf(stderr, "[watch] stopped before a snapshot finished; the view is partial\n");
    return 3;
  }
  return 0;
}
