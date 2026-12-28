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
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace mori::umbp::flow {

// A standalone process represents one serving instance. Its logical L1
// counters, completed ranged traffic and tier I/O are different views of
// overlapping work. Never add the three to obtain physical link traffic.
enum class Event {
  Probe,
  Lookup,
  Fetch,
  Load,
  Ahead,
  Eviction,
  LocalCopy,
  PeerCopy,
  StoreRead,
  StoreWrite,
  Duplicate,
  DramResolve,
  SsdResolve,
  DramCommit,
  SsdCommit,
  DramEvict,
  SsdEvict,
  Demote,
  Promote,
  Count
};
struct Delta {
  uint64_t ok = 0;
  uint64_t bytes = 0;
  uint64_t miss = 0;
  uint64_t failed = 0;
  uint64_t busy = 0;
};

struct Ledger;
extern std::atomic<bool> enabled;
inline bool Enabled() noexcept { return enabled.load(std::memory_order_relaxed); }

// No allocations, I/O or per-key labels on the request path. Take one
// reference per enabled batch and aggregate routing before updating totals.
class Batch {
 public:
  explicit Batch(Event event) noexcept;
  ~Batch();
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;
  explicit operator bool() const noexcept { return bool(ledger_); }
  void Add(std::string_view node, Delta delta) noexcept;
  void Peer(size_t peer_index, Delta delta) noexcept;
  static constexpr size_t kMaxPeers = 8;
  static constexpr size_t kEndpoints = kMaxPeers + 2;  // self and unassigned

 private:
  Event event_;
  bool dirty_ = false;
  std::shared_ptr<Ledger> ledger_;
  // Even an empty Delta has default member initializers. Leave the 400-byte
  // payload uninitialized on the disabled fast path.
  std::optional<std::array<Delta, kEndpoints>> totals_;
};

void RecordLocal(Event event, Delta delta) noexcept;
inline void Record(Event event, Delta delta) noexcept {
  if (Enabled()) RecordLocal(event, delta);
}

// Start after configuration, before serving. Drain serving work before
// releasing the session. Capture errors never fail the serving process.
class Session {
 public:
  static std::unique_ptr<Session> StartFromEnv() noexcept;
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

 private:
  Session();
  struct Writer;
  std::unique_ptr<Writer> writer_;
};

}  // namespace mori::umbp::flow
