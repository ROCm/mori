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

// Residency event stream: every change to the master's set of key locations
// (put / evict on any tier, nodes joining and leaving), numbered and kept in a
// bounded in-memory log that WatchResidency streams to consumers.
// Schema: ResidencyEvent in umbp.proto; guarantees: src/umbp/doc/residency-events.md.
//
// The metadata store appends to the log in the same critical section that
// mutates a location, so per location the log order is the store's order.
// Events are kept behind shared pointers, so a consumer's read copies
// pointers, not events, and holds the log's lock only for that. A consumer is
// never waited for: one that falls more than `capacity` events behind loses
// its place and must resubscribe.

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "umbp/distributed/types.h"

namespace mori::umbp {

struct ResidencyEvent {
  enum class Kind : int {
    UNKNOWN = 0,
    PUT = 1,           // (key, node_id, tier, logical_tier) became resident
    EVICT = 2,         // that location is gone
    NODE_UP = 3,       // node_id registered
    NODE_DOWN = 4,     // node_id unregistered or expired; EVICTs for its keys follow
    SNAPSHOT_END = 5,  // stream-only marker: the requested snapshot is complete
  };
  enum class Reason : int {
    UNKNOWN = 0,
    HEARTBEAT = 1,          // a heartbeat's ADD / REMOVE
    FULL_SYNC = 2,          // a full-sync heartbeat replaced the node's locations
    NODE_UNREGISTERED = 3,  // the node unregistered
    NODE_EXPIRED = 4,       // the reaper expired the node
    SNAPSHOT = 5,           // state at subscription, not a change
    REGISTERED = 6,         // NODE_UP from a registration
  };

  uint64_t seq = 0;  // 0 on snapshot entries
  Kind kind = Kind::UNKNOWN;
  Reason reason = Reason::UNKNOWN;
  std::string key;
  std::string node_id;
  TierType tier = TierType::UNKNOWN;
  std::string logical_tier;
  uint64_t size = 0;         // PUT and EVICT
  std::string node_address;  // NODE_UP, NODE_DOWN
  std::string peer_address;  // NODE_UP, NODE_DOWN
  int64_t time_ms = 0;       // Unix epoch ms of the change
};

using ResidencyEventPtr = std::shared_ptr<const ResidencyEvent>;

class ResidencyEventLog {
 public:
  // Keeps the most recent `capacity` events (at least 1).
  explicit ResidencyEventLog(size_t capacity);

  ResidencyEventLog(const ResidencyEventLog&) = delete;
  ResidencyEventLog& operator=(const ResidencyEventLog&) = delete;

  // Assigns the next sequence number (from 1) and keeps the event, dropping
  // the oldest once full. Readers hold the lock only to copy pointers.
  void Append(ResidencyEvent event);
  // Appends every event in `*events` (in order, consecutive seqs) under one
  // lock acquisition, and leaves `*events` empty. The events are moved into
  // their shared allocations before the lock is taken, and the ones dropped
  // to make room are freed after it is released.
  void AppendBatch(std::vector<ResidencyEvent>* events);

  enum class ReadStatus {
    OK,         // *out has the next events after `after` (possibly none yet)
    TRUNCATED,  // events right after `after` were already dropped
    AHEAD,      // `after` is past the newest event (a different log instance)
  };
  // Appends to *out up to `max_events` events with seq > after, in order: the
  // log's own (immutable) events, shared, not copies.
  ReadStatus ReadAfter(uint64_t after, size_t max_events,
                       std::vector<ResidencyEventPtr>* out) const;

  // Waits until an event with seq > after exists, the log closes, or the
  // timeout passes. Returns true when there is something to read.
  bool WaitAfter(uint64_t after, std::chrono::milliseconds timeout) const;

  uint64_t LastSeq() const;
  // Sequence number of the oldest event still kept (LastSeq() + 1 when empty).
  uint64_t FirstSeq() const;
  // Random per log, i.e. per master process: tells a consumer resuming with a
  // sequence number whether it is still talking to the same log.
  uint64_t Epoch() const { return epoch_; }
  size_t Capacity() const { return capacity_; }

  // Wakes every waiter and makes WaitAfter return false from now on.
  void Close();
  bool Closed() const;

 private:
  const size_t capacity_;
  const uint64_t epoch_;
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  std::deque<ResidencyEventPtr> events_;
  uint64_t last_seq_ = 0;
  mutable size_t waiters_ = 0;  // WaitAfter callers: wake only when someone waits
  bool closed_ = false;
};

// Helpers for logging
inline const char* ResidencyEventKindName(ResidencyEvent::Kind kind) {
  switch (kind) {
    case ResidencyEvent::Kind::PUT:
      return "PUT";
    case ResidencyEvent::Kind::EVICT:
      return "EVICT";
    case ResidencyEvent::Kind::NODE_UP:
      return "NODE_UP";
    case ResidencyEvent::Kind::NODE_DOWN:
      return "NODE_DOWN";
    case ResidencyEvent::Kind::SNAPSHOT_END:
      return "SNAPSHOT_END";
    default:
      return "UNKNOWN";
  }
}

inline const char* ResidencyEventReasonName(ResidencyEvent::Reason reason) {
  switch (reason) {
    case ResidencyEvent::Reason::HEARTBEAT:
      return "HEARTBEAT";
    case ResidencyEvent::Reason::FULL_SYNC:
      return "FULL_SYNC";
    case ResidencyEvent::Reason::NODE_UNREGISTERED:
      return "NODE_UNREGISTERED";
    case ResidencyEvent::Reason::NODE_EXPIRED:
      return "NODE_EXPIRED";
    case ResidencyEvent::Reason::SNAPSHOT:
      return "SNAPSHOT";
    case ResidencyEvent::Reason::REGISTERED:
      return "REGISTERED";
    default:
      return "UNKNOWN";
  }
}

}  // namespace mori::umbp
