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
// SPDX-License-Identifier: MIT
// RC6-B rolling QD64, generalized from immutable reads to versioned KV pages.
#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace mori::prefetch {
constexpr int kLanes = 8;
constexpr int kDepth = 64;
constexpr int kRefill = 16;
constexpr int kBytes = 4096;

struct Request {
  int index;  // position in the GPU plan, independent of CQE order
  int block;  // absolute 4 KiB offset within the private file
};

// Ring scratch belongs to the lane, never to a graph buffer. On uncertain
// completion the entire pool is poisoned. No slot goes back to circulation.
template <class Ring>
bool rolling(Ring& ring, const std::vector<Request>& work, char* data, bool write) {
  std::array<int, kDepth> free, owner;
  owner.fill(-1);
  for (int i = 0; i < kDepth; ++i) free[i] = kDepth - 1 - i;
  int available = kDepth, next = 0;
  const int count = static_cast<int>(work.size());
  bool ok = true;
  while (available != kDepth || (ok && next < count)) {
    if (ok && available >= kRefill && next < count) {
      const int batch = std::min(available, count - next);
      for (int i = 0; i < batch; ++i) {
        const auto& req = work[next++];
        const int slot = free[--available];
        owner[slot] = req.index;
        if (write) std::memcpy(ring.buffer(slot), data + int64_t(req.index) * kBytes, kBytes);
        if (!ring.prepare(slot, int64_t(req.block) * kBytes, write)) return false;
      }
      if (!ring.submit(batch)) return false;
    }
    uint64_t slot;
    int bytes;
    if (!ring.complete(slot, bytes) || slot >= kDepth || owner[slot] < 0) return false;
    if (bytes != kBytes) {
      ok = false;  // drain already submitted operations, do not refill
    } else if (!write) {
      std::memcpy(data + int64_t(owner[slot]) * kBytes, ring.buffer(slot), kBytes);
    }
    owner[slot] = -1;
    free[available++] = int(slot);
  }
  return ok;
}

template <class Ring>
class Lane {
  std::mutex lock;
  std::condition_variable cv;
  bool busy = false, stop = false, result = false, writing = false;
  char* data = nullptr;
  std::thread worker;

 public:
  Ring ring;
  std::vector<Request> jobs;

  void start() {
    worker = std::thread([this] {
      std::unique_lock<std::mutex> guard(lock);
      for (;;) {
        cv.wait(guard, [&] { return busy || stop; });
        if (stop) return;
        guard.unlock();
        const bool ok = rolling(ring, jobs, data, writing);
        guard.lock();
        result = ok;
        busy = false;
        cv.notify_one();
      }
    });
  }

  void post(char* buffer, bool write) {
    std::lock_guard<std::mutex> guard(lock);
    data = buffer;
    writing = write;
    busy = true;
    cv.notify_one();
  }

  bool join() {
    std::unique_lock<std::mutex> guard(lock);
    cv.wait(guard, [&] { return !busy; });
    return result;
  }

  ~Lane() {
    if (!worker.joinable()) return;
    {
      std::lock_guard<std::mutex> guard(lock);
      stop = true;
      cv.notify_one();
    }
    worker.join();
  }
};

// One host dispatcher owns the plan. Lane zero runs inline; the other
// seven rings are serviced by persistent peers. No host thread waits on HIP.
template <class Ring>
class Pool {
  bool failed = false;
  int span = 0, layers = 0, capacity = 0;

  bool transfer(int base, const int* ids, int count, char* data, bool write) {
    for (auto& lane : lanes) lane.jobs.clear();
    for (int i = 0; i < count; ++i) {
      int block = base + ids[i];
      int lane = placement.empty() ? i % kLanes : placement[block];
      lanes[lane].jobs.push_back({i, block});
    }
    for (int i = 1; i < kLanes; ++i)
      if (!lanes[i].jobs.empty()) lanes[i].post(data, write);
    bool ok = rolling(lanes[0].ring, lanes[0].jobs, data, write);
    for (int i = 1; i < kLanes; ++i)
      if (!lanes[i].jobs.empty()) ok &= lanes[i].join();
    return ok;
  }

 public:
  std::vector<uint8_t> placement;
  std::array<Lane<Ring>, kLanes> lanes;

  bool init(int fd, int blocks, int rows, int limit) {
    if (blocks <= 0 || rows <= 0 || int64_t(blocks) * rows >= INT32_MAX || limit < 1 ||
        limit >= (1 << 27))
      return false;
    if (!placement.empty() && (placement.size() != size_t(blocks) * rows ||
                               *std::max_element(placement.begin(), placement.end()) >= kLanes))
      return false;
    span = blocks;
    layers = rows;
    capacity = limit;
    for (auto& lane : lanes) {
      if (!lane.ring.open(fd)) return false;
      lane.jobs.reserve(limit);
    }
    for (int i = 1; i < kLanes; ++i) lanes[i].start();
    return true;
  }

  bool run(int row, int nr, int nw, const int* r, const int* w, char* data) {
    if (failed) return false;
    failed = true;
    if (row < 0 || row >= layers || nr < 0 || nr > capacity || nw < 0 || nw > capacity ||
        nw % 4 != 0)
      return false;
    for (int i = 0; i < nr; ++i)
      if (r[i] < 0 || r[i] >= span) return false;
    for (int i = 0; i < nw; ++i)
      if (w[i] < 0 || w[i] >= span) return false;
    // The write staging can become read staging only after ALL write CQEs.
    if (!transfer(row * span, w, nw, data, true) || !transfer(row * span, r, nr, data, false))
      return false;
    failed = false;
    return true;
  }
};
}  // namespace mori::prefetch
