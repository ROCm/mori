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
#include "umbp/distributed/master/residency_events.h"

#include <algorithm>
#include <random>
#include <utility>

namespace mori::umbp {

namespace {

uint64_t RandomEpoch() {
  std::random_device rd;
  uint64_t v = 0;
  while (v == 0) v = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  return v;
}

}  // namespace

ResidencyEventLog::ResidencyEventLog(size_t capacity)
    : capacity_(std::max<size_t>(1, capacity)), epoch_(RandomEpoch()) {}

void ResidencyEventLog::Append(ResidencyEvent event) {
  std::vector<ResidencyEvent> one;
  one.push_back(std::move(event));
  AppendBatch(&one);
}

void ResidencyEventLog::AppendBatch(std::vector<ResidencyEvent>* events) {
  if (events->empty()) return;
  // Allocated before the lock; numbered under it, then shared as const.
  std::vector<std::shared_ptr<ResidencyEvent>> fresh;
  fresh.reserve(events->size());
  for (auto& ev : *events) fresh.push_back(std::make_shared<ResidencyEvent>(std::move(ev)));
  events->clear();
  std::vector<ResidencyEventPtr> dropped;
  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& ev : fresh) {
      ev->seq = ++last_seq_;
      if (events_.size() == capacity_) {
        // Freed below, after the lock is released (unless a reader still
        // holds it).
        dropped.push_back(std::move(events_.front()));
        events_.pop_front();
      }
      events_.push_back(std::move(ev));
    }
    wake = waiters_ > 0;
  }
  if (wake) cv_.notify_all();
}

ResidencyEventLog::ReadStatus ResidencyEventLog::ReadAfter(
    uint64_t after, size_t max_events, std::vector<ResidencyEventPtr>* out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (after > last_seq_) return ReadStatus::AHEAD;
  const uint64_t first = last_seq_ + 1 - events_.size();
  if (after + 1 < first) return ReadStatus::TRUNCATED;
  for (size_t i = static_cast<size_t>(after + 1 - first); i < events_.size() && max_events > 0;
       ++i, --max_events) {
    out->push_back(events_[i]);
  }
  return ReadStatus::OK;
}

bool ResidencyEventLog::WaitAfter(uint64_t after, std::chrono::milliseconds timeout) const {
  std::unique_lock<std::mutex> lock(mutex_);
  ++waiters_;
  cv_.wait_for(lock, timeout, [&] { return closed_ || last_seq_ > after; });
  --waiters_;
  return !closed_ && last_seq_ > after;
}

uint64_t ResidencyEventLog::LastSeq() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return last_seq_;
}

uint64_t ResidencyEventLog::FirstSeq() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return last_seq_ + 1 - events_.size();
}

void ResidencyEventLog::Close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
  }
  cv_.notify_all();
}

bool ResidencyEventLog::Closed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_;
}

}  // namespace mori::umbp
