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
#include "umbp/distributed/pool/context_registry.h"

#include <algorithm>
#include <random>
#include <utility>

namespace mori::umbp {
namespace {
constexpr uint32_t kMaxBranches = 1024;

std::string NewEpoch() {
  std::random_device random;
  std::uniform_int_distribution<unsigned> byte(0, 255);
  static constexpr char hex[] = "0123456789abcdef";
  std::string epoch;
  for (int i = 0; i < 16; ++i) {
    const auto value = byte(random);
    epoch.push_back(hex[value >> 4]);
    epoch.push_back(hex[value & 15]);
  }
  return epoch;
}
}  // namespace

ContextRegistry::ContextRegistry(std::function<Clock::time_point()> now,
                                 std::chrono::milliseconds admission_window,
                                 std::chrono::milliseconds replay_window)
    : now_(std::move(now)), admission_window_(admission_window), replay_window_(replay_window) {}

void ContextRegistry::RotateIfNeeded(Clock::time_point now) {
  if (epoch_.empty() || now >= rotate_at_) {
    epoch_ = NewEpoch();
    rotate_at_ = now + admission_window_;
  }
}

LifetimeCapabilities ContextRegistry::Capabilities() {
  std::lock_guard lock(mutex_);
  RotateIfNeeded(now_());
  return {1,
          epoch_,
          LifetimeCapabilities::kMaxKeys,
          LifetimeCapabilities::kMaxBytes,
          LifetimeCapabilities::kMaxLeaseMs,
          kMaxBranches};
}

ContextResult ContextRegistry::Replace(const ContextRevision& id,
                                       const std::vector<std::string>& keys, uint32_t lease_ms) {
  if (auto error = ValidateContextSnapshot(keys, lease_ms)) return *error;
  auto sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  return Apply(id, std::move(sorted), lease_ms);
}

ContextResult ContextRegistry::End(const ContextRevision& id) { return Apply(id, {}, 0); }

ContextResult ContextRegistry::Apply(const ContextRevision& id, std::vector<std::string> keys,
                                     uint32_t lease_ms) {
  if (!id.Valid()) return ContextResult::kInvalid;
  std::lock_guard lock(mutex_);
  const auto now = now_();
  RotateIfNeeded(now);
  Identity identity{id.owner_epoch, id.adapter_epoch, id.branch};
  auto it = snapshots_.find(identity);
  if (it != snapshots_.end()) {
    const auto& old = it->second;
    if (id.owner_epoch != epoch_ && now >= old.deadline + replay_window_)
      return ContextResult::kStaleEpoch;
    if (id.revision < old.revision) return ContextResult::kStaleRevision;
    if (id.revision == old.revision) {
      const bool same = old.lease_ms == lease_ms &&
                        std::equal(keys.begin(), keys.end(), old.keys.begin(), old.keys.end(),
                                   [](const auto& key, auto ref) { return key == ref->first; });
      return same ? ContextResult::kDuplicate : ContextResult::kConflict;
    }
    if (!old.lease_ms) return ContextResult::kEnded;
  } else {
    if (id.owner_epoch != epoch_) return ContextResult::kStaleEpoch;
    if (snapshots_.size() == kMaxBranches) {
      // One admission needs one slot. Leave other expired snapshots for later admissions.
      auto expired = std::find_if(snapshots_.begin(), snapshots_.end(), [&](const auto& entry) {
        return std::get<0>(entry.first) != epoch_ && now >= entry.second.deadline + replay_window_;
      });
      if (expired == snapshots_.end()) return ContextResult::kLimit;
      RemoveReferences(expired->second);
      snapshots_.erase(expired);
    }
  }
  Snapshot next{id.revision, {}, lease_ms, {}};
  next.keys.reserve(keys.size());
  const bool admitted = it == snapshots_.end();
  if (admitted) it = snapshots_.try_emplace(std::move(identity)).first;
  try {
    for (auto& key : keys)
      next.keys.push_back(deadlines_.emplace(std::move(key), &it->second.deadline));
  } catch (...) {
    RemoveReferences(next);
    if (admitted) snapshots_.erase(it);
    throw;
  }
  RemoveReferences(it->second);
  it->second = std::move(next);
  it->second.deadline = now_() + std::chrono::milliseconds(lease_ms);
  return ContextResult::kApplied;
}

void ContextRegistry::RemoveReferences(const Snapshot& snapshot) {
  for (auto ref : snapshot.keys) deadlines_.erase(ref);
}

bool ContextRegistry::IsReferenced(const std::string& key) {
  std::lock_guard lock(mutex_);
  const auto [first, last] = deadlines_.equal_range(key);
  const auto now = now_();
  return std::any_of(first, last, [&](const auto& ref) { return now < *ref.second; });
}

void ContextRegistry::Reset() {
  std::lock_guard lock(mutex_);
  snapshots_.clear();
  deadlines_.clear();
  epoch_.clear();
}

}  // namespace mori::umbp
