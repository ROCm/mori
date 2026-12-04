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
constexpr auto kAdmissionWindow = std::chrono::minutes(1);
constexpr auto kReplayWindow = std::chrono::minutes(1);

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

ContextRegistry::ContextRegistry(std::function<Clock::time_point()> now) : now_(std::move(now)) {}

void ContextRegistry::RotateIfNeeded(Clock::time_point now) {
  if (epoch_.empty() || now >= rotate_at_) {
    epoch_ = NewEpoch();
    rotate_at_ = now + kAdmissionWindow;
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
    if (id.revision < old.revision) return ContextResult::kStaleRevision;
    if (id.revision == old.revision) {
      const bool same = old.lease_ms == lease_ms &&
                        std::equal(keys.begin(), keys.end(), old.keys.begin(), old.keys.end(),
                                   [](const auto& key, auto ref) { return key == ref->first; });
      return same ? ContextResult::kDuplicate : ContextResult::kConflict;
    }
    if (!old.lease_ms) return ContextResult::kEnded;
    if (id.owner_epoch != epoch_ && now >= old.deadline + kReplayWindow)
      return ContextResult::kStaleEpoch;
  } else {
    if (id.owner_epoch != epoch_) return ContextResult::kStaleEpoch;
    if (snapshots_.size() == kMaxBranches) {
      for (auto entry = snapshots_.begin(); entry != snapshots_.end();) {
        if (std::get<0>(entry->first) != epoch_ && now >= entry->second.deadline + kReplayWindow) {
          RemoveReferences(entry->second);
          entry = snapshots_.erase(entry);
        } else {
          ++entry;
        }
      }
      if (snapshots_.size() == kMaxBranches) return ContextResult::kLimit;
    }
  }
  const auto deadline = now + std::chrono::milliseconds(lease_ms);
  Snapshot next{id.revision, {}, lease_ms, deadline};
  next.keys.reserve(keys.size());
  try {
    for (auto& key : keys) next.keys.push_back(deadlines_.emplace(std::move(key), deadline));
    if (it == snapshots_.end()) {
      snapshots_.emplace(std::move(identity), std::move(next));
    } else {
      RemoveReferences(it->second);
      it->second = std::move(next);
    }
  } catch (...) {
    RemoveReferences(next);
    throw;
  }
  return ContextResult::kApplied;
}

void ContextRegistry::RemoveReferences(const Snapshot& snapshot) {
  for (auto ref : snapshot.keys) deadlines_.erase(ref);
}

bool ContextRegistry::IsReferenced(const std::string& key) {
  std::lock_guard lock(mutex_);
  const auto [first, last] = deadlines_.equal_range(key);
  const auto now = now_();
  return std::any_of(first, last, [&](const auto& ref) { return now < ref.second; });
}

void ContextRegistry::Reset() {
  std::lock_guard lock(mutex_);
  snapshots_.clear();
  deadlines_.clear();
  epoch_.clear();
}

}  // namespace mori::umbp
