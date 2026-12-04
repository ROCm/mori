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
constexpr uint32_t kMaxKeys = 4096;
constexpr uint32_t kMaxBytes = 128 * 1024;
constexpr uint32_t kMaxLeaseMs = 3600000;
constexpr uint32_t kMaxBranches = 1024;
constexpr auto kAdmissionWindow = std::chrono::minutes(1);
constexpr auto kReplayWindow = std::chrono::minutes(1);
constexpr size_t kMaxIdentityBytes = 256;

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
  return {1, epoch_, kMaxKeys, kMaxBytes, kMaxLeaseMs, kMaxBranches};
}

ContextResult ContextRegistry::Replace(const ContextRevision& id,
                                       const std::vector<std::string>& keys, uint32_t lease_ms) {
  if (!lease_ms) return ContextResult::kInvalid;
  if (lease_ms > kMaxLeaseMs || keys.size() > kMaxKeys) return ContextResult::kLimit;
  size_t bytes = 0;
  for (const auto& key : keys) {
    if (key.empty()) return ContextResult::kInvalid;
    if (key.size() > kMaxBytes - bytes) return ContextResult::kLimit;
    bytes += key.size();
  }
  auto sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  return Apply(id, std::move(sorted), lease_ms);
}

ContextResult ContextRegistry::End(const ContextRevision& id) { return Apply(id, {}, 0); }

ContextResult ContextRegistry::Apply(const ContextRevision& id, std::vector<std::string> keys,
                                     uint32_t lease_ms) {
  if (id.owner_epoch.size() != 32 || !id.revision || id.adapter_epoch.empty() ||
      id.branch.empty() || id.branch.size() > kMaxIdentityBytes ||
      id.adapter_epoch.size() > kMaxIdentityBytes)
    return ContextResult::kInvalid;
  std::lock_guard lock(mutex_);
  const auto now = now_();
  RotateIfNeeded(now);
  Identity identity{id.owner_epoch, id.adapter_epoch, id.branch};
  auto it = snapshots_.find(identity);
  if (it != snapshots_.end()) {
    const auto& old = it->second;
    if (id.revision < old.revision) return ContextResult::kStaleRevision;
    if (id.revision == old.revision)
      return old.lease_ms == lease_ms && old.keys == keys ? ContextResult::kDuplicate
                                                          : ContextResult::kConflict;
    if (!old.lease_ms) return ContextResult::kEnded;
    if (id.owner_epoch != epoch_ && now >= old.deadline + kReplayWindow)
      return ContextResult::kStaleEpoch;
  } else {
    if (id.owner_epoch != epoch_) return ContextResult::kStaleEpoch;
    if (snapshots_.size() == kMaxBranches) {
      for (auto entry = snapshots_.begin(); entry != snapshots_.end();) {
        if (std::get<0>(entry->first) != epoch_ && now >= entry->second.deadline + kReplayWindow)
          entry = snapshots_.erase(entry);
        else
          ++entry;
      }
      if (snapshots_.size() == kMaxBranches) return ContextResult::kLimit;
    }
  }
  snapshots_.insert_or_assign(
      std::move(identity),
      Snapshot{id.revision, std::move(keys), lease_ms, now + std::chrono::milliseconds(lease_ms)});
  return ContextResult::kApplied;
}

std::unordered_set<std::string> ContextRegistry::ReferencedKeys() {
  std::lock_guard lock(mutex_);
  const auto now = now_();
  std::unordered_set<std::string> keys;
  for (const auto& [id, branch] : snapshots_) {
    if (now < branch.deadline) keys.insert(branch.keys.begin(), branch.keys.end());
  }
  return keys;
}

void ContextRegistry::Reset() {
  std::lock_guard lock(mutex_);
  snapshots_.clear();
  epoch_.clear();
}

}  // namespace mori::umbp
