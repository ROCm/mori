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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace mori::umbp {

// The pool is selected by the client. Retain the owner epoch with the branch
// across reconnects; a new owner must not accept events for its predecessor.
struct ContextRevision {
  std::string owner_epoch;
  std::string adapter_epoch;
  std::string branch;
  uint64_t revision = 0;

  bool Valid() const {
    constexpr std::size_t max_name_bytes = 256;
    return owner_epoch.size() == 32 && revision != 0 && !branch.empty() &&
           branch.size() <= max_name_bytes && !adapter_epoch.empty() &&
           adapter_epoch.size() <= max_name_bytes;
  }
};

// Stable values from umbp_standalone.proto.
enum class ContextResult {
  kUnsupported = 0,
  kApplied = 1,
  kDuplicate = 2,
  kStaleRevision = 3,
  kConflict = 4,
  kEnded = 5,
  kInvalid = 6,
  kLimit = 7,
  kStaleEpoch = 8,
  kUnavailable = 9,
};

struct LifetimeCapabilities {
  static constexpr uint32_t kMaxKeys = 4096;
  static constexpr uint32_t kMaxBytes = 128 * 1024;
  static constexpr uint32_t kMaxLeaseMs = 3600000;

  uint32_t version = 0;  // 0: unsupported; 1: ReplaceContext and EndContext
  std::string owner_epoch;
  uint32_t max_keys = 0;
  uint32_t max_bytes = 0;
  uint32_t max_lease_ms = 0;
  uint32_t max_branches = 0;
};

// Check the v1 envelope before copying keys into a snapshot or an RPC message.
// Accept both vector<string> and protobuf's repeated bytes field.
template <typename Keys>
std::optional<ContextResult> ValidateContextSnapshot(const Keys& keys, uint32_t lease_ms) {
  if (!lease_ms) return ContextResult::kInvalid;
  if (lease_ms > LifetimeCapabilities::kMaxLeaseMs ||
      static_cast<std::size_t>(keys.size()) > LifetimeCapabilities::kMaxKeys)
    return ContextResult::kLimit;
  std::size_t bytes = 0;
  for (const auto& key : keys) {
    if (key.empty()) return ContextResult::kInvalid;
    if (key.size() > LifetimeCapabilities::kMaxBytes - bytes) return ContextResult::kLimit;
    bytes += key.size();
  }
  return std::nullopt;
}

}  // namespace mori::umbp
