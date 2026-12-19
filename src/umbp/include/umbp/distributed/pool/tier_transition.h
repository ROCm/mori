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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "umbp/distributed/peer/backend/medium_backend.h"

namespace mori::umbp {

enum class TierTransitionKind {
  kOffload,
  kPromotion,
};

struct TierTransitionResult {
  bool success = false;
  uint32_t target_backend_id = BackendRegistry::kMaxBackends;
  uint64_t bytes_moved = 0;
  uint64_t bytes_read = 0;  // copied off the source; 0 when the target already held it
  std::vector<std::pair<TierType, uint64_t>> bytes_written;  // each commit, by target medium
  uint64_t bytes_freed = 0;
  bool source_draining = false;
  // Failed in a way that can clear (no space, or a copy/commit/read-back
  // error), so a later attempt may succeed.  False for a shape failure.
  bool retryable = false;
};

// Executes one peer-local copy or move. Placement policy and scheduling remain
// in PeerPool; this class owns only the transactional byte-moving sequence.
class TierTransitionExecutor {
 public:
  TierTransitionExecutor(BackendRegistry* backends, TransferEngine* transfer_engine)
      : backends_(backends), transfer_engine_(transfer_engine) {}

  TierTransitionResult Execute(const std::string& key, uint32_t source_backend_id,
                               const std::vector<uint32_t>& target_backend_ids,
                               bool remove_source) const;

  // Asked when the target has no room for part of a batch: free about `bytes`
  // of it now.  True if anything was freed (the allocation is then retried once).
  using MakeRoomFn = std::function<bool(uint32_t target_backend_id, uint64_t bytes)>;

  // Execute for many keys from one source to one target: one allocate (with one
  // make_room retry for what found no room), one commit.  With io_depth > 0 each
  // key whose source is an O_DIRECT file is one vectored read on an io_uring,
  // io_depth in flight; the rest are one synchronous transfer per key on
  // `threads` threads.  results[i] is what Execute(keys[i], ...) would return.
  // Keys the shared path cannot take (a staged source) go through Execute.
  std::vector<TierTransitionResult> ExecuteBatch(const std::vector<std::string>& keys,
                                                 uint32_t source_backend_id,
                                                 uint32_t target_backend_id, bool remove_source,
                                                 const MakeRoomFn& make_room, int threads,
                                                 uint32_t io_depth) const;

 private:
  static bool BuildTransfers(MediumBackend* source, const ResolvedEntry& resolved,
                             MediumBackend* target, const AllocateResult& allocation,
                             std::vector<TransferItem>* items);
  bool FileReachable(MediumBackend* backend) const;
  // Reads each key in `reading` (positions in held) as one vectored read on an
  // io_uring and sets (*read_ok)[h]; returns the positions it could not queue.
  std::vector<size_t> QueuedReads(MediumBackend* source, MediumBackend* target,
                                  const std::vector<size_t>& reading,
                                  const std::vector<size_t>& held,
                                  const std::vector<ResolvedEntry>& resolved,
                                  const std::vector<AllocateResult>& allocations, uint32_t io_depth,
                                  std::vector<char>* read_ok) const;

  BackendRegistry* backends_;
  TransferEngine* transfer_engine_;
};

}  // namespace mori::umbp
