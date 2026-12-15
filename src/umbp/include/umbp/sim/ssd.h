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

#include <functional>

#include "umbp/distributed/peer/backend/ssd_backend.h"

namespace mori::umbp {
class SimTransferEngine;

// The payload side of a simulated SSD tier.  Everything else about the tier
// (segments, dead records, eviction order, staging) is the real code.
struct SimSsdPayload {
  // The device I/O of one batch: returns once its time has passed, false if
  // the I/O fails.
  using Io = std::function<bool(bool read, uint64_t bytes, size_t operations, bool staged)>;
  Io io;
  // A single-flight follower's copy out of its leader's buffer.
  PeerSsdManager::FanoutCopy copy;
};
// The engine's calibrated model: I/O takes its time on the real clock.
SimSsdPayload SimSsdPayloadOf(SimTransferEngine& engine);

std::unique_ptr<MediumBackend> MakeSimSsdBackend(SsdBackend::Config cfg, SimSsdPayload payload,
                                                 PoolRuntime runtime = {});
std::unique_ptr<MediumBackend> MakeSimSsdBackend(SsdBackend::Config cfg, SimTransferEngine& engine);
}  // namespace mori::umbp
