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
#include <memory>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// Non-temporal AVX2 block copy where it pays, plain memcpy otherwise.
// UMBP_DRAM_NT_COPY=0 disables non-temporal copies.
void HostCopyBlock(void* dst, const void* src, size_t size);

// Shared by real and simulated copies; respects the existing environment knobs.
int LocalCopyThreadLimit(const char* env_name);
int LocalCopyThreads(size_t total_bytes, size_t copy_count);

// Declare that copies issued on THIS thread are not on anyone's critical path,
// so LocalCopyEngine::Submit should run them on the calling thread instead of
// fanning them out.
//
// Background fan-out competes with foreground restores for helper threads.
// Thread-local and sticky, so a worker sets it once at start-up rather than
// around each call.
void MarkThreadBackgroundCopies();

// CPU-to-CPU transfers complete synchronously and may use helper threads for large batches.
class LocalCopyEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "LocalCopyEngine"; }

  // Nothing to pin: a process-local pointer is already a usable endpoint.
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}

  // Both endpoints must be host-addressable in this process.  Note this is
  // deliberately narrower than "both are local": a GPU endpoint is local but
  // not memcpy-able, and falls to an engine that can reach it.
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;

  // Group by (src base, dst base) and coalesce exactly-contiguous segments, so
  // a multi-page key whose pages happen to be adjacent collapses into one
  // memcpy instead of one per page.
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;

  // Performs the copies inline; the returned handle is already settled.
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;
};

}  // namespace mori::umbp
