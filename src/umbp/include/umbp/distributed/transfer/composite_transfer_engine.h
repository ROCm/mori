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

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// Memory registration merges handles from all engines. Each transfer item goes to one engine.
// Registration order breaks ties. If no engine accepts the item size, retry by endpoint pair
// alone.
// The composite cannot chain engines to serve an unsupported endpoint pair.
// The composite attributes bytes, plans, failures and elapsed time to each engine and direction.
class CompositeTransferEngine final : public TransferEngine {
 public:
  // Order is preference order.  Null is ignored.
  void AddEngine(std::unique_ptr<TransferEngine> engine);

  const char* Name() const override { return "CompositeTransferEngine"; }

  // Fan out: every sub-engine registers, and the per-transport handles are
  // merged.  Returns an invalid ref only when no engine claimed the memory.
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override;
  // The first successful engine owns the registration. An invalid ref means no engine registered
  // this range.
  TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) override;
  TransferRef RegisterFabricMemory(void* base, size_t size, int device,
                                   const mori::io::MemoryDesc& exported) override;
  void Deregister(const TransferRef& ref) override;

  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;

  // Routes each item to its engine's builder and tags plans with the engine.
  // Plans are grouped by engine, in first-seen order.
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;

  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;

  // Return the first matching engine or nullptr.
  TransferEngine* SelectEngine(const TransferRef& src, const TransferRef& dst) const;
  // The same for an item of `item_bytes`: first engine whose CanHandleSized
  // accepts.  This is what the planner uses per item.
  TransferEngine* SelectEngine(const TransferRef& src, const TransferRef& dst,
                               uint64_t item_bytes) const;

  // The generic per-engine series measured above, followed by whatever each
  // sub-engine publishes about its own internals (engine= already stamped on
  // both).  One source for the whole transfer layer, so PoolClient publishes it
  // with the same call it uses for a backend.
  std::vector<MetricSample> SampleMetrics() const override;

 private:
  class FanOutHandle;
  class PlanBuilder;

  // Per (engine, direction) accumulators.  Indexed by the engine's position in
  // engines_, which is fixed after composition, so the hot path is an array
  // index and never a lookup.  Relaxed atomics: read once per metrics tick,
  // never correctness state.
  struct DirectionCounters {
    std::atomic<uint64_t> plans{0};
    std::atomic<uint64_t> failed_plans{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> nanos{0};
  };
  // kPush / kPull / kLocal, indexed by TransferDirection.
  static constexpr size_t kDirectionCount = 3;
  struct EngineCounters {
    DirectionCounters by_direction[kDirectionCount];
  };

  static size_t DirectionIndex(TransferDirection dir) { return static_cast<size_t>(dir); }
  // Position of `engine` in engines_, or engines_.size() when it is not ours.
  size_t IndexOf(const TransferEngine* engine) const;
  // Charge a settled plan back to the engine that carried it.  Called from
  // FanOutHandle::Wait, which is why the counters outlive any single submit.
  void RecordSettled(size_t engine_index, TransferDirection dir, uint64_t bytes, uint64_t nanos,
                     uint64_t failed_plans);

  std::vector<std::unique_ptr<TransferEngine>> engines_;
  // One per engine, in engines_ order.  Held by unique_ptr because the atomics
  // inside are neither copyable nor movable and engines_ grows during
  // composition.
  std::vector<std::unique_ptr<EngineCounters>> counters_;
  // Items Plan() could not route to any engine.  Not charged to an engine —
  // there was none — so it rides engine="none", status="rejected".
  mutable std::atomic<uint64_t> rejected_items_{0};
};

}  // namespace mori::umbp
