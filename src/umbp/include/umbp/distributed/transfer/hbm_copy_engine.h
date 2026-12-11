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
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "umbp/common/host_registration.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

class MediumBackend;
struct ResolvedEntry;

// The one-endpoint-is-GPU implementation of TransferEngine.
//
// WHY THIS EXISTS.  Before this engine, a local pair with a GPU endpoint was
// servable by NO engine in tree, so an HBM backend's local Put/Get could not
// complete at all:
//
//   LocalCopyEngine::CanHandle  requires BOTH endpoints loc == CPU — a GPU
//                               endpoint is local but not memcpy-able, and the
//                               header says so ("falls to an engine that can
//                               reach it").  This is that engine.
//   MoriIoEngine::CanHandle     requires EXACTLY ONE remote endpoint
//                               (`src_remote == dst_remote` -> false), so a
//                               both-local pair is refused however it is typed.
//
// The REMOTE side of HBM already worked before this engine and still does not
// route here: a peer's HBM is reached through mori-io, whose MemoryDesc carries
// loc=GPU on the wire already (design doc §2, "this is why the remote path
// already works against an HBM peer unmodified, and why the local fast path
// does not").  This engine closes exactly the local half of that sentence.
//
// SELECTION IS DISJOINT, not preference-ordered.  The three engines partition
// the (src, dst) space with no overlap, so CompositeTransferEngine's
// first-match order is documentation here rather than a tie-break:
//
//   both local, both CPU        -> LocalCopyEngine
//   both local, either GPU      -> HbmCopyEngine      (this)
//   exactly one remote          -> MoriIoEngine
//
// That covers H2D (a caller's host Put src into an HBM slot), D2H (an HBM slot
// out to a caller's host Get dst), and D2D (HBM-to-HBM on one node, e.g. a
// mirror between two GPUs).
//
// NOTE ON `host_ptr`.  TransferRef::host_ptr is documented as the "process-local
// view", not "host memory": for an hipMalloc'd buffer the DEVICE pointer is that
// view, since it is what hipMemcpy accepts and what is valid in this process.
// So HbmBackend registers its buffers with host_ptr = device pointer and
// loc = GPU, and HasHostPtr() reads as "addressable here" for both media.  No
// new TransferRef field or `kind` tag was needed — which is the reverse of the
// SSD/FileRef case the base header reserves.
class HbmCopyEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "HbmCopyEngine"; }

  // Nothing to pin.  A device pointer is already a usable endpoint for
  // hipMemcpy, exactly as a host pointer is for memcpy — the registration that
  // DOES cost something (an RDMA MR) is MoriIoEngine's, and the composite fans
  // registration out to it in the same call.
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}

  // Declare a host region as kernel-addressable, enabling the gather fast path
  // for plans whose host side lies inside it.  A copy between two buffers on
  // the same GPU needs no such declaration and takes the fast path as it is.
  //
  // A gather kernel cannot dereference plain mmap memory — it faults the GPU —
  // so the region must be hipHostRegister'd first, which is what
  // HostTierRegistration does (asynchronously for large pools).  Registration
  // is best-effort and this is purely an optimisation hint: until it completes,
  // and forever if it fails, Submit simply takes the hipMemcpy path it took
  // before.
  //
  // PoolClient calls this once per buffer each medium publishes, after Init.
  // It belongs on the engine rather than at the call sites because the engine
  // is the only layer that sees the segment shape a copy actually decomposes
  // into, which is what decides whether a kernel beats the copy engine.
  void AddHostGatherRegion(void* base, size_t bytes);
  // Releases the region added at `base`; the caller has drained every copy
  // that could still name it.
  void RemoveHostGatherRegion(const void* base);
  // The registered piece holding `ptr` as `device_id` sees it, or false when
  // no registered region covers it or that device cannot address the one that
  // does. What a transport needs to treat the piece as an endpoint.
  bool HostRegionDevicePiece(const void* ptr, int device_id, HostDevicePiece* out) const;
  // The same against `budget` instead of the process's limit on registered
  // host memory (UMBP_DRAM_HOST_REGISTER_MAX_MB); for tests.
  void AddHostGatherRegion(void* base, size_t bytes, HostRegistrationBudget* budget);
  void ClearHostGatherRegions();

  // nullopt: no copy; false: failed; true: candidates contains the copied objects.
  // copy_seconds optionally accumulates stream acquisition, metadata upload, kernel launch, and
  // synchronization time.
  std::optional<bool> CopyPagedRanges(const MediumBackend& backend, std::vector<size_t>& candidates,
                                      const std::vector<ResolvedEntry>& resolved,
                                      const std::vector<std::vector<void*>>& dsts,
                                      const std::vector<std::vector<size_t>>& sizes,
                                      const std::vector<std::vector<size_t>>& offsets, int device,
                                      double* copy_seconds = nullptr);

  // Both endpoints addressable in this process, at least one of them GPU.
  //
  // With YieldRegisteredHostGpuPairs(true, min_bytes), an item of at least
  // `min_bytes` between a host and a GPU buffer that are BOTH registered with
  // mori-io is declined by CanHandleSized, so the composite hands it to the
  // engine behind this one: MoriIoEngine with local loopback, which moves it
  // through the NIC instead of the copy engine or a gather kernel.  Smaller
  // items, a pair with either side unregistered, and GPU <-> GPU stay here.
  // CanHandle itself keeps answering true: this engine CAN carry the pair.
  // Set once, at composition, only when that engine can really take the pair.
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;
  bool CanHandleSized(const TransferRef& src, const TransferRef& dst,
                      uint64_t item_bytes) const override;
  // `min_item_bytes` has no default on purpose: 0 yields every item, which is
  // the most aggressive setting, not a safe one.  Pass the SAME floor the
  // engine behind this one was given (MoriIoEngine::LocalLoopbackMinBytes), so
  // that every item one engine declines the other takes.
  void YieldRegisteredHostGpuPairs(bool yield, uint64_t min_item_bytes) {
    yield_registered_host_gpu_pairs_ = yield;
    yield_min_item_bytes_ = min_item_bytes;
  }

  // One plan per buffer pair, contiguous segments merged (each hipMemcpy has a
  // launch cost); a segment never crosses a host registration piece.
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;

  // Performs the copies inline; the returned handle is already settled.
  //
  // Synchronous hipMemcpy, deliberately, matching LocalCopyEngine's contract
  // that a local transfer costs no round trip.  An async/stream variant would
  // overlap the segments within one plan, but the parallelism that actually
  // matters here is ACROSS keys and already exists above this engine, in
  // PoolClient's UMBP_DRAM_{READ,WRITE}_THREADS executors.  A shared stream
  // would also need its own synchronization, since Submit is called from those
  // worker threads concurrently — cost with no matching win at KV-block sizes,
  // where a multi-MiB copy dwarfs the per-call launch overhead.
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;

  // Gather streams created since process start, across all engines.  They are
  // pooled per device and outlive the thread that first used them, so this
  // tracks the peak number of gathers in flight at once, not the number of
  // threads that have called Submit.  Lets a test assert the reuse.
  static uint64_t GatherStreamsCreated();

  // Creates `gather_streams_per_device` gather streams on every GPU, runs an
  // empty gather on each and a hipMemcpy each way on the null stream, so that
  // the hardware queues (compute, and SDMA for each copy engine those copies
  // are given), descriptor staging and kernel code object that copies would
  // otherwise create on first use already exist.  It also caps each device at
  // that many gather streams, so that later gathers wait for one rather than
  // create more.  Call it before serving.  Creating a hardware queue migrates
  // its context-save area into VRAM, and with the GPU nearly full, as it is
  // next to an inference server, that has been seen to stall the whole process
  // for 30-46 s at a time (amdgpu 6.16); so has loading the kernel's code
  // object on its first launch.
  static void Prewarm(size_t gather_streams_per_device);

 private:
  // Why a plan did not take the gather kernel.  The hot path never computes
  // this: it is filled in only when debug mode is on (UMBP_HBM_COPY_DEBUG), so
  // that the log can say which path carried a batch AND why the other one
  // declined — the two questions are always asked together when a bandwidth
  // number looks wrong.
  enum class GatherSkip : uint8_t {
    kTaken = 0,
    kUnrecorded,                  // debug mode off, or a plan the pass never classified
    kDisabled,                    // UMBP_DRAM_GATHER_KERNEL=0, or latched off by a failure
    kHostToHost,                  // no GPU endpoint; never reaches this engine
    kAcrossDevices,               // D2D between two GPUs without peer access, or an
                                  // endpoint without a device
    kEndpointsOverlap,            // D2D whose source and destination buffers overlap
    kNoDevice,                    // neither endpoint named a device
    kHostNotGatherable,           // host side outside every HostTierRegistration, or
                                  // registered but unreachable from this device
    kNoFragments,                 // plan contributed no segments
    kTooFewFragments,             // < 2 in the bucket; one segment is hipMemcpy's best case
    kFragmentAtOrAboveThreshold,  // mean segment >= kGatherFragmentThreshold
    kSetDeviceFailed,
    kNoStream,
    kLaunchFailed,
    kSyncFailed,
  };
  static const char* GatherSkipName(GatherSkip reason);

  // Run the gather kernel over the batch's eligible segments, bucketed by
  // device.  Returns a per-plan flag: 1 means fully copied by the kernel, 0
  // means "not taken" and never "failed" — Submit then runs its hipMemcpy loop
  // for it, which reaches the same result whether or not fragments landed.
  // May leave the current HIP device changed.
  //
  // `skip_reasons`, when non-null, is resized to plans.size() and filled with
  // the per-plan verdict.  Submit passes it only in debug mode.
  std::vector<char> GatherEligiblePlans(const std::vector<TransferPlan>& plans,
                                        std::vector<GatherSkip>* skip_reasons);

  // The address `device_id` must use to reach `ptr`, or null when no registered
  // region covers it or that device cannot gather from the one that does.
  // Kernels take this, never the host pointer -- see HostTierRegistration.
  void* HostRegionDeviceAddress(const void* ptr, size_t size, int device_id) const;

  bool yield_registered_host_gpu_pairs_ = false;  // set once, at composition
  uint64_t yield_min_item_bytes_ = 0;
  mutable std::mutex host_regions_mutex_;
  std::vector<std::unique_ptr<HostTierRegistration>> host_regions_;
};

}  // namespace mori::umbp
