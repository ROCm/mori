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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mori/io/common.hpp"
#include "umbp/distributed/metrics/component_metrics.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

// The caller's buffers may still be used by a peer, which could not be asked
// (DirectCopiesEnded). This must never become a cache miss: keep their
// registrations and ownership until the peer is drained.
class TransferCompletionUnknown : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Storage backends publish endpoints. Transfer engines select how to move data between them.

// A buffer can support both local copies and RDMA. The endpoint pair determines which handle to
// use.
// Empty handles are how an endpoint says "not reachable that way":
//   * host_ptr == nullptr  -> not addressable in this process (a peer's memory)
//   * mem.size == 0        -> not registered with mori-io (a plain user buffer,
//                             or a node with no RDMA configured)
// File endpoints need neither memory handle. PosixEngine moves data to or from host memory and
// GdsEngine reads into GPU memory.
struct TransferRef {
  enum class Kind : uint8_t { Memory, File };

  Kind kind = Kind::Memory;

  // Process-local view.  Set for anything this node allocated or a caller
  // handed us; null for a peer's memory.
  void* host_ptr = nullptr;
  uint64_t size = 0;
  mori::io::MemoryLocationType loc = mori::io::MemoryLocationType::CPU;
  int device = -1;

  // mori-io registration.  Valid iff an IOEngine registered these bytes
  // (local), or they were hydrated from a peer's published descriptor (remote).
  mori::io::MemoryDesc mem{};

  // File view (kind == File).  A byte range [file_offset, file_offset + size) of
  // an O_DIRECT file.  gds_handle is a file engine's opaque registration of the
  // fd (a hipFileHandle_t), left null until RegisterFile fills it; `size` above
  // is reused for the range length.
  int file_fd = -1;
  uint64_t file_offset = 0;
  void* gds_handle = nullptr;

  bool HasHostPtr() const { return host_ptr != nullptr && size > 0; }
  bool HasMemoryDesc() const { return mem.size > 0; }
  bool IsFile() const { return kind == Kind::File && file_fd >= 0; }
  bool Valid() const { return HasHostPtr() || HasMemoryDesc() || IsFile(); }

  // Unregistered, directly-addressable bytes: a caller's Put src / Get dst that
  // was never passed to RegisterMemory.
  static TransferRef HostBytes(void* p, uint64_t n,
                               mori::io::MemoryLocationType l = mori::io::MemoryLocationType::CPU,
                               int dev = -1) {
    TransferRef r;
    r.host_ptr = p;
    r.size = n;
    r.loc = l;
    r.device = dev;
    return r;
  }

  // A peer's memory: reachable only through mori-io.
  static TransferRef Remote(mori::io::MemoryDesc desc) {
    TransferRef r;
    r.size = desc.size;
    r.loc = desc.loc;
    r.device = desc.deviceId;
    r.mem = std::move(desc);
    return r;
  }

  // A byte range of an O_DIRECT file, addressable only by a file engine.
  // `handle` is the engine's registration of `fd`, filled in by RegisterFile.
  static TransferRef File(int fd, uint64_t offset, uint64_t n, void* handle = nullptr) {
    TransferRef r;
    r.kind = Kind::File;
    r.file_fd = fd;
    r.file_offset = offset;
    r.size = n;
    r.gds_handle = handle;
    return r;
  }
};

// Backends receive only MemoryRegistrar so they cannot submit transfers.
class MemoryRegistrar {
 public:
  virtual ~MemoryRegistrar() = default;

  MemoryRegistrar(const MemoryRegistrar&) = delete;
  MemoryRegistrar& operator=(const MemoryRegistrar&) = delete;

  // Pin [base, base+size) for transfer and return the merged handle set.  The
  // CALLER supplies the facts a descriptor cannot recover — location type,
  // device — because the caller is the allocator: allocation and
  // registration belong to the backend.
  //
  // Always returns a ref with host_ptr set; whether it also carries an
  // mori-io registration depends on what is configured.  A node with no RDMA
  // still gets a usable local-only endpoint rather than a failure.
  virtual TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                                     int device) = 0;

  // Native L1 imported arenas cannot be re-exported by HIP. Adopt the original
  // owner token while assigning an identity in this process's engine.
  virtual TransferRef RegisterFabricMemory(void*, size_t, int, const mori::io::MemoryDesc&) {
    return {};
  }

  // Return a registered file range or an invalid ref if registration is unavailable or fails.
  virtual TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) {
    (void)fd;
    (void)offset;
    (void)size;
    return TransferRef{};
  }

  // Release every registration held in `ref`.  Tolerates an invalid ref.
  virtual void Deregister(const TransferRef& ref) = 0;

 protected:
  MemoryRegistrar() = default;
};

// PoolClient uses this optional interface for transport handshakes. ForgetRemote rolls back a
// failed handshake.
class PeerDirectory {
 public:
  virtual ~PeerDirectory() = default;

  PeerDirectory(const PeerDirectory&) = delete;
  PeerDirectory& operator=(const PeerDirectory&) = delete;

  // This node's own transport identity, in the opaque form peers exchange.
  // Empty when the transport is not active.
  virtual std::vector<uint8_t> PackedLocalEngineDesc() const = 0;

  // An active MoriIoEngine accepts an empty descriptor only for a known peer.
  virtual bool EnsureRemoteEngine(const std::string& node_id, const std::string& packed) = 0;
  virtual bool HasRemoteEngine(const std::string& node_id) const = 0;

  // Drop everything known about a peer, so the next access re-handshakes.
  virtual void ForgetRemote(const std::string& node_id) = 0;

  // Learn the endpoints a peer published, by (backend_id, buffer_index).
  // Idempotent: an address already known is left alone, so a stale descriptor
  // cannot overwrite a live one.
  // Buffer indices are local to each backend and may collide across media.
  virtual void CacheRemoteBuffers(const std::string& node_id,
                                  const std::vector<BufferMemoryDescBytes>& descs) = 0;
  virtual bool HasRemoteBuffers(const std::string& node_id) const = 0;

  // Every known endpoint for ONE of a peer's backends, indexed by that
  // backend's own buffer_index.  Taken ONCE per batch so a transfer-build loop
  // never locks per page; a batch's pages may span backends, so it is taken per
  // distinct backend_id in the batch rather than once per peer.  An index that
  // was never learned comes back invalid and the caller degrades that key to a
  // miss.
  virtual std::vector<TransferRef> RemoteBufferSnapshot(const std::string& node_id,
                                                        uint32_t backend_id) const = 0;

 protected:
  PeerDirectory() = default;
};

// One contiguous copy request.  `tag` is the caller's own per-entry index; it
// survives grouping so a per-plan failure maps back to the keys that
// contributed to it.
struct TransferItem {
  TransferRef src;
  uint64_t src_offset = 0;
  TransferRef dst;
  uint64_t dst_offset = 0;
  uint64_t size = 0;
  size_t tag = 0;
};

// Which endpoint of a plan is this node's.  A plan is uniform in direction
// because it is grouped by (src endpoint, dst endpoint).
enum class TransferDirection {
  kPush,  // local -> remote  (mori-io BatchWrite)
  kPull,  // remote -> local  (mori-io BatchRead)
  kLocal  // local -> local   (no wire)
};

// Each engine groups work to suit its transport. RDMA batches endpoint pairs to reduce posts and
// completions.
struct TransferPlan {
  TransferRef src;
  TransferRef dst;
  std::vector<size_t> src_offsets;
  std::vector<size_t> dst_offsets;
  std::vector<size_t> sizes;
  // De-duplicated tags of the items that contributed segments here.
  std::vector<size_t> tags;
  TransferDirection dir = TransferDirection::kLocal;

  // Set when this plan's LOCAL endpoint is unregistered and the engine must
  // stage through its own bounce buffer.  The local-side offsets above are then
  // offsets INTO the bounce buffer, and `bounce_copies` says which user bytes
  // to stage in (kPush) or out (kPull) around the wire.  See
  // MoriIoEngine::Submit for why such a plan completes inline.
  struct BounceCopy {
    void* host = nullptr;
    uint64_t bounce_offset = 0;
    uint64_t size = 0;
  };
  bool uses_bounce = false;
  std::vector<BounceCopy> bounce_copies;

  // Set by CompositeTransferEngine so Submit can route a plan back to the
  // engine that produced it.  Null means "whoever I am submitted to".
  class TransferEngine* engine = nullptr;
};

// What Plan() could not express.  `rejected_tags` is not an error path the
// caller can ignore: those items were dropped and their keys must be failed.
struct TransferPlanSet {
  std::vector<TransferPlan> plans;
  std::vector<size_t> rejected_tags;
};

// Plans a batch one item at a time; Finish() hands the plans over once.
// Every builder keeps these rules:
//   * Add() may register and cache fabric views before any payload transfer.
//   * An empty item is dropped.
//   * An item the engine cannot carry (CanHandle() refuses the pair, or a range
//     is out of bounds) goes to rejected_tags; the caller fails its key.
//   * Every plan carrying part of an item retains its tag.
//   * Plan order is deterministic.
// Shared pieces are in plan_builder.h.
class TransferPlanBuilder {
 public:
  virtual ~TransferPlanBuilder() = default;
  virtual void Add(const TransferItem& item) = 0;
  virtual TransferPlanSet Finish() = 0;
};

// A failure identifies every key that contributed to the failed plan.
struct TransferFailure {
  std::vector<size_t> tags;
  uint32_t code = 0;
  std::string message;
  std::string endpoint;  // remote engine key, for diagnosis
  // For a reason that says nothing about the way to the remote end: a port of this side is
  // down, for example, or a NIC, here or there, does not register the memory.
  bool refused = false;
};

// Posted, not-yet-settled work.  OWNS everything Submit referenced — mori-io's
// RDMA backend keeps a raw TransferStatus* into the handle's status vector, so
// the handle must outlive the post and must never move its statuses.
//
// The destructor is a safety net, not the normal path: on an early or
// exceptional destroy it drains, so a completion callback never writes freed
// memory.  It performs no failure mapping — that is Wait's job.
class TransferHandle {
 public:
  virtual ~TransferHandle() = default;

  TransferHandle(const TransferHandle&) = delete;
  TransferHandle& operator=(const TransferHandle&) = delete;

  // Block until every posted plan settles, appending one TransferFailure per
  // plan that did not succeed.  Never breaks early — every plan is waited, so
  // no status is left live.  Idempotent: a second call appends nothing.
  virtual void Wait(std::vector<TransferFailure>* failures) = 0;

 protected:
  TransferHandle() = default;
};

class TransferEngine : public MemoryRegistrar, public MetricSource {
 public:
  virtual const char* Name() const = 0;

  // Observability, same split as MediumBackend: an engine does NOT count its
  // own plans, bytes or in-flight time — CompositeTransferEngine derives those
  // from the dispatch it already performs, so a new engine added with
  // AddEngine() is measured without a line of metrics code.  SampleMetrics()
  // (from MetricSource) is only for transport-internal state a dispatcher
  // cannot see, e.g. bounce-pool pressure.  engine= is added by the publisher.

  // Can this engine move bytes from `src` to `dst`?  Engine selection is a
  // function of the PAIR, never of either endpoint alone.
  virtual bool CanHandle(const TransferRef& src, const TransferRef& dst) const = 0;

  // CanHandle() for one item of `item_bytes`.  The composite asks this when it
  // routes an item, so an engine may carry a pair only above or below a size
  // (e.g. a NIC copy that pays off only for large fragments).  An engine that
  // declines here must still answer true to CanHandle(src, dst): the pair is
  // servable, just not at this size, and CanHandle is what a caller that does
  // not know the size asks.  Default: size does not matter.
  virtual bool CanHandleSized(const TransferRef& src, const TransferRef& dst,
                              uint64_t item_bytes) const {
    (void)item_bytes;
    return CanHandle(src, dst);
  }

  // The one planning hook; see TransferPlanBuilder.  `expected_items` is a
  // reservation hint.
  virtual std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(
      size_t expected_items = 0) const = 0;

  // Plan builds a batch without submitting payload transfers. It may populate registration caches.
  TransferPlanSet Plan(const std::vector<TransferItem>& items) const;

  // Post `plans`.  Returns a handle to wait on, or nullptr if nothing was
  // posted (in which case every tag in `plans` must be treated as failed).
  //
  // Submit does NOT block on the wire, with one documented exception: a plan
  // that needs the engine's bounce buffer completes INSIDE Submit and comes
  // back already settled.  That keeps the bounce pool's lock from ever being
  // held across a return, which is what makes a submit-all-then-wait loop over
  // several peers deadlock-free without the caller knowing staging exists.
  virtual std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) = 0;

  // Where Transfer() reports the seconds it spent in each of its three steps.
  // Planning grows with the number of items while the move grows with bytes, so
  // a caller that batches thousands of small ranges needs to tell them apart to
  // know which one it is paying for.  Null members are inert.
  struct StepTiming {
    double* plan = nullptr;
    double* submit = nullptr;
    double* wait = nullptr;
  };

  // Plan + Submit + Wait, for callers with nothing to overlap.  Returns false
  // and fills `failed_tags` if anything was rejected or failed.
  bool Transfer(const std::vector<TransferItem>& items, std::vector<size_t>* failed_tags,
                const StepTiming* timing = nullptr);

  // Submit and wait for work that has already been planned.
  bool Transfer(TransferPlanSet planned, std::vector<size_t>* failed_tags,
                const StepTiming* timing = nullptr);
};

}  // namespace mori::umbp
