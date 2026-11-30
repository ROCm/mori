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

#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mori/io/common.hpp"
#include "umbp/distributed/metrics/component_metrics.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

// The caller's buffers may still be used by a peer. This must never become a
// cache miss: keep their registrations and ownership until the peer is drained.
class TransferCompletionUnknown : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};


// ---------------------------------------------------------------------------
//  The transfer layer (design doc §4)
//
//  There is exactly ONE byte-moving path in the system and it is here.  A
//  storage backend owns bytes and publishes endpoints for them; the transfer
//  layer decides how to move bytes between two endpoints.  Admitting a second
//  byte-moving path at the backend level is what produced the coupling this
//  refactor exists to remove.
//
//  mori-io is a MEMORY-to-memory engine (BackendType is {XGMI, RDMA, TCP,
//  FABRIC}, MemoryLocationType is {CPU, GPU}); it has no file or object
//  endpoint.  Rather than teach it one, UMBP abstracts the transfer engine on
//  its own side and makes mori-io one implementation — so mori-io's other
//  consumers see no blast radius.
// ---------------------------------------------------------------------------

// One endpoint of a transfer.
//
// NOT a std::variant, though §4 sketched one.  Registration FANS OUT: the same
// buffer is reachable as a raw process-local pointer AND as an RDMA-registered
// MR at the same time, and which one is used is a property of the (src, dst)
// PAIR, not of the buffer.  A variant would force a buffer to be one or the
// other, and would make the case this phase turns on — memcpy between two
// buffers that also happen to be RDMA-registered — inexpressible.  So a
// TransferRef carries the per-transport handles side by side and each engine
// reads the one it needs.
//
// mori::io::MemoryDesc already works this way, and says so: ipcHandle and
// fabricHandle sit next to each other "so XGMI and Fabric backends can register
// the same memory without clobbering each other's handle."
//
// Empty handles are how an endpoint says "not reachable that way":
//   * host_ptr == nullptr  -> not addressable in this process (a peer's memory)
//   * mem.size == 0        -> not registered with mori-io (a plain user buffer,
//                             or a node with no RDMA configured)
// An endpoint with neither is invalid and no engine will accept it.
//
// FILE ENDPOINT (kind == File): the "one-file change" the note below predicted.
// A `kind` tag plus a second handle set — an O_DIRECT fd, a file offset, and an
// opaque engine handle — lets a backend publish a byte range of a file that a
// file engine moves in place: GdsEngine to device memory, PosixEngine to and
// from host memory.  The memory-only engines ignore it for free: their
// CanHandle keys on HasHostPtr()/HasMemoryDesc(), both false for a file ref, so
// the existing per-pair selection already routes it to the only engine that
// claims it.  SsdBackend is the backend that needed it (design doc §4/§6).
struct TransferRef {
  enum class Kind : uint8_t { Memory, File };

  // Which handle set below is authoritative.  Memory refs (the default) carry a
  // process-local pointer and/or a mori-io descriptor; File refs carry an
  // O_DIRECT fd and offset.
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

// ---------------------------------------------------------------------------
//  MemoryRegistrar — the ONLY view a storage backend gets
//
//  Phase 5 Rule C ("no backend may call Plan/Submit/Wait") was going to be a
//  lint rule because §4 folded registration into TransferEngine, handing
//  backends an object they could transfer with.  That conflated ONE CLASS with
//  ONE INTERFACE.  Keeping one object and giving it two views turns the rule
//  into a compile error at zero runtime cost: MediumBackend::Init takes a
//  MemoryRegistrar*, which has no Submit to call.
// ---------------------------------------------------------------------------
class MemoryRegistrar {
 public:
  virtual ~MemoryRegistrar() = default;

  MemoryRegistrar(const MemoryRegistrar&) = delete;
  MemoryRegistrar& operator=(const MemoryRegistrar&) = delete;

  // Pin [base, base+size) for transfer and return the merged handle set.  The
  // CALLER supplies the facts a descriptor cannot recover — location type,
  // device — because the caller is the allocator (design doc §6, "allocation
  // and registration belong to the backend").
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

  // Register an O_DIRECT file range so a file engine can move it directly
  // between the drive and device memory, returning a File TransferRef with the
  // engine's handle filled in.  Default: no file-capable engine, so the range
  // is unservable and an invalid ref comes back.  Only GdsEngine (and the
  // composite that fans out to it) overrides this — the memory-only engines
  // never touch a file.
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

// ---------------------------------------------------------------------------
//  PeerDirectory — learning how to reach another node
//
//  Some transports cannot address a peer until they have been TOLD about it:
//  mori-io needs the peer's EngineDesc registered and the peer's published
//  MemoryDescs unpacked before a single byte can move.  That handshake is not a
//  transfer, so it does not belong on TransferEngine — but it is also not the
//  client's business HOW it happens, so it must not be reached by naming a
//  concrete engine either.
//
//  So it is its own interface, implemented by the engines that need it.
//  PoolClient obtains one at composition time and drives peer setup through it;
//  a second remote transport implements this and PoolClient does not change.
//  A memcpy engine has no peers and implements nothing.
//
//  Note "directory", not "cache": these calls are the authority on what this
//  process knows about a peer's transport identity, and ForgetRemote is how a
//  failed handshake is undone.
// ---------------------------------------------------------------------------
class PeerDirectory {
 public:
  virtual ~PeerDirectory() = default;

  PeerDirectory(const PeerDirectory&) = delete;
  PeerDirectory& operator=(const PeerDirectory&) = delete;

  // This node's own transport identity, in the opaque form peers exchange.
  // Empty when the transport is not active.
  virtual std::vector<uint8_t> PackedLocalEngineDesc() const = 0;

  // Learn a peer's transport identity from its packed descriptor.  Idempotent.
  // False only when the descriptor cannot be understood.  An empty descriptor
  // means "nothing new" and succeeds iff the peer is already known.
  virtual bool EnsureRemoteEngine(const std::string& node_id, const std::string& packed) = 0;
  virtual bool HasRemoteEngine(const std::string& node_id) const = 0;

  // Drop everything known about a peer, so the next access re-handshakes.
  virtual void ForgetRemote(const std::string& node_id) = 0;

  // Learn the endpoints a peer published, by (backend_id, buffer_index).
  // Idempotent: an address already known is left alone, so a stale descriptor
  // cannot overwrite a live one.
  //
  // The address is the PAIR.  buffer_index is backend-local — every backend on
  // a peer numbers from 0, and each publishes exactly one buffer today — so
  // caching by index alone let one medium's descriptor stand in for another's
  // and served reads out of the wrong memory.  See BufferMemoryDesc in
  // umbp.proto.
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

// ---------------------------------------------------------------------------
//  Work
// ---------------------------------------------------------------------------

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

// One grouped unit of work, produced by an engine's plan builder and consumed
// by Submit().
//
// Collapsing a scatter into one plan per endpoint pair is an RDMA optimization
// — it cuts CQE and post count — which is exactly why each engine supplies its
// own builder: a memcpy engine gains little from pair grouping and a file
// engine would rather group by file and merge adjacent offset ranges.
// Submit-all-then-wait IS universal, and lives with the caller's scheduler.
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
//   * Add() does no IO and changes no engine state.
//   * An empty item is dropped.
//   * An item the engine cannot carry (CanHandle() refuses the pair, or a range
//     is out of bounds) goes to rejected_tags; the caller fails its key.
//   * Every other item lands in one plan whose `tags` name it.
//   * Plan order is deterministic.
// Shared pieces are in plan_builder.h.
class TransferPlanBuilder {
 public:
  virtual ~TransferPlanBuilder() = default;
  virtual void Add(const TransferItem& item) = 0;
  virtual TransferPlanSet Finish() = 0;
};

// One failed plan, mapped back to the keys that rode in it.  Carries enough to
// reproduce the pre-refactor per-transfer error log.
struct TransferFailure {
  std::vector<size_t> tags;
  uint32_t code = 0;
  std::string message;
  std::string endpoint;  // remote engine key, for diagnosis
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

// ---------------------------------------------------------------------------
//  TransferEngine
// ---------------------------------------------------------------------------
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

  // CreatePlanBuilder() over `items`.  Pure, so a caller may plan on one thread
  // and submit on another.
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
