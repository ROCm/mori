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

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/io/engine.hpp"
#include "umbp/common/config.h"
#include "umbp/common/host_registration.h"
#include "umbp/distributed/transfer/transfer_engine.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

// Shared with the simulator so registration, coalescing and bounce geometry agree.
// `local_loopback` admits a host <-> GPU pair that is BOTH local (see
// MoriIoEngine::SetLocalLoopback); the simulator never sets it.
std::unique_ptr<TransferPlanBuilder> MakeRdmaPlanBuilder(const std::string& local_key,
                                                         uint64_t bounce_size,
                                                         const TransferRef& bounce_ref,
                                                         bool local_loopback = false);

// One registered piece of host memory as a fabric endpoint: `ref` names the
// address a local GPU sees the piece at, registered with mori-io as GPU
// memory. It is a local kernel operand and is never exported.
struct HostFabricView {
  uintptr_t host_base = 0;
  size_t bytes = 0;
  TransferRef ref;
};

// How a planner turns a local host endpoint into a fabric one.
struct HostFabricViews {
  // The view holding `address`, or null when no GPU can address it.
  std::function<std::shared_ptr<const HostFabricView>(uintptr_t address)> find;
  // The same, through the local GPU chosen for the other end's device ordinal
  // (-1: unknown). Unset: `find` answers for every peer device.
  std::function<std::shared_ptr<const HostFabricView>(uintptr_t address, int peer_device)> find_for;
  // With no other transport, a host endpoint the fabric cannot carry is rejected.
  bool required = false;
};

// Whether the UALink fabric carries a copy between local GPU-addressable
// memory and `remote`: the remote side is exportable HBM in the same vPOD.
// The same test FabricBackend::CanHandle applies, from the descriptors alone.
bool FabricReaches(const mori::io::MemoryDesc& local, const mori::io::MemoryDesc& remote);

// The planner MoriIoEngine uses, exposed so it can be driven without hardware.
// `local_key` and `bounce_ref` are borrowed for the builder's lifetime.
std::unique_ptr<TransferPlanBuilder> MakeFabricPlanBuilder(const std::string& local_key,
                                                           uint64_t bounce_size,
                                                           const TransferRef& bounce_ref,
                                                           bool fabric_strict,
                                                           const HostFabricViews* host_views);

// The mori-io (RDMA and UALink fabric) implementation of TransferEngine, and
// the only place in UMBP that names mori::io::IOEngine.
//
// Everything moved here from PoolClient in Phase 6 is something that had to
// know about the wire:
//   * the IOEngine itself, its RDMA backend config, and engine-desc packing
//   * remote engine registration and the peer buffer-descriptor cache — a
//     peer's MemoryDesc is a transfer-layer fact, not a routing fact
//   * GroupTransfersByPair, now Plan(): collapsing a scatter into one transfer
//     per (srcMR, dstMR) is an RDMA optimization, which is why Plan is virtual
//   * the bounce buffer, because the transfer layer is the ONLY layer with a
//     completion signal.  A staging pool inside a storage backend has to guess
//     with a TTL, which is the deleted PrepareSsdRead lease under another name.
//
// Threading: RegisterMemory/Deregister, the remote caches and the bounce pool
// each take their own lock; Plan() is pure and takes none.
class MoriIoEngine final : public TransferEngine, public PeerDirectory {
 public:
  // `bounce_bytes` sizes the single staging region used when a caller's buffer
  // is not registered.  Zero disables staging: an unregistered endpoint is then
  // rejected by Plan rather than bounced.
  MoriIoEngine(std::string engine_key, mori::io::IOEngineConfig io_config, uint64_t bounce_bytes,
               UMBPIoEngineConfig transport = {});
  ~MoriIoEngine() override;

  // Opt in to NIC-loopback copies between this node's own host memory and its
  // own GPU memory (a registered host buffer <-> a registered GPU buffer).  The
  // NIC reads or writes both sides, so the copy costs no GPU compute units.
  //
  // Must be called BEFORE Init(): Init registers this engine as its own remote,
  // which is how mori-io addresses memory it registered itself.  Default off.
  //
  // `min_item_bytes`: only items at least this large are taken (CanHandleSized);
  // smaller ones are left to the copy engine, which beats the NIC on small
  // fragments.  0 takes every item, so there is no default: the caller states
  // the floor.  The floor is a ROUTING rule, applied by whoever picks the
  // engine (CompositeTransferEngine); Plan() itself carries a loopback item of
  // any size, so an engine driven directly is not bound by it.
  //
  // The GPU side is always the initiator: a host -> GPU pair is a pull
  // (BatchRead into the GPU), a GPU -> host pair is a push (BatchWrite out of
  // it).  mori-io merges work requests whose REMOTE offsets are adjacent into
  // one multi-SGE request, and a KV page is contiguous in host memory but
  // scattered across the per-layer GPU tensors, so the host must be the remote.
  void SetLocalLoopback(bool enabled, uint64_t min_item_bytes) {
    local_loopback_ = enabled;
    local_loopback_min_bytes_ = min_item_bytes;
  }
  bool LocalLoopback() const { return local_loopback_; }
  uint64_t LocalLoopbackMinBytes() const { return local_loopback_min_bytes_; }

  // Create the IOEngine + RDMA backend and register the bounce buffer.
  // Returns false if the engine could not be created; the object is then
  // inert (Active() == false) rather than unusable — a node with no RDMA still
  // registers memory (host_ptr only) and serves purely local transfers through
  // a different engine.
  bool Init();
  void Shutdown();

  bool Active() const { return io_engine_ != nullptr; }

  // ---- TransferEngine ----

  const char* Name() const override { return "MoriIoEngine"; }

  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override;
  TransferRef RegisterFabricMemory(void* base, size_t size, int device,
                                   const mori::io::MemoryDesc& exported) override;
  void Deregister(const TransferRef& ref) override;

  // True iff exactly one endpoint is a registered REMOTE memory and the other
  // is local — either registered (zero copy) or, when a bounce buffer is
  // configured, merely addressable (staged).  With SetLocalLoopback(true) it is
  // also true for a registered local host buffer paired with a registered local
  // GPU buffer.
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;
  // As CanHandle, except a local loopback pair below the minimum item size is
  // declined (see SetLocalLoopback).  A remote pair is size-independent.
  bool CanHandleSized(const TransferRef& src, const TransferRef& dst,
                      uint64_t item_bytes) const override;

  // Group by (src MR id, dst MR id), first-appearance order, coalescing
  // segments that are exactly contiguous on BOTH sides.  Items whose local side
  // is unregistered are grouped separately and assigned bounce offsets; a
  // bounce group is chunked to fit the pool, and an item larger than the whole
  // pool is rejected.
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;

  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;

  // ---- PeerDirectory ----
  //
  // mori-io's half of "learning how to reach a node": the peer's EngineDesc has
  // to be registered with the local engine and its published MemoryDescs
  // unpacked before any transfer can name them.  This state used to live in
  // PoolClient::PeerConnection, which meant the client had to understand
  // descriptors it never dereferenced.

  std::vector<uint8_t> PackedLocalEngineDesc() const override;
  bool EnsureRemoteEngine(const std::string& node_id,
                          const std::string& packed_engine_desc) override;
  bool HasRemoteEngine(const std::string& node_id) const override;
  void ForgetRemote(const std::string& node_id) override;
  void CacheRemoteBuffers(const std::string& node_id,
                          const std::vector<BufferMemoryDescBytes>& descs) override;
  bool HasRemoteBuffers(const std::string& node_id) const override;
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string& node_id,
                                                uint32_t backend_id) const override;

  // ---- Host memory as a fabric endpoint ----
  //
  // Host memory cannot go on the fabric, but a local GPU that can address it
  // (hipHostRegister) can run the fabric copy against it: one copy between
  // host memory here and exportable HBM on another tray. `lookup` reports the
  // registered piece holding an address as a device sees it; whoever owns
  // those registrations calls DropHostViews() before releasing them. Planning
  // then substitutes the view for any local host endpoint the fabric reaches.
  using HostPieceLookup = std::function<bool(const void* ptr, int device, HostDevicePiece* out)>;
  void SetHostPieceLookup(HostPieceLookup lookup);
  // Forget the views inside [base, base + bytes); everything when base is null.
  void DropHostViews(const void* base = nullptr, size_t bytes = 0);
  // Whether every byte of [ptr, ptr + bytes) lies in a registered piece the
  // host-endpoint GPU addresses, i.e. whether the fabric can carry it now.
  bool HostRangeAddressable(const void* ptr, size_t bytes) const;
  UMBPTransferMode Mode() const { return transport_.mode; }
  // Whether the fabric backend is up; false in rdma mode and after an `auto`
  // start on a machine without one.
  bool FabricEnabled() const { return fabric_enabled_; }

 private:
  class RdmaHandle;

  struct RemoteNode {
    mori::io::EngineDesc engine_desc;
    bool engine_registered = false;
    // One shelf per peer-side backend, each indexed by that backend's own
    // buffer_index.  A single flat vector here was the client half of the
    // mixed-media corruption: two backends both publish a buffer 0, and
    // whichever descriptor arrived first answered for both.
    std::array<std::vector<TransferRef>, kMaxBackendsPerPeer> buffers;
  };

  // Post `plan` and hand the statuses to `handle`.  Caller owns sequencing.
  bool PostPlans(const std::vector<TransferPlan>& plans, RdmaHandle* handle);

  // Run one bounce plan to completion: stage in (kPush), post, wait, stage out
  // (kPull), release.  Returns false and fills `failure` on any error.
  bool RunBouncePlanInline(const TransferPlan& plan, TransferFailure* failure);

  std::shared_ptr<const HostFabricView> HostViewFor(uintptr_t address, int peer_device = -1) const;

  std::string local_engine_key_;
  bool local_loopback_ = false;  // set once, before Init() and before any transfer
  uint64_t local_loopback_min_bytes_ = 0;
  mori::io::IOEngineConfig io_config_;
  std::unique_ptr<mori::io::IOEngine> io_engine_;
  UMBPIoEngineConfig transport_;
  bool fabric_enabled_ = false;
  bool rdma_enabled_ = false;

  // Host views, keyed by the host base of the registered piece. Planning is
  // still free of IO: a view is created on first use and then only read.
  int host_view_device_ = -1;
  // The GPUs that serve host endpoints; one entry (host_view_device_) unless
  // UMBP_FABRIC_HOST_DEVICES lists more.
  std::vector<int> host_view_devices_;
  HostFabricViews host_views_api_;
  mutable std::mutex host_views_mutex_;
  mutable HostPieceLookup host_piece_lookup_;
  mutable std::map<std::pair<int, uintptr_t>, std::shared_ptr<const HostFabricView>> host_views_;

  mutable std::mutex remotes_mutex_;
  std::unordered_map<std::string, RemoteNode> remotes_;

  // Bounce pool: one region, one mutex.  A plan that needs it completes inside
  // Submit (see TransferEngine::Submit), so the lock is never held across a
  // return and a submit-all loop over several peers cannot deadlock on it.
  uint64_t bounce_size_ = 0;
  std::unique_ptr<char[]> bounce_buffer_;
  TransferRef bounce_ref_;
  std::mutex bounce_mutex_;
};

}  // namespace mori::umbp
