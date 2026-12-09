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
#include "umbp/distributed/transfer/mori_io_engine.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <msgpack.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/io/backend.hpp"
#include "mori/utils/mori_log.hpp"
#include "umbp/distributed/transfer/plan_builder.h"

namespace mori::umbp {

namespace {

// Same two endpoints?  Ids are only unique per IOEngine, so compare engine keys too.
bool SameEndpoints(const TransferPlan& plan, const TransferRef& src, const TransferRef& dst) {
  return plan.src.mem.id == src.mem.id && plan.dst.mem.id == dst.mem.id &&
         plan.src.mem.engineKey == src.mem.engineKey && plan.dst.mem.engineKey == dst.mem.engineKey;
}

}  // namespace

// ---------------------------------------------------------------------------
//  Handles
// ---------------------------------------------------------------------------

// A handle over posted-but-not-waited mori-io work.
//
// Lifetime contract, inherited verbatim from the pre-refactor
// RemoteDram{Get,Put}InFlight: the RDMA backend keeps a RAW TransferStatus*
// into `statuses`, so each PostSet is heap-owned and its status vector is built
// once at final size and never resized or moved.
class MoriIoEngine::RdmaHandle final : public TransferHandle {
 public:
  // One BatchRead or one BatchWrite.  mori-io's batch calls are direction-typed
  // (local-dest + remote-src vs local-src + remote-dest), so a plan set that
  // mixes directions posts one PostSet per direction.
  struct PostSet {
    mori::io::MemDescVec local_descs;
    mori::io::MemDescVec remote_descs;
    mori::io::BatchSizeVec local_offsets;
    mori::io::BatchSizeVec remote_offsets;
    mori::io::BatchSizeVec sizes;
    std::vector<mori::io::TransferStatus> statuses;  // built once, never resized/moved
    mori::io::TransferStatusPtrVec status_ptrs;
    mori::io::TransferUniqueIdVec ids;
    std::vector<std::vector<size_t>> tags;  // per group
    std::vector<std::string> endpoints;     // per group, remote engine key
    bool is_pull = false;
  };

  ~RdmaHandle() override {
    // Safety net: on an early/exceptional destroy (before Wait) drain so the
    // backend's completion callback never writes freed memory.  No failure
    // mapping here — that is Wait's job.
    if (drained_) return;
    for (auto& set : sets_) {
      for (auto& s : set->statuses) s.Wait();
    }
  }

  void Wait(std::vector<TransferFailure>* failures) override {
    if (drained_) return;
    drained_ = true;
    if (failures != nullptr) {
      failures->insert(failures->end(), std::make_move_iterator(presettled_.begin()),
                       std::make_move_iterator(presettled_.end()));
    }
    presettled_.clear();
    // Wait every group; never break early, so no status is left live.
    for (auto& set : sets_) {
      for (size_t g = 0; g < set->statuses.size(); ++g) {
        set->statuses[g].Wait();
        if (set->statuses[g].Succeeded()) continue;
        if (failures == nullptr) continue;
        TransferFailure f;
        f.tags = set->tags[g];
        f.code = set->statuses[g].CodeUint32();
        f.message = set->statuses[g].Message();
        f.endpoint = set->endpoints[g];
        failures->push_back(std::move(f));
      }
    }
  }

  PostSet* AddPostSet() {
    sets_.push_back(std::make_unique<PostSet>());
    return sets_.back().get();
  }
  bool Empty() const { return sets_.empty(); }
  void AddPresettled(TransferFailure f) { presettled_.push_back(std::move(f)); }

 private:
  std::vector<std::unique_ptr<PostSet>> sets_;
  // Failures from bounce plans that Submit already ran to completion.
  std::vector<TransferFailure> presettled_;
  bool drained_ = false;
};

// ---------------------------------------------------------------------------
//  Lifecycle
// ---------------------------------------------------------------------------

MoriIoEngine::MoriIoEngine(std::string engine_key, mori::io::IOEngineConfig io_config,
                           uint64_t bounce_bytes, UMBPIoEngineConfig transport)
    : local_engine_key_(std::move(engine_key)),
      io_config_(std::move(io_config)),
      transport_(std::move(transport)),
      bounce_size_(bounce_bytes) {}

MoriIoEngine::~MoriIoEngine() { Shutdown(); }

bool MoriIoEngine::Init() {
  if (io_engine_ != nullptr) return true;
  const bool strict = transport_.mode == UMBPTransferMode::kFabricStrict;
  const bool fabric = transport_.mode != UMBPTransferMode::kRdma;
  // The fabric has no listener: peers learn everything from the gRPC handshake.
  if (io_config_.host.empty()) {
    if (!strict) return false;
    io_config_.host = "127.0.0.1";
  }
  if (strict && transport_.fabric_kernel_path.empty()) {
    MORI_UMBP_ERROR("[MoriIoEngine] fabric_strict requires UMBP_FABRIC_KERNEL_PATH");
    return false;
  }

  io_engine_ = std::make_unique<mori::io::IOEngine>(local_engine_key_, io_config_);
  // Adopt whatever key the engine actually published: IsRemoteMemory compares
  // a descriptor's engineKey against this, so a transformed key here would make
  // every local buffer look remote.
  local_engine_key_ = io_engine_->GetEngineDesc().key;

  if (fabric && !transport_.fabric_kernel_path.empty()) {
    // mori-io prefers FABRIC over RDMA for every pair it can carry, so adding
    // the backend is all `auto` needs. Without the copy kernel the backend
    // would claim pairs it cannot serve, so `auto` leaves it out instead.
    try {
      io_engine_->CreateBackend(mori::io::BackendType::FABRIC, mori::io::FabricBackendConfig{});
      io_engine_->LoadFabricCopyModule(transport_.fabric_kernel_path);
      fabric_enabled_ = true;
    } catch (const std::exception& e) {
      MORI_UMBP_ERROR("[MoriIoEngine] fabric backend unavailable: {}", e.what());
      if (strict) {
        io_engine_.reset();
        return false;
      }
      io_engine_->RemoveBackend(mori::io::BackendType::FABRIC);
    }
  } else if (fabric) {
    MORI_UMBP_WARN("[MoriIoEngine] UMBP_FABRIC_KERNEL_PATH is unset; transfers stay on RDMA");
  }
  if (fabric_enabled_ && transport_.fabric_host_endpoints) {
    host_view_device_ = transport_.fabric_host_device;
    host_view_devices_ = transport_.fabric_host_devices;
    if (host_view_devices_.empty()) host_view_devices_.push_back(host_view_device_);
    host_view_device_ = host_view_devices_.front();
    host_views_api_.find = [this](uintptr_t address) { return HostViewFor(address); };
    host_views_api_.find_for = [this](uintptr_t address, int peer_device) {
      return HostViewFor(address, peer_device);
    };
    host_views_api_.required = strict;
  }
  if (strict) {
    // No RDMA backend and so no loopback or bounce pool.
    local_loopback_ = false;
    bounce_size_ = 0;
    std::string devices;
    for (int device : host_view_devices_)
      devices += (devices.empty() ? "" : ",") + std::to_string(device);
    MORI_UMBP_INFO("[MoriIoEngine] initialized key={} mode=fabric_strict host_view_device={}",
                   local_engine_key_,
                   devices.empty() ? std::to_string(host_view_device_) : devices);
    return true;
  }

  mori::io::RdmaBackendConfig rdma_cfg;
  rdma_cfg.qpPerTransfer = 4;
  rdma_cfg.enableTransferChunking = true;
  rdma_cfg.numNicsPerTransfer = 4;
  // Completion is read from the initiator's own CQ and peers never call
  // PopInboundTransferStatus, so a notification SEND per transfer would only cost
  // an SQ slot here, an RQ slot on the peer and a notifPool entry it never frees.
  rdma_cfg.enableNotification = false;
  // UMBP only sets the config defaults above.  All RDMA knobs (qpPerTransfer /
  // postBatchSize / numWorkerThreads / pollCqMode / chunking / numNics / ...)
  // are overridable via MORI_IO_* env in the RDMA backend ctor, shared by every
  // IO backend user; no UMBP-specific entry points.
  io_engine_->CreateBackend(mori::io::BackendType::RDMA, rdma_cfg);
  rdma_enabled_ = true;

  if (local_loopback_) {
    // mori-io addresses registered memory through a remote engine descriptor, so
    // a copy between two of OUR OWN buffers needs this engine to know itself.
    try {
      io_engine_->RegisterRemoteEngine(io_engine_->GetEngineDesc());
    } catch (const std::exception& e) {
      MORI_UMBP_ERROR("[MoriIoEngine] local loopback unavailable, self registration failed: {}",
                      e.what());
      local_loopback_ = false;
    }
  }

  if (bounce_size_ > 0) {
    bounce_buffer_ = std::make_unique<char[]>(bounce_size_);
    std::memset(bounce_buffer_.get(), 0, bounce_size_);
    bounce_ref_ = RegisterMemory(bounce_buffer_.get(), bounce_size_,
                                 mori::io::MemoryLocationType::CPU, /*device=*/-1);
    if (!bounce_ref_.HasMemoryDesc()) {
      MORI_UMBP_WARN("[MoriIoEngine] bounce buffer could not be registered; staging disabled");
      bounce_buffer_.reset();
      bounce_ref_ = TransferRef{};
      bounce_size_ = 0;
    }
  }

  MORI_UMBP_INFO("[MoriIoEngine] initialized on {}:{} bounce_bytes={} local_loopback={}",
                 io_config_.host, io_config_.port, bounce_size_, local_loopback_);
  return true;
}

void MoriIoEngine::Shutdown() {
  {
    std::lock_guard<std::mutex> lock(remotes_mutex_);
    remotes_.clear();
  }
  DropHostViews();
  {
    std::lock_guard<std::mutex> lock(host_views_mutex_);
    host_piece_lookup_ = nullptr;
  }
  host_view_device_ = -1;
  host_view_devices_.clear();
  fabric_enabled_ = false;
  rdma_enabled_ = false;
  if (io_engine_ != nullptr && bounce_buffer_ != nullptr) {
    io_engine_->DeregisterMemory(bounce_ref_.mem);
  }
  bounce_ref_ = TransferRef{};
  bounce_buffer_.reset();
  bounce_size_ = 0;
  io_engine_.reset();
}

// ---------------------------------------------------------------------------
//  Registration
// ---------------------------------------------------------------------------

TransferRef MoriIoEngine::RegisterFabricMemory(void* base, size_t size, int device,
                                               const mori::io::MemoryDesc& exported) {
  if (!io_engine_ || transport_.mode != UMBPTransferMode::kFabricStrict) return {};
  auto ref = TransferRef::HostBytes(base, size, mori::io::MemoryLocationType::GPU, device);
  ref.mem = io_engine_->RegisterFabricMemory(base, size, device, exported);
  return ref;
}

TransferRef MoriIoEngine::RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                                         int device) {
  TransferRef ref = TransferRef::HostBytes(base, size, loc, device);
  if (io_engine_ == nullptr || base == nullptr || size == 0) return ref;
  // Host memory has nothing to register with the fabric: it cannot be
  // exported, and locally it is reached through a host view. Leaving it
  // without a descriptor is what tells a peer it cannot name these bytes.
  if (!rdma_enabled_ && loc != mori::io::MemoryLocationType::GPU) return ref;
  ref.mem = io_engine_->RegisterMemory(base, size, device, loc);
  return ref;
}

void MoriIoEngine::Deregister(const TransferRef& ref) {
  if (io_engine_ == nullptr || !ref.HasMemoryDesc()) return;
  io_engine_->DeregisterMemory(ref.mem);
}

// ---------------------------------------------------------------------------
//  Host memory as a fabric endpoint
// ---------------------------------------------------------------------------

bool FabricReaches(const mori::io::MemoryDesc& local, const mori::io::MemoryDesc& remote) {
  if (local.loc != mori::io::MemoryLocationType::GPU ||
      remote.loc != mori::io::MemoryLocationType::GPU)
    return false;
  if (std::all_of(remote.fabricHandle.begin(), remote.fabricHandle.end(),
                  [](char byte) { return byte == 0; }))
    return false;
  const bool local_domain = local.vpodId >= 0 || !local.vpodPpodId.empty();
  const bool remote_domain = remote.vpodId >= 0 || !remote.vpodPpodId.empty();
  return local_domain && remote_domain && local.vpodId == remote.vpodId &&
         local.vpodPpodId == remote.vpodPpodId;
}

void MoriIoEngine::SetHostPieceLookup(HostPieceLookup lookup) {
  std::lock_guard<std::mutex> lock(host_views_mutex_);
  host_piece_lookup_ = std::move(lookup);
}

bool MoriIoEngine::HostRangeAddressable(const void* ptr, size_t bytes) const {
  if (io_engine_ == nullptr || host_view_device_ < 0 || ptr == nullptr || bytes == 0) return false;
  std::lock_guard<std::mutex> lock(host_views_mutex_);
  if (!host_piece_lookup_) return false;
  const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
  for (uintptr_t at = begin; at - begin < bytes;) {
    HostDevicePiece piece;
    if (!host_piece_lookup_(reinterpret_cast<const void*>(at), host_view_device_, &piece) ||
        piece.bytes == 0)
      return false;
    at = reinterpret_cast<uintptr_t>(piece.host_base) + piece.bytes;
  }
  return true;
}

void MoriIoEngine::DropHostViews(const void* base, size_t bytes) {
  std::vector<std::shared_ptr<const HostFabricView>> dropped;
  {
    std::lock_guard<std::mutex> lock(host_views_mutex_);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
    for (auto it = host_views_.begin(); it != host_views_.end();) {
      // A view is one whole registered piece, so any overlap retires it.
      const bool inside = base == nullptr || (it->second->host_base < begin + bytes &&
                                              begin < it->second->host_base + it->second->bytes);
      if (!inside) {
        ++it;
        continue;
      }
      dropped.push_back(std::move(it->second));
      it = host_views_.erase(it);
    }
  }
  if (io_engine_ == nullptr) return;
  for (const auto& view : dropped) {
    try {
      io_engine_->DeregisterMemory(view->ref.mem);
    } catch (const std::exception& e) {
      MORI_UMBP_WARN("[MoriIoEngine] host view deregistration failed: {}", e.what());
    }
  }
}

std::shared_ptr<const HostFabricView> MoriIoEngine::HostViewFor(uintptr_t address,
                                                                int peer_device) const {
  if (io_engine_ == nullptr || host_view_device_ < 0) return nullptr;
  // The GPU that copies for this peer device. With one configured it is that
  // one for every peer; with several, the peer's ordinal picks among them, so
  // what another tray's GPUs read and write is spread over this tray's.
  int device = host_view_device_;
  if (peer_device >= 0 && host_view_devices_.size() > 1) {
    device = host_view_devices_[static_cast<size_t>(peer_device) % host_view_devices_.size()];
  }
  std::lock_guard<std::mutex> lock(host_views_mutex_);
  const auto held_on = [&](int on) -> std::shared_ptr<const HostFabricView> {
    auto after = host_views_.upper_bound({on, address});
    if (after == host_views_.begin()) return nullptr;
    const auto& entry = *std::prev(after);
    if (entry.first.first != on || address - entry.second->host_base >= entry.second->bytes)
      return nullptr;
    return entry.second;
  };
  if (auto held = held_on(device)) return held;
  if (!host_piece_lookup_) return nullptr;
  HostDevicePiece piece;
  if (!host_piece_lookup_(reinterpret_cast<const void*>(address), device, &piece) ||
      piece.device_base == nullptr || piece.bytes == 0) {
    // Not addressable by the GPU picked for this peer: the first one serves.
    if (device == host_view_device_) return nullptr;
    device = host_view_device_;
    if (auto held = held_on(device)) return held;
    if (!host_piece_lookup_(reinterpret_cast<const void*>(address), device, &piece) ||
        piece.device_base == nullptr || piece.bytes == 0) {
      return nullptr;
    }
  }
  auto view = std::make_shared<HostFabricView>();
  view->host_base = reinterpret_cast<uintptr_t>(piece.host_base);
  view->bytes = piece.bytes;
  view->ref = TransferRef::HostBytes(piece.device_base, piece.bytes,
                                     mori::io::MemoryLocationType::GPU, device);
  try {
    // Registered as GPU memory: the fabric backend records the device's vPOD
    // and finds nothing to export, which is right -- this is a local operand.
    // RDMA registration is lazy, and the fabric is chosen first for every
    // pair this view is planned into, so no NIC region is ever made for it.
    view->ref.mem = io_engine_->RegisterMemory(piece.device_base, piece.bytes, device,
                                               mori::io::MemoryLocationType::GPU);
  } catch (const std::exception& e) {
    MORI_UMBP_WARN("[MoriIoEngine] host view registration failed for {} MiB at {}: {}",
                   piece.bytes >> 20, piece.host_base, e.what());
    return nullptr;
  }
  if (!view->ref.HasMemoryDesc()) return nullptr;
  host_views_[{device, view->host_base}] = view;
  return view;
}

std::vector<uint8_t> MoriIoEngine::PackedLocalEngineDesc() const {
  if (io_engine_ == nullptr) return {};
  msgpack::sbuffer sbuf;
  msgpack::pack(sbuf, io_engine_->GetEngineDesc());
  return std::vector<uint8_t>(sbuf.data(), sbuf.data() + sbuf.size());
}

// ---------------------------------------------------------------------------
//  Remote endpoints
// ---------------------------------------------------------------------------

bool MoriIoEngine::EnsureRemoteEngine(const std::string& node_id,
                                      const std::string& packed_engine_desc) {
  if (packed_engine_desc.empty()) {
    // Nothing new to learn: success only if we already know this peer's engine
    // (or if there is no engine at all, in which case there is nothing to
    // register and the caller's transfers will be rejected by CanHandle).
    if (io_engine_ == nullptr) return true;
    return HasRemoteEngine(node_id);
  }

  mori::io::EngineDesc desc;
  try {
    auto handle = msgpack::unpack(packed_engine_desc.data(), packed_engine_desc.size());
    desc = handle.get().as<mori::io::EngineDesc>();
  } catch (const std::exception& e) {
    MORI_UMBP_ERROR("[MoriIoEngine] EnsureRemoteEngine: bad engine desc from '{}': {}", node_id,
                    e.what());
    return false;
  }

  if (io_engine_ != nullptr) io_engine_->RegisterRemoteEngine(desc);

  std::lock_guard<std::mutex> lock(remotes_mutex_);
  auto& remote = remotes_[node_id];
  remote.engine_desc = std::move(desc);
  remote.engine_registered = (io_engine_ != nullptr);
  return true;
}

bool MoriIoEngine::HasRemoteEngine(const std::string& node_id) const {
  std::lock_guard<std::mutex> lock(remotes_mutex_);
  auto it = remotes_.find(node_id);
  return it != remotes_.end() && it->second.engine_registered;
}

void MoriIoEngine::ForgetRemote(const std::string& node_id) {
  std::lock_guard<std::mutex> lock(remotes_mutex_);
  remotes_.erase(node_id);
}

void MoriIoEngine::CacheRemoteBuffers(const std::string& node_id,
                                      const std::vector<BufferMemoryDescBytes>& descs) {
  if (descs.empty()) return;
  std::lock_guard<std::mutex> lock(remotes_mutex_);
  auto& remote = remotes_[node_id];
  for (const auto& d : descs) {
    if (d.backend_id >= kMaxBackendsPerPeer) {
      MORI_UMBP_ERROR("[MoriIoEngine] CacheRemoteBuffers: bad backend_id={} from '{}' (max {})",
                      d.backend_id, node_id, kMaxBackendsPerPeer);
      continue;
    }
    auto& shelf = remote.buffers[d.backend_id];
    if (shelf.size() <= d.buffer_index) shelf.resize(d.buffer_index + 1);
    if (d.desc_bytes.empty()) continue;

    mori::io::MemoryDesc mem;
    try {
      auto handle =
          msgpack::unpack(reinterpret_cast<const char*>(d.desc_bytes.data()), d.desc_bytes.size());
      mem = handle.get().as<mori::io::MemoryDesc>();
    } catch (const std::exception& e) {
      MORI_UMBP_ERROR(
          "[MoriIoEngine] CacheRemoteBuffers: bad desc from '{}' backend={} buffer_index={}: {}",
          node_id, d.backend_id, d.buffer_index, e.what());
      continue;
    }

    if (shelf[d.buffer_index].HasMemoryDesc()) {
      // Already hydrated.  First-write-wins is only safe while a descriptor is
      // immutable for a given address — a CHANGED descriptor means two buffers
      // are claiming one address, which does not fail loudly on its own: the
      // reader would keep planning RDMA against valid-looking memory and return
      // the wrong bytes as a hit.  That is exactly how the pre-backend_id
      // collision stayed invisible, so say so and keep the incumbent.
      const auto& held = shelf[d.buffer_index].mem;
      if (!(held == mem)) {
        MORI_UMBP_ERROR(
            "[MoriIoEngine] CacheRemoteBuffers: conflicting desc from '{}' backend={} "
            "buffer_index={} (held id={} data={:#x} size={}, offered id={} data={:#x} size={}); "
            "keeping the held one — the peer is publishing two buffers at one address",
            node_id, d.backend_id, d.buffer_index, held.id, held.data, held.size, mem.id, mem.data,
            mem.size);
      }
      continue;
    }
    shelf[d.buffer_index] = TransferRef::Remote(std::move(mem));
  }
}

bool MoriIoEngine::HasRemoteBuffers(const std::string& node_id) const {
  std::lock_guard<std::mutex> lock(remotes_mutex_);
  auto it = remotes_.find(node_id);
  if (it == remotes_.end()) return false;
  // True means "this peer's buffers are hydrated", which is what the caller
  // turns into BatchResolveKeysRequest.omit_descs.  GetPeerInfo publishes every
  // backend at once, so any non-empty shelf means the whole handshake landed.
  for (const auto& shelf : it->second.buffers) {
    if (!shelf.empty()) return true;
  }
  return false;
}

std::vector<TransferRef> MoriIoEngine::RemoteBufferSnapshot(const std::string& node_id,
                                                            uint32_t backend_id) const {
  if (backend_id >= kMaxBackendsPerPeer) return {};
  std::lock_guard<std::mutex> lock(remotes_mutex_);
  auto it = remotes_.find(node_id);
  if (it == remotes_.end()) return {};
  return it->second.buffers[backend_id];
}

// ---------------------------------------------------------------------------
//  Planning
// ---------------------------------------------------------------------------

namespace {

// A ref names memory this engine could reach over the wire.
bool IsRemoteMemory(const TransferRef& ref, const std::string& local_key) {
  return ref.HasMemoryDesc() && ref.mem.engineKey != local_key;
}

// Which endpoints the wire sees as remote.  Normally the ones whose descriptor
// names another engine.  With local loopback, a registered local host buffer
// paired with a registered local GPU buffer (the pair HbmCopyEngine normally
// owns) is carried by the NIC too, the engine being its own remote: the HOST
// side plays the remote, so the GPU initiates -- host -> GPU is a pull, GPU ->
// host a push.
struct WireRoles {
  bool src_remote;
  bool dst_remote;
};

WireRoles ClassifyEndpoints(const TransferRef& src, const TransferRef& dst,
                            const std::string& local_key, bool local_loopback) {
  WireRoles roles{IsRemoteMemory(src, local_key), IsRemoteMemory(dst, local_key)};
  if (!local_loopback || roles.src_remote || roles.dst_remote) return roles;  // not both local
  const bool src_gpu = src.loc == mori::io::MemoryLocationType::GPU;
  const bool dst_gpu = dst.loc == mori::io::MemoryLocationType::GPU;
  if (src.HasMemoryDesc() && dst.HasMemoryDesc() && src_gpu != dst_gpu) {
    roles.src_remote = !src_gpu;
    roles.dst_remote = !dst_gpu;
  }
  return roles;
}

// Whether the local endpoint can be staged through the host bounce pool.
//
// Addressability is not enough: staging is a std::memcpy in and out of a
// host-allocated region, so a GPU endpoint cannot take this path at all.  An
// unregistered GPU buffer is therefore rejected by Plan and surfaces as a
// per-key failure, rather than faulting inside the memcpy.  This is the single
// place the decision is made, which is why it belongs here and not at each of
// PoolClient's call sites — the transfer layer is the only layer that knows
// whether staging is involved.
bool IsBounceable(const TransferRef& local) {
  return local.HasHostPtr() && local.loc == mori::io::MemoryLocationType::CPU;
}

}  // namespace

bool MoriIoEngine::CanHandle(const TransferRef& src, const TransferRef& dst) const {
  if (io_engine_ == nullptr) return false;
  const auto [src_remote, dst_remote] =
      ClassifyEndpoints(src, dst, local_engine_key_, local_loopback_);
  if (src_remote == dst_remote) return false;  // both local or both remote
  const TransferRef& local = src_remote ? dst : src;
  const TransferRef& remote = src_remote ? src : dst;
  // Host memory a local GPU can address goes over the fabric in one copy.
  // Asked by the endpoint's base: every piece of one registration is alike.
  if (IsBounceable(local)) {
    const auto view = HostViewFor(reinterpret_cast<uintptr_t>(local.host_ptr));
    if (view != nullptr && FabricReaches(view->ref.mem, remote.mem)) return true;
  }
  if (local.HasMemoryDesc()) return true;          // zero copy
  return IsBounceable(local) && bounce_size_ > 0;  // staged through the pool
}

bool MoriIoEngine::CanHandleSized(const TransferRef& src, const TransferRef& dst,
                                  uint64_t item_bytes) const {
  if (!CanHandle(src, dst)) return false;
  // A loopback pair is two local endpoints; only that kind has a size floor.
  if (item_bytes < local_loopback_min_bytes_ && !IsRemoteMemory(src, local_engine_key_) &&
      !IsRemoteMemory(dst, local_engine_key_)) {
    return false;
  }
  return true;
}

namespace {

// Memory ids are per IOEngine, so two peers can share one; SameEndpoints tells
// a bucket's plans apart.
struct PairKey {
  mori::io::MemoryUniqueId src;
  mori::io::MemoryUniqueId dst;
  bool operator==(const PairKey& o) const noexcept { return src == o.src && dst == o.dst; }
};
struct PairKeyHash {
  size_t operator()(const PairKey& k) const noexcept {
    return HashCombine(std::hash<mori::io::MemoryUniqueId>{}(k.src),
                       std::hash<mori::io::MemoryUniqueId>{}(k.dst));
  }
};

// Zero copy: one plan per registered buffer pair, segments merged up to
// ibv_sge.length.  Staged: unregistered local memory takes bounce-pool offsets;
// a full pool starts a new plan, and an item larger than the pool is rejected.
class MoriIoPlanBuilder final : public TransferPlanBuilder {
 public:
  MoriIoPlanBuilder(const std::string& local_key, uint64_t bounce_size,
                    const TransferRef& bounce_ref, bool local_loopback = false,
                    bool fabric_strict = false, const HostFabricViews* host_views = nullptr)
      : local_key_(local_key),
        bounce_size_(bounce_size),
        bounce_ref_(bounce_ref),
        fabric_strict_(fabric_strict),
        host_views_(host_views),
        local_loopback_(local_loopback) {}

  void Add(const TransferItem& item) override {
    if (item.size == 0) return;
    const auto [src_remote, dst_remote] =
        ClassifyEndpoints(item.src, item.dst, local_key_, local_loopback_);
    if (src_remote == dst_remote) {  // both local or both remote
      out_.rejected_tags.push_back(item.tag);
      return;
    }
    const TransferRef& local = src_remote ? item.dst : item.src;
    if (host_views_ != nullptr && host_views_->find && IsBounceable(local)) {
      // A local host endpoint goes over the fabric through the address a local
      // GPU sees it at. One view is one registered piece, so an item that
      // crosses a piece boundary becomes one item per piece. Resolve every
      // part before adding any: an item is carried whole or rejected whole.
      const TransferRef& remote = src_remote ? item.src : item.dst;
      const uintptr_t first = reinterpret_cast<uintptr_t>(local.host_ptr) +
                              (src_remote ? item.dst_offset : item.src_offset);
      std::vector<TransferItem> parts;
      bool carried = true;
      for (uint64_t done = 0; carried && done < item.size;) {
        const auto view = HostView(first + done, remote.device);
        if (view == nullptr || !FabricReaches(view->ref.mem, remote.mem)) {
          carried = false;
          break;
        }
        const uint64_t in_view = first + done - view->host_base;
        const uint64_t bytes = std::min<uint64_t>(item.size - done, view->bytes - in_view);
        TransferItem part = item;
        part.size = bytes;
        if (src_remote) {
          part.src_offset = item.src_offset + done;
          part.dst = view->ref;
          part.dst_offset = in_view;
        } else {
          part.src = view->ref;
          part.src_offset = in_view;
          part.dst_offset = item.dst_offset + done;
        }
        parts.push_back(std::move(part));
        done += bytes;
      }
      if (carried) {
        for (const auto& part : parts) AddResolved(part, src_remote, dst_remote);
        return;
      }
      if (host_views_->required) {
        out_.rejected_tags.push_back(item.tag);
        return;
      }
    }
    AddResolved(item, src_remote, dst_remote);
  }

  TransferPlanSet Finish() override { return std::move(out_); }

 private:
  // The view holding `address`. Consecutive items usually share a piece, so
  // the last one answers without asking the engine.
  std::shared_ptr<const HostFabricView> HostView(uintptr_t address, int peer_device) {
    if (last_view_ == nullptr || peer_device != last_peer_device_ ||
        address < last_view_->host_base || address - last_view_->host_base >= last_view_->bytes) {
      last_view_ = host_views_->find_for ? host_views_->find_for(address, peer_device)
                                         : host_views_->find(address);
      last_peer_device_ = peer_device;
    }
    return last_view_;
  }

  void AddResolved(const TransferItem& item, bool src_remote, bool dst_remote) {
    const TransferDirection dir = dst_remote ? TransferDirection::kPush : TransferDirection::kPull;
    const TransferRef& local = src_remote ? item.dst : item.src;
    const TransferRef& remote = src_remote ? item.src : item.dst;
    const uint64_t local_off = src_remote ? item.dst_offset : item.src_offset;
    const uint64_t remote_off = src_remote ? item.src_offset : item.dst_offset;
    // With the fabric as the only transport, a pair it cannot carry has no
    // other way across: say so at planning rather than fail the copy later.
    if (fabric_strict_ && !FabricReaches(local.mem, remote.mem)) {
      out_.rejected_tags.push_back(item.tag);
      return;
    }

    if (local.HasMemoryDesc()) {
      auto& candidates = pair_to_plans_[PairKey{item.src.mem.id, item.dst.mem.id}];
      size_t pi = out_.plans.size();
      for (size_t cand : candidates) {
        if (SameEndpoints(out_.plans[cand], item.src, item.dst)) {
          pi = cand;
          break;
        }
      }
      if (pi == out_.plans.size()) {
        candidates.push_back(pi);
        out_.plans.push_back(PlanBetween(item, dir));
        bounce_cursor_.push_back(0);
      }
      AppendSegment(&out_.plans[pi], item.src_offset, item.dst_offset, item.size, item.tag, true,
                    kMaxSgeBytes);
      return;
    }

    // Unregistered local memory: stage through the bounce pool.
    if (bounce_size_ == 0 || !IsBounceable(local) || item.size > bounce_size_) {
      out_.rejected_tags.push_back(item.tag);
      return;
    }
    auto& candidates =
        bounce_to_plans_[PairKey{remote.mem.id, static_cast<mori::io::MemoryUniqueId>(dir)}];
    size_t pi = out_.plans.size();
    bool fresh = true;
    for (size_t& cand : candidates) {
      const TransferPlan& p = out_.plans[cand];
      const TransferRef& p_remote = (dir == TransferDirection::kPush) ? p.dst : p.src;
      if (p.dir != dir || p_remote.mem.engineKey != remote.mem.engineKey) continue;
      // Reuse while the pool has room, else retire it for a new plan.
      if (bounce_cursor_[cand] + item.size <= bounce_size_) {
        pi = cand;
        fresh = false;
      } else {
        cand = pi;  // now names the new plan
      }
      break;
    }
    if (fresh) {
      if (std::find(candidates.begin(), candidates.end(), pi) == candidates.end()) {
        candidates.push_back(pi);
      }
      TransferPlan plan;
      plan.dir = dir;
      plan.uses_bounce = true;
      // The bounce region stands in for the local side.
      plan.src = dir == TransferDirection::kPush ? bounce_ref_ : remote;
      plan.dst = dir == TransferDirection::kPush ? remote : bounce_ref_;
      out_.plans.push_back(std::move(plan));
      bounce_cursor_.push_back(0);
    }
    TransferPlan& plan = out_.plans[pi];
    const uint64_t bounce_off = bounce_cursor_[pi];
    bounce_cursor_[pi] += item.size;
    if (dir == TransferDirection::kPush) {
      AppendSegment(&plan, bounce_off, remote_off, item.size, item.tag, true, kMaxSgeBytes);
    } else {
      AppendSegment(&plan, remote_off, bounce_off, item.size, item.tag, true, kMaxSgeBytes);
    }
    plan.bounce_copies.push_back(TransferPlan::BounceCopy{
        static_cast<char*>(local.host_ptr) + local_off, bounce_off, item.size});
  }

  static constexpr size_t kMaxSgeBytes = std::numeric_limits<uint32_t>::max();

  const std::string& local_key_;
  const uint64_t bounce_size_;
  const TransferRef& bounce_ref_;
  const bool fabric_strict_;
  const HostFabricViews* const host_views_;
  std::shared_ptr<const HostFabricView> last_view_;
  int last_peer_device_ = -1;
  const bool local_loopback_;
  TransferPlanSet out_;
  std::unordered_map<PairKey, std::vector<size_t>, PairKeyHash> pair_to_plans_;
  std::unordered_map<PairKey, std::vector<size_t>, PairKeyHash> bounce_to_plans_;
  std::vector<uint64_t> bounce_cursor_;  // parallel to out_.plans
};

}  // namespace

std::unique_ptr<TransferPlanBuilder> MoriIoEngine::CreatePlanBuilder(
    size_t /*expected_items*/) const {
  return std::make_unique<MoriIoPlanBuilder>(local_engine_key_, bounce_size_, bounce_ref_,
                                             local_loopback_,
                                             transport_.mode == UMBPTransferMode::kFabricStrict,
                                             host_view_device_ >= 0 ? &host_views_api_ : nullptr);
}

std::unique_ptr<TransferPlanBuilder> MakeFabricPlanBuilder(const std::string& local_key,
                                                           uint64_t bounce_size,
                                                           const TransferRef& bounce_ref,
                                                           bool fabric_strict,
                                                           const HostFabricViews* host_views) {
  return std::make_unique<MoriIoPlanBuilder>(local_key, bounce_size, bounce_ref, false,
                                             fabric_strict, host_views);
}

std::unique_ptr<TransferPlanBuilder> MakeRdmaPlanBuilder(const std::string& local_key,
                                                         uint64_t bounce_size,
                                                         const TransferRef& bounce_ref,
                                                         bool local_loopback) {
  return std::make_unique<MoriIoPlanBuilder>(local_key, bounce_size, bounce_ref, local_loopback);
}

// ---------------------------------------------------------------------------
//  Submission
// ---------------------------------------------------------------------------

bool MoriIoEngine::PostPlans(const std::vector<TransferPlan>& plans, RdmaHandle* handle) {
  // One PostSet per direction: mori-io's batch calls are direction-typed.
  RdmaHandle::PostSet* pull = nullptr;
  RdmaHandle::PostSet* push = nullptr;
  auto set_for = [&](TransferDirection dir) -> RdmaHandle::PostSet* {
    RdmaHandle::PostSet*& slot = (dir == TransferDirection::kPull) ? pull : push;
    if (slot == nullptr) {
      slot = handle->AddPostSet();
      slot->is_pull = (dir == TransferDirection::kPull);
    }
    return slot;
  };

  for (const auto& plan : plans) {
    RdmaHandle::PostSet* set = set_for(plan.dir);
    const bool pulling = (plan.dir == TransferDirection::kPull);
    // local = dst when pulling, src when pushing.
    set->local_descs.push_back(pulling ? plan.dst.mem : plan.src.mem);
    set->remote_descs.push_back(pulling ? plan.src.mem : plan.dst.mem);
    set->local_offsets.push_back(pulling ? plan.dst_offsets : plan.src_offsets);
    set->remote_offsets.push_back(pulling ? plan.src_offsets : plan.dst_offsets);
    set->sizes.push_back(plan.sizes);
    set->tags.push_back(plan.tags);
    set->endpoints.push_back(pulling ? plan.src.mem.engineKey : plan.dst.mem.engineKey);
  }

  bool posted = false;
  for (RdmaHandle::PostSet* set : {pull, push}) {
    if (set == nullptr) continue;
    const size_t g = set->local_descs.size();
    // Built once at final size and never resized/moved: the backend holds raw
    // TransferStatus* into this vector for the life of the post.
    set->statuses = std::vector<mori::io::TransferStatus>(g);
    set->status_ptrs.resize(g);
    set->ids.resize(g);
    for (size_t i = 0; i < g; ++i) {
      set->status_ptrs[i] = &set->statuses[i];
      set->ids[i] = io_engine_->AllocateTransferUniqueId();
    }
    if (set->is_pull) {
      io_engine_->BatchRead(set->local_descs, set->local_offsets, set->remote_descs,
                            set->remote_offsets, set->sizes, set->status_ptrs, set->ids);
    } else {
      io_engine_->BatchWrite(set->local_descs, set->local_offsets, set->remote_descs,
                             set->remote_offsets, set->sizes, set->status_ptrs, set->ids);
    }
    posted = true;
  }
  return posted;
}

bool MoriIoEngine::RunBouncePlanInline(const TransferPlan& plan, TransferFailure* failure) {
  auto fail = [&](uint32_t code, std::string msg) {
    failure->tags = plan.tags;
    failure->code = code;
    failure->message = std::move(msg);
    failure->endpoint =
        (plan.dir == TransferDirection::kPull) ? plan.src.mem.engineKey : plan.dst.mem.engineKey;
    return false;
  };

  // Held for the whole staged round trip.  Never held across a return, which is
  // why a submit-all loop over several peers cannot deadlock on it.
  std::lock_guard<std::mutex> lock(bounce_mutex_);
  if (bounce_buffer_ == nullptr) return fail(0, "bounce buffer not configured");

  const bool pushing = (plan.dir == TransferDirection::kPush);
  if (pushing) {
    for (const auto& c : plan.bounce_copies) {
      if (c.bounce_offset + c.size > bounce_size_) return fail(0, "bounce offset overflow");
      std::memcpy(bounce_buffer_.get() + c.bounce_offset, c.host, c.size);
    }
  }

  RdmaHandle inflight;
  if (!PostPlans({plan}, &inflight)) return fail(0, "post failed");
  std::vector<TransferFailure> failures;
  inflight.Wait(&failures);
  if (!failures.empty()) {
    *failure = std::move(failures.front());
    return false;
  }

  if (!pushing) {
    for (const auto& c : plan.bounce_copies) {
      if (c.bounce_offset + c.size > bounce_size_) return fail(0, "bounce offset overflow");
      std::memcpy(c.host, bounce_buffer_.get() + c.bounce_offset, c.size);
    }
  }
  return true;
}

std::unique_ptr<TransferHandle> MoriIoEngine::Submit(std::vector<TransferPlan> plans) {
  if (plans.empty() || io_engine_ == nullptr) return nullptr;

  // Post the zero-copy plans FIRST (they do not block), then run the staged
  // ones inline so the staged round trips overlap the posted wire rather than
  // serializing behind it.
  std::vector<TransferPlan> direct;
  std::vector<size_t> bounced;
  direct.reserve(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    if (plans[i].uses_bounce) {
      bounced.push_back(i);
    } else {
      direct.push_back(std::move(plans[i]));
    }
  }

  auto handle = std::make_unique<RdmaHandle>();
  bool any = false;
  if (!direct.empty()) any = PostPlans(direct, handle.get());

  for (size_t i : bounced) {
    TransferFailure failure;
    if (RunBouncePlanInline(plans[i], &failure)) {
      any = true;
      continue;
    }
    MORI_UMBP_ERROR("[MoriIoEngine] staged transfer failed: code={} msg='{}' peer_engine='{}'",
                    failure.code, failure.message, failure.endpoint);
    handle->AddPresettled(std::move(failure));
    any = true;
  }

  if (!any) return nullptr;
  return handle;
}

}  // namespace mori::umbp
