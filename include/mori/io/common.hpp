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

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <msgpack.hpp>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "mori/application/transport/p2p/p2p.hpp"
#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/io/enum.hpp"
#include "mori/io/msgpack_adaptor.hpp"
#include "mori/io/peer_failure.hpp"
#include "mori/metrics/traffic_counters.hpp"

namespace mori {
namespace io {

struct BackendBitmap {
  uint32_t bits{0};

  BackendBitmap() = default;
  BackendBitmap(uint32_t backendBits) : bits(backendBits) {}
  BackendBitmap(BackendTypeVec availableBackends) {
    for (auto& be : availableBackends) SetBackend(be);
  }

  inline uint32_t GetBackendMask(BackendType type) { return 0x1 << static_cast<uint32_t>(type); }

  inline void SetBackend(BackendType type) { bits |= GetBackendMask(type); }
  inline bool IsAvailableBackend(BackendType type) { return GetBackendMask(type) & bits; }

  BackendBitmap FindCommonBackends(const BackendBitmap& rhs) {
    return BackendBitmap(bits & rhs.bits);
  }

  BackendTypeVec ToBackendTypeVec() const {
    BackendTypeVec vec;
    for (uint32_t i = 0; i < 32; i++) {
      if ((0x1 << i) & bits) vec.push_back(static_cast<BackendType>(i));
    }
    return vec;
  }

  constexpr bool operator==(const BackendBitmap& rhs) const noexcept { return bits == rhs.bits; }

  MSGPACK_DEFINE(bits);
};

using EngineKey = std::string;
// Per-backend descriptor payload, kept as an opaque byte vector on purpose:
//   * Backend-agnostic: common.hpp must not depend on OFI/RDMA/XGMI-specific
//     types (MR keys, fabric addr_names, IPC handles), so the payload stays a
//     blob and each backend defines/parses its own struct privately.
//   * Forward/backward compatible: adding or changing a backend's fields never
//     touches this shared struct's wire layout; unknown blobs are simply carried
//     through untouched by nodes that don't own that backend.
//   * Efficient + portable: msgpack serializes std::vector<uint8_t> as a compact
//     BIN field (not an int array), and uint8_t==unsigned char has an
//     unconditional msgpack adaptor on every platform.
// The cost is that consumers must reinterpret the bytes (raw handle or a
// msgpack-decoded struct); this is done once and cached, never per transfer.
using DescBlob = std::vector<uint8_t>;
using BackendDescBlobMap = std::unordered_map<BackendType, DescBlob>;

// The RAS runtime of the engine's process (include/mori/ras/ras.hpp): its peer listener, the
// token a connecting runtime must present, and its runtime UUID. Empty when the engine has no
// RAS, because RAS is built out, disabled, or failed to start; peers then don't link to it.
//
// It is EngineDesc's last field, not an entry in backendDescs: RAS isn't a backend, and
// MSGPACK_DEFINE arrays only grow at the end, so an older decoder ignores it and this decoder
// leaves it empty when an older EngineDesc lacks it.
struct RasDesc {
  std::string host;
  uint16_t port{0};
  std::string token;
  uint64_t uuidHi{0};
  uint64_t uuidLo{0};

  bool operator==(const RasDesc& rhs) const noexcept {
    return host == rhs.host && port == rhs.port && token == rhs.token && uuidHi == rhs.uuidHi &&
           uuidLo == rhs.uuidLo;
  }

  MSGPACK_DEFINE(host, port, token, uuidHi, uuidLo);
};

struct EngineDesc {
  EngineKey key;
  std::string nodeId;
  std::string hostname;
  std::string host;
  int port;
  int pid{0};
  // Backend-supplied descriptor blobs, captured by IOEngine after each backend
  // is created. Opaque bytes (see DescBlob) — e.g. OFI stores its addr_name.
  BackendDescBlobMap backendDescs;
  RasDesc ras;
  // Drawn at random when the engine is created, so that a process restarted under the
  // same key, address and pid is still told from the old one. 0 from an engine older than
  // the field.
  uint64_t incarnation{0};
  // Metrics `host` label of this engine's process; empty from an older peer. Not in operator==.
  std::string metricsHost;

  const std::string& MetricsHost() const { return metricsHost.empty() ? hostname : metricsHost; }

  bool operator==(const EngineDesc& rhs) const noexcept {
    return (key == rhs.key) && (nodeId == rhs.nodeId) && (hostname == rhs.hostname) &&
           (host == rhs.host) && (port == rhs.port) && (pid == rhs.pid) &&
           (backendDescs == rhs.backendDescs) && (ras == rhs.ras) &&
           (incarnation == rhs.incarnation);
  }

  // Append-only: new fields MUST go at the end to preserve wire compatibility.
  MSGPACK_DEFINE(key, nodeId, hostname, host, port, pid, backendDescs, ras, incarnation,
                 metricsHost);
};

using MemoryUniqueId = uint32_t;

constexpr size_t kIpcHandleSize = 64;

// Fabric (UALink super-node) shareable handle size. Equals the IPC handle size
// (hipMemFabricHandle_t is a 64-byte token, same width as hipIpcMemHandle_t).
constexpr size_t kFabricHandleSize = kIpcHandleSize;

struct MemoryDesc {
  EngineKey engineKey;
  MemoryUniqueId id{0};
  int deviceId{-1};
  std::string deviceBusId;
  uintptr_t data{0};
  size_t size{0};
  MemoryLocationType loc;
  std::array<char, kIpcHandleSize> ipcHandle{};
  int numaNode{-1};
  // Byte offset of `data` within its underlying device allocation. IPC handles
  // are keyed to the allocation base, so a sub-region registration (where
  // data = allocBase + ipcOffset, e.g. a per-layer view of a paged KV cache)
  // must add this offset back to the remapped base on the importing side.
  uintptr_t ipcOffset{0};
  // Fabric backend metadata. Populated by FabricBackend::RegisterMemory when the
  // GPU allocation is exportable over a scale-up fabric (UALink vPOD). Kept
  // separate from ipcHandle so XGMI and Fabric backends can register the same
  // memory without clobbering each other's handle.
  std::array<char, kFabricHandleSize> fabricHandle{};  // 64B fabric token (empty when N/A)
  int vpodId{-1};                                      // UALink vPOD id of deviceId (-1 = N/A)
  std::string vpodPpodId;                              // UALink ppod_id UUID ("" = N/A)
  // data may be a sub-allocation inside a larger fabric VMM allocation (e.g. a
  // torch tensor carved out of a MemPool segment). fabricHandle exports the whole
  // allocation; these locate `data` within it so the importer maps the allocation
  // and offsets to the right address.
  uint64_t fabricOffset{0};     // data - allocation base
  uint64_t fabricAllocSize{0};  // full size of the exported allocation
  // Per-backend inline memory metadata as opaque bytes (see DescBlob for why a
  // byte vector). OFI publishes its MR key here so peers skip the control-plane
  // fetch; base/size come from data/size.
  BackendDescBlobMap backendDescs;
  // Why no fabric handle was exported; empty on success or without a FABRIC backend.
  std::string fabricReason;
  // Physical GPU index on the registering host, for metrics labels; -1 = unknown. Not in
  // operator==: derived from deviceBusId.
  int gpuIndex{-1};

  // Not constexpr: comparing backendDescs (unordered_map) is not a constant expr.
  bool operator==(const MemoryDesc& rhs) const noexcept {
    return (engineKey == rhs.engineKey) && (id == rhs.id) && (deviceId == rhs.deviceId) &&
           (deviceBusId == rhs.deviceBusId) && (data == rhs.data) && (size == rhs.size) &&
           (loc == rhs.loc) && (numaNode == rhs.numaNode) && (ipcOffset == rhs.ipcOffset) &&
           (backendDescs == rhs.backendDescs);
  }

  // Append-only: new fields MUST go at the end to preserve wire compatibility.
  MSGPACK_DEFINE(engineKey, id, deviceId, deviceBusId, data, size, loc, ipcHandle, numaNode,
                 ipcOffset, fabricHandle, vpodId, vpodPpodId, fabricOffset, fabricAllocSize,
                 backendDescs, fabricReason, gpuIndex);
};

using TransferUniqueId = uint64_t;

struct TransferStatus {
 public:
  TransferStatus() = default;
  ~TransferStatus() { meter.Abandon(); }
  TransferStatus(const TransferStatus&) = delete;
  TransferStatus& operator=(const TransferStatus&) = delete;
  TransferStatus(TransferStatus&&) = delete;
  TransferStatus& operator=(TransferStatus&&) = delete;

  StatusCode Code() { return CodeWithProgress(); }
  uint32_t CodeUint32() { return static_cast<uint32_t>(Code()); }

  std::string Message() {
    std::lock_guard<std::mutex> lock(msgMu);
    return msg;
  }

  void Update(enum StatusCode val, const std::string& message) {
    {
      std::lock_guard<std::mutex> lock(msgMu);
      StatusCode current = code.load(std::memory_order_relaxed);
      if (current > StatusCode::ERR_BEGIN) return;

      msg = message;
      // Before the code: a waiter that sees it may destroy or reuse this status.
      FinishMeter(val);
      code.store(val, std::memory_order_release);
    }
    cv_.notify_all();
  }

  bool Init() { return Code() == StatusCode::INIT; }
  bool InProgress() { return Code() == StatusCode::IN_PROGRESS; }
  bool Succeeded() { return Code() == StatusCode::SUCCESS; }
  bool Failed() { return Code() > StatusCode::ERR_BEGIN; }

  void SetCode(enum StatusCode val) {
    {
      std::lock_guard<std::mutex> lock(msgMu);
      FinishMeter(val);
      code.store(val, std::memory_order_release);
    }
    if (val != StatusCode::INIT && val != StatusCode::IN_PROGRESS) {
      cv_.notify_all();
    }
  }
  void SetMessage(const std::string& val) {
    std::lock_guard<std::mutex> lock(msgMu);
    msg = val;
  }

  void Wait() { (void)WaitFor(-1); }

  // timeoutMs < 0 waits indefinitely, timeoutMs == 0 polls once, timeoutMs > 0
  // waits up to the requested deadline. The returned code may still be
  // IN_PROGRESS when a bounded wait times out.
  StatusCode WaitFor(int timeoutMs = -1) {
    StatusCode current = code.load(std::memory_order_acquire);
    if (current != StatusCode::IN_PROGRESS) return current;

    PollProgress();
    if (timeoutMs == 0) {
      return code.load(std::memory_order_acquire);
    }

    if (timeoutMs < 0) {
      if (waitCallback) {
        waitCallback();
        return code.load(std::memory_order_acquire);
      }

      std::unique_lock<std::mutex> lock(msgMu);
      cv_.wait(lock,
               [&] { return code.load(std::memory_order_acquire) != StatusCode::IN_PROGRESS; });
      return code.load(std::memory_order_acquire);
    }

    std::unique_lock<std::mutex> lock(msgMu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    // A status that completes only when polled (XGMI, FABRIC) is never notified, so wake up to
    // poll it, backing off from 50 us to 1 ms. Others are completed by a thread that notifies cv_.
    auto pollInterval = std::chrono::microseconds(50);
    while (code.load(std::memory_order_acquire) == StatusCode::IN_PROGRESS) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) break;
      if (progressCallback) {
        cv_.wait_until(lock, std::min(deadline, now + pollInterval));
        pollInterval = std::min(pollInterval * 2, std::chrono::microseconds(1000));
      } else {
        cv_.wait_until(lock, deadline);
      }
      lock.unlock();
      PollProgress();
      lock.lock();
    }
    return code.load(std::memory_order_acquire);
  }

  // Starts metering this status's transfer; a null `flow` (metrics off) does nothing.
  void StartMeter(IoFlowCounters* flow, IoOp op, uint64_t bytes) { meter.Start(flow, op, bytes); }

  void SetWaitCallback(std::function<void()> cb) { waitCallback = std::move(cb); }
  void SetProgressCallback(std::function<void()> cb) { progressCallback = std::move(cb); }

 private:
  StatusCode CodeWithProgress() {
    PollProgress();
    return code.load(std::memory_order_acquire);
  }

  void PollProgress() {
    if (code.load(std::memory_order_acquire) != StatusCode::IN_PROGRESS) return;
    if (progressCallback) progressCallback();
  }

  void FinishMeter(StatusCode val) {
    if (val != StatusCode::INIT && val != StatusCode::IN_PROGRESS) {
      meter.Finish(val == StatusCode::SUCCESS);
    }
  }

  IoPerTransferMeter meter;

  std::atomic<StatusCode> code{StatusCode::INIT};
  mutable std::mutex msgMu;
  std::string msg;
  std::function<void()> waitCallback;
  std::function<void()> progressCallback;
  std::condition_variable cv_;
};

using SizeVec = std::vector<size_t>;
using MemDescVec = std::vector<MemoryDesc>;
using BatchSizeVec = std::vector<SizeVec>;
using TransferUniqueIdVec = std::vector<TransferUniqueId>;
using TransferStatusPtrVec = std::vector<TransferStatus*>;

}  // namespace io
}  // namespace mori
