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
#include "src/io/rdma/backend_impl.hpp"

#include <infiniband/verbs.h>  // dereferences ibvHandle.qp/cq/compCh (forward-declared in core)
#include <sys/epoll.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>

#include "mori/io/env.hpp"
#include "mori/io/logging.hpp"
#include "mori/metrics/metrics.hpp"
#include "src/io/rdma/async_event_monitor.hpp"
#include "src/io/rdma/protocol.hpp"
#include "src/io/rdma/verbs_ops.hpp"
#include "src/io/roctx_mori.hpp"  // ADDITIVE: async post-to-completion range stop
namespace mori {
namespace io {

static void ValidateRdmaNotificationConfig(const RdmaBackendConfig& config) {
  if (config.enableNotification && config.notifPerQp == 0) {
    MORI_IO_ERROR(
        "Invalid RDMA config: notifPerQp must be >= 1 when notification is enabled; got {}",
        config.notifPerQp);
    throw std::runtime_error(
        "Invalid RDMA config: notifPerQp must be >= 1 when notification is "
        "enabled");
  }
}

void ValidateRdmaTransferConfig(const RdmaBackendConfig& config) {
  if (config.maxChunksPerTransfer < 1) {
    MORI_IO_ERROR("Invalid RDMA config: maxChunksPerTransfer must be >= 1; got {}",
                  config.maxChunksPerTransfer);
    throw std::runtime_error("Invalid RDMA config: maxChunksPerTransfer must be >= 1");
  }
  if (config.numNicsPerTransfer < 1) {
    MORI_IO_ERROR("Invalid RDMA config: numNicsPerTransfer must be >= 1; got {}",
                  config.numNicsPerTransfer);
    throw std::runtime_error("Invalid RDMA config: numNicsPerTransfer must be >= 1");
  }
  if (config.enableTransferChunking && config.chunkBytes < 4096) {
    MORI_IO_ERROR(
        "Invalid RDMA config: chunkBytes must be >= 4096 when chunking is enabled; got {}",
        config.chunkBytes);
    throw std::runtime_error(
        "Invalid RDMA config: chunkBytes must be >= 4096 when chunking is enabled");
  }
}

bool UsesInlineOnly(const RdmaBackendConfig& config) { return config.numNicsPerTransfer > 1; }

static const char* MemoryLocationTypeName(MemoryLocationType loc) {
  switch (loc) {
    case MemoryLocationType::CPU:
      return "CPU";
    case MemoryLocationType::GPU:
      return "GPU";
    case MemoryLocationType::Unknown:
    default:
      return "Unknown";
  }
}

// Parse MORI_IO_POLL_CQ_MODE: "0"/"polling" or "1"/"event" (case-insensitive).
// Returns nullopt for anything else so env::Override warns and keeps the
// config value (no silent fallback).
std::optional<PollCqMode> ParsePollCqMode(const char* raw) {
  if (std::strcmp(raw, "0") == 0 || mori::env::detail::EqualsIgnoreCase(raw, "polling")) {
    return PollCqMode::POLLING;
  }
  if (std::strcmp(raw, "1") == 0 || mori::env::detail::EqualsIgnoreCase(raw, "event")) {
    return PollCqMode::EVENT;
  }
  return std::nullopt;
}

// Parse MORI_IO_POST_BATCH_SIZE: only -1 (auto) or a positive int are valid.
// Rejects 0 / negatives (which the post path would silently clamp to 1) so
// env::Override warns and keeps the config value.
std::optional<int> ParsePostBatchSize(const char* raw) {
  if (std::strcmp(raw, "-1") == 0) return -1;
  return mori::env::detail::ParsePositiveInt(raw);
}

int ResolveRequestedNics(const RdmaBackendConfig& config, const TopoKey& local,
                         const TopoKey& remote) {
  if (local.loc == MemoryLocationType::GPU || remote.loc == MemoryLocationType::GPU) {
    return 1;
  }
  return std::max(1, config.numNicsPerTransfer);
}

enum class CqeFailureOrigin : uint8_t {
  BatchTransfer = 0,
  NotificationSend,
  NotificationRecv,
  Unknown,
};

struct CqeFailureAdvice {
  const char* statusText{nullptr};
  std::string hint;

  bool HasHint() const { return !hint.empty(); }

  std::string ComposeStatusMessage() const {
    std::string message = statusText != nullptr ? statusText : "unknown";
    if (hint.empty()) return message;
    message += " Hint: ";
    message += hint;
    return message;
  }
};

class TcpEndpointGuard {
 public:
  TcpEndpointGuard(application::TCPContext* ctx, application::TCPEndpointHandle ep)
      : ctx_(ctx), ep_(ep), armed_(true) {}
  ~TcpEndpointGuard() {
    if (armed_ && ctx_ != nullptr) ctx_->CloseEndpointNoThrow(ep_);
  }

  TcpEndpointGuard(const TcpEndpointGuard&) = delete;
  TcpEndpointGuard& operator=(const TcpEndpointGuard&) = delete;

 private:
  application::TCPContext* ctx_{nullptr};
  application::TCPEndpointHandle ep_{};
  bool armed_{false};
};

class PendingEndpointGuard {
 public:
  PendingEndpointGuard(RdmaManager* rdma, int devId, application::RdmaEndpoint ep)
      : rdma_(rdma), devId_(devId), ep_(ep), armed_(true) {}
  ~PendingEndpointGuard() {
    if (armed_ && rdma_ != nullptr) rdma_->DestroyEndpointNoThrow(devId_, ep_);
  }

  PendingEndpointGuard(const PendingEndpointGuard&) = delete;
  PendingEndpointGuard& operator=(const PendingEndpointGuard&) = delete;

  void Commit() noexcept { armed_ = false; }

 private:
  RdmaManager* rdma_{nullptr};
  int devId_{-1};
  application::RdmaEndpoint ep_{};
  bool armed_{false};
};

static void LogAsyncTransferFailureIfNeeded(internal::IoCallDiagnostics* diagnostics, uint32_t code,
                                            const std::string& message) {
  if (diagnostics == nullptr || diagnostics->Label() == nullptr) return;

  internal::IoFailureKind failureKind = diagnostics->CurrentFailureKind();
  if (failureKind != internal::IoFailureKind::FlushCascade ||
      !diagnostics->TryMarkLogged(failureKind)) {
    return;
  }

  MORI_IO_DEBUG("{} error {} message {}", diagnostics->Label(), code, message);
}

static CqeFailureOrigin ClassifyCqeFailureOrigin(uint64_t wrId, uint32_t notifPerQp) {
  if (IsNotifSendWrId(wrId)) return CqeFailureOrigin::NotificationSend;
  if (wrId < notifPerQp) return CqeFailureOrigin::NotificationRecv;
  return CqeFailureOrigin::BatchTransfer;
}

static CqeFailureAdvice DescribeCqeFailure(ibv_wc_status status, CqeFailureOrigin origin,
                                           const RdmaBackendConfig& config) {
  CqeFailureAdvice advice{ibv_wc_status_str(status), {}};
  switch (status) {
    case IBV_WC_RETRY_EXC_ERR:
      advice.hint =
          "transport retry limit exceeded; check peer liveness/connectivity, verify GID "
          "selection (unset or correct MORI_IB_GID_INDEX), and if running RoCE verify QoS "
          "settings such as MORI_IO_SL/MORI_IO_TC or MORI_RDMA_SL/MORI_RDMA_TC. A peer that is "
          "alive but slow to ack needs a longer retry budget: raise MORI_IO_QP_TIMEOUT (default "
          "14, ~537ms; each step doubles the wait, max 31). MORI_IO_QP_RETRY_CNT already "
          "defaults to 7, the largest value the field holds, so only the timeout can be widened.";
      break;
    case IBV_WC_RNR_RETRY_EXC_ERR:
      if (origin == CqeFailureOrigin::NotificationSend) {
        advice.hint =
            "receiver not ready for SEND completions; if notifications are enabled, ensure the "
            "peer pre-posts enough RECV WRs. Try increasing notifPerQp / MORI_IO_QP_MAX_RECV_WR "
            "(current notifPerQp=" +
            std::to_string(config.notifPerQp) +
            "), or set MORI_IO_ENABLE_NOTIFICATION=0 if inbound notification is not required.";
      } else {
        advice.hint =
            "receiver not ready; check the peer receive path. If this is related to MORI "
            "notifications, increase notifPerQp / MORI_IO_QP_MAX_RECV_WR or disable "
            "MORI_IO_ENABLE_NOTIFICATION when inbound notification is not required.";
      }
      break;
    case IBV_WC_LOC_PROT_ERR:
      advice.hint =
          "local protection error; verify the local buffer is still registered with MORI, lkey "
          "matches the posted WR, and transfer offsets/lengths stay within the registered range.";
      break;
    case IBV_WC_LOC_LEN_ERR:
      advice.hint =
          "local length error; verify SGE lengths and transfer offsets stay within the registered "
          "local MR bounds.";
      break;
    case IBV_WC_REM_ACCESS_ERR:
      advice.hint =
          "remote access error; verify the remote buffer is still registered, rkey/permissions "
          "allow this operation, and remote offsets/lengths stay within the registered range.";
      break;
    case IBV_WC_REM_OP_ERR:
      advice.hint =
          "remote operation error; verify both peers use compatible verbs/QP state and the remote "
          "endpoint supports the requested RDMA operation.";
      break;
    default:
      break;
  }
  return advice;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           RdmaManager                                          */
/* ---------------------------------------------------------------------------------------------- */

RdmaManager::RdmaManager(const RdmaBackendConfig cfg, application::RdmaContext* ctx)
    : config(cfg), ctx(ctx) {
  application::RdmaDeviceList devices = ctx->GetRdmaDeviceList();
  availDevices = GetActiveDevicePortList(devices);
  if (availDevices.empty()) {
    throw std::runtime_error("RdmaManager: no active RDMA device/port found");
  }

  deviceCtxs.resize(availDevices.size(), nullptr);
  // Sent in every handshake, metrics on or off: the peer labels its traffic by NIC.
  availNetdevs_.reserve(availDevices.size());
  for (const auto& dev : availDevices) {
    availNetdevs_.push_back(mori::metrics::NetdevForIbdev(dev.first->Name()));
  }
  portDown_ = std::make_unique<std::atomic<bool>[]>(availDevices.size());
  portRejected_ = std::make_unique<std::atomic<uint64_t>[]>(availDevices.size());
  for (size_t i = 0; i < availDevices.size(); ++i) {
    portDown_[i].store(false, std::memory_order_relaxed);
    portRejected_[i].store(0, std::memory_order_relaxed);
  }
  env::Override("MORI_IO_PORT_DOWN_FAIL_FAST", portDownFailFast_, mori::env::detail::ParseBool);
  topo.reset(new application::TopoSystem());

  bool enableAsyncEvents = true;
  env::Override("MORI_IO_ENABLE_ASYNC_EVENTS", enableAsyncEvents, mori::env::detail::ParseBool);
  if (enableAsyncEvents) {
    bool failOnAsyncEvent = true;
    env::Override("MORI_IO_FAIL_ON_ASYNC_EVENT", failOnAsyncEvent, mori::env::detail::ParseBool);

    QpErrorHandler handler = nullptr;
    if (failOnAsyncEvent) {
      handler = [this](const QpErrorEvent& event) { FailInFlightTransfers(event); };
    }

    auto logger = mori::ModuleLogger::GetInstance().GetLogger(mori::modules::IO);
    asyncEventMonitor_ = RdmaAsyncEventMonitor::Create(
        devices, logger, std::move(handler), [this](const PeerFailureReport& report) {
          if (portDownFailFast_ && report.scope == FailureScope::kPort) {
            for (size_t i = 0; i < availDevices.size(); ++i) {
              const auto& [device, port] = availDevices[i];
              if (device->Name() != report.event.deviceName || port != report.event.portNum)
                continue;
              bool down = !report.recovery;
              bool previous = portDown_[i].exchange(down, std::memory_order_relaxed);
              // Publish before logging: a logging failure must not hide the event.
              peerFailures_.Report(report);
              if (down && !previous) {
                MORI_IO_ERROR("local port {}:{} is down; rejecting new submissions until ACTIVE",
                              device->Name(), port);
              } else if (!down && previous) {
                MORI_IO_INFO("local port {}:{} is ACTIVE; rejected {} submission(s) while down",
                             device->Name(), port,
                             portRejected_[i].exchange(0, std::memory_order_relaxed));
              }
              return;
            }
          }
          // Publish after the gate update, so consumers observe consistent admission.
          peerFailures_.Report(report);
        });
    if (!asyncEventMonitor_ && logger) {
      logger->error("Failed to start RDMA async event monitor; continuing without it");
    }
  }
}

RdmaManager::~RdmaManager() {
  // Join the monitor thread first: its handlers reach back into this object and
  // into endpoint ledgers, neither of which may be torn down under it.
  asyncEventMonitor_.reset();

  for (const auto& [device, port] : availDevices) {
    Verbs().ReleaseAsyncContext(device->GetIbvContext());
  }

  for (auto* devCtx : deviceCtxs) {
    if (devCtx != nullptr) {
      delete devCtx;
    }
  }
  deviceCtxs.clear();

  if (ctx != nullptr) {
    delete ctx;
    ctx = nullptr;
  }
}

std::vector<std::pair<int, int>> RdmaManager::Search(TopoKey key, int requestedNics) {
  if (requestedNics <= 0) {
    requestedNics = std::max(1, config.numNicsPerTransfer);
  }

  if (key.loc == MemoryLocationType::GPU) {
    std::vector<std::string> nicNames;
    if (requestedNics == 1) {
      std::string nicName = topo->MatchGpuAndNic(key.deviceId);
      if (!nicName.empty()) nicNames.push_back(std::move(nicName));
    } else {
      nicNames = topo->MatchGpuAndNics(key.deviceId, requestedNics);
    }

    std::vector<std::pair<int, int>> matches;
    matches.reserve(nicNames.size());
    for (const auto& nicName : nicNames) {
      for (int i = 0; i < availDevices.size(); i++) {
        if (availDevices[i].first->Name() == nicName) {
          matches.push_back({i, 1});
          break;
        }
      }
    }
    if (!matches.empty()) return matches;
    MORI_IO_WARN("No matching NIC found for GPU {}", key.deviceId);
  } else if (key.loc == MemoryLocationType::CPU) {
    if (availDevices.empty()) return {};
    const char* envNic = std::getenv("MORI_IO_RDMA_NIC_IDX");
    if (envNic) {
      if (requestedNics > 1) {
        MORI_IO_WARN("MORI_IO_RDMA_NIC_IDX pins a single NIC; multi-NIC selection is disabled");
      }
      int idx = std::atoi(envNic);
      if (idx >= 0 && idx < static_cast<int>(availDevices.size())) {
        return {{idx, 1}};
      }
      MORI_IO_WARN("MORI_IO_RDMA_NIC_IDX={} out of range [0, {}), falling back to round-robin", idx,
                   availDevices.size());
    }

    if (requestedNics == 1) {
      int idx = (roundRobinCounter.fetch_add(1, std::memory_order_relaxed) % availDevices.size());
      return {{idx, 1}};
    }

    std::vector<std::string> nicNames = topo->MatchCpuNics(key.numaNode, requestedNics);
    std::vector<std::pair<int, int>> matches;
    matches.reserve(nicNames.size());
    for (const auto& nicName : nicNames) {
      for (int i = 0; i < availDevices.size(); i++) {
        if (availDevices[i].first->Name() == nicName) {
          matches.push_back({i, 1});
          break;
        }
      }
    }
    if (!matches.empty()) return matches;
    MORI_IO_WARN("No matching NIC found for CPU numa node {}", key.numaNode);
  }
  MORI_IO_ERROR(
      "topo searching for device other than CPU/GPU is not implemented yet, returning default "
      "device 0");
  return {{0, 1}};
}

/* ----------------------------------- Local Memory Management ---------------------------------- */
std::optional<application::RdmaMemoryRegion> RdmaManager::GetLocalMemory(int devId,
                                                                         MemoryUniqueId id) {
  std::shared_lock<std::shared_mutex> lock(mu);
  MemoryKey key{devId, id};
  if (mTable.find(key) == mTable.end()) return std::nullopt;
  return mTable.at(key);
}

application::RdmaMemoryRegion RdmaManager::RegisterLocalMemory(int devId, const MemoryDesc& desc) {
  std::unique_lock<std::shared_mutex> lock(mu);
  MemoryKey key{devId, desc.id};
  // Once only: a second ibv_reg_mr would replace the first MR in mTable and leak it.
  if (auto it = mTable.find(key); it != mTable.end()) return it->second;
  application::RdmaDeviceContext* devCtx = GetOrCreateDeviceContext(devId);
  mTable[key] = devCtx->RegisterRdmaMemoryRegionAuto(reinterpret_cast<void*>(desc.data), desc.size);
  return mTable[key];
}

void RdmaManager::DeregisterLocalMemory(int devId, const MemoryDesc& desc) {
  std::unique_lock<std::shared_mutex> lock(mu);
  MemoryKey key{devId, desc.id};
  if (mTable.find(key) != mTable.end()) {
    deviceCtxs[devId]->DeregisterRdmaMemoryRegion(reinterpret_cast<void*>(desc.data));
    mTable.erase(key);
  }
}

void RdmaManager::RemoveEndpoints(const SnapshotVector& runtimes) {
  std::unique_lock<std::shared_mutex> lock(mu);
  for (const auto& rt : runtimes) endpointsById_.erase(rt->id);
  endpointsEpoch_.fetch_add(1, std::memory_order_release);
}

application::RdmaMemoryRegion RdmaManager::RegisterLocalBuffer(int devId, void* buf, size_t size) {
  std::unique_lock<std::shared_mutex> lock(mu);
  assert(devId >= 0 && devId < static_cast<int>(deviceCtxs.size()) && deviceCtxs[devId] != nullptr);
  return deviceCtxs[devId]->RegisterRdmaMemoryRegionAuto(buf, size);
}

void RdmaManager::DeregisterLocalBuffer(int devId, void* buf) {
  std::unique_lock<std::shared_mutex> lock(mu);
  if (devId >= 0 && devId < static_cast<int>(deviceCtxs.size()) && deviceCtxs[devId] != nullptr) {
    deviceCtxs[devId]->DeregisterRdmaMemoryRegion(buf);
  }
}

void RdmaManager::DeregisterLocalMemory(const MemoryDesc& desc) {
  std::unique_lock<std::shared_mutex> lock(mu);
  std::vector<MemoryKey> keysToErase;
  keysToErase.reserve(mTable.size());
  for (const auto& [key, _] : mTable) {
    if (key.id == desc.id) keysToErase.push_back(key);
  }
  for (const auto& key : keysToErase) {
    auto it = mTable.find(key);
    if (it == mTable.end()) continue;
    if (key.devId >= 0 && key.devId < static_cast<int>(deviceCtxs.size()) &&
        deviceCtxs[key.devId] != nullptr) {
      deviceCtxs[key.devId]->DeregisterRdmaMemoryRegion(reinterpret_cast<void*>(desc.data));
    }
    mTable.erase(it);
  }
}

/* ---------------------------------- Remote Memory Management ---------------------------------- */
std::optional<application::RdmaMemoryRegion> RdmaManager::GetRemoteMemory(EngineKey ekey,
                                                                          int remRdmaDevId,
                                                                          MemoryUniqueId id) {
  std::shared_lock<std::shared_mutex> lock(mu);
  auto remoteIt = remotes.find(ekey);
  if (remoteIt == remotes.end()) return std::nullopt;
  MemoryKey key{remRdmaDevId, id};
  const RemoteEngineMeta& remote = remoteIt->second;
  if (remote.mTable.find(key) == remote.mTable.end()) {
    return std::nullopt;
  }
  return remote.mTable.at(key);
}

uint64_t RdmaManager::RemoteMemoryEpoch(const EngineKey& ekey) const {
  std::shared_lock<std::shared_mutex> lock(mu);
  auto it = remoteMemoryEpochs_.find(ekey);
  return it == remoteMemoryEpochs_.end() ? 0 : it->second;
}

void RdmaManager::RegisterRemoteMemory(EngineKey ekey, int remRdmaDevId, MemoryUniqueId id,
                                       application::RdmaMemoryRegion mr, uint64_t epoch) {
  std::unique_lock<std::shared_mutex> lock(mu);
  // A fence since the region was asked for dropped the cache; the reply may come from
  // the incarnation it fenced, so it is not cached.
  auto epochIt = remoteMemoryEpochs_.find(ekey);
  if ((epochIt == remoteMemoryEpochs_.end() ? 0 : epochIt->second) != epoch) return;
  MemoryKey key{remRdmaDevId, id};
  RemoteEngineMeta& remote = remotes[ekey];
  remote.mTable[key] = mr;
}

void RdmaManager::DeregisterRemoteMemory(EngineKey ekey, int remRdmaDevId, MemoryUniqueId id) {
  std::unique_lock<std::shared_mutex> lock(mu);
  RemoteEngineMeta& remote = remotes[ekey];
  MemoryKey key{remRdmaDevId, id};
  if (remote.mTable.find(key) != remote.mTable.end()) {
    remote.mTable.erase(key);
  }
}

/* ------------------------------------- Endpoint Management ------------------------------------ */
int RdmaManager::CountEndpoint(EngineKey engine, TopoKeyPair key) {
  std::shared_lock<std::shared_mutex> lock(mu);
  auto remoteIt = remotes.find(engine);
  if (remoteIt == remotes.end()) return 0;
  auto tableIt = remoteIt->second.rTable.find(key);
  if (tableIt == remoteIt->second.rTable.end()) return 0;
  return tableIt->second.size();
}

EpPairVec RdmaManager::GetAllEndpoint(EngineKey engine, TopoKeyPair key) {
  std::shared_lock<std::shared_mutex> lock(mu);
  auto remoteIt = remotes.find(engine);
  if (remoteIt == remotes.end()) return {};
  auto tableIt = remoteIt->second.rTable.find(key);
  if (tableIt == remoteIt->second.rTable.end()) return {};
  return tableIt->second;
}

EpPairVec RdmaManager::GetLiveEndpoints(EngineKey engine, TopoKeyPair key) {
  EpPairVec eps = GetAllEndpoint(engine, key);
  eps.erase(std::remove_if(eps.begin(), eps.end(),
                           [this](const EpPair& ep) {
                             return NeedsQpReplacement(ep.ldevId, ep.local.handle.qpn);
                           }),
            eps.end());
  return eps;
}

application::RdmaEndpointConfig RdmaManager::GetRdmaEndpointConfig(int devId) {
  const auto& [device, portId] = availDevices[devId];
  const auto* deviceAttr = device->GetDeviceAttr();

  application::RdmaEndpointConfig epConfig{};
  epConfig.portId = portId;
  epConfig.gidIdx = -1;
  const char* envGidIdx = std::getenv("MORI_IB_GID_INDEX");
  if (envGidIdx != nullptr) {
    epConfig.gidIdx = std::atoi(envGidIdx);
  }

  epConfig.enableSrq = false;
  // The atomic buffer serves shmem's proxied atomics; MORI-IO never posts an atomic.
  epConfig.atomicIbufSlots = 0;
  epConfig.alignment = PAGESIZE;
  epConfig.withCompChannel = (config.pollCqMode == PollCqMode::EVENT);

  bool is_ionic = (deviceAttr->orig_attr.vendor_id ==
                   static_cast<uint32_t>(application::RdmaDeviceVendorId::Pensando));

  uint32_t maxQpWr = static_cast<uint32_t>(deviceAttr->orig_attr.max_qp_wr);
  uint32_t maxCqe = static_cast<uint32_t>(deviceAttr->orig_attr.max_cqe);
  uint32_t maxSge = static_cast<uint32_t>(deviceAttr->orig_attr.max_sge);
  if (is_ionic) {
    maxSge = std::min(maxSge, 2u);
    maxQpWr = std::min(maxQpWr, 32767u);
  }

  if (config.enableNotification && maxQpWr < config.notifPerQp) {
    MORI_IO_ERROR(
        "Device max_qp_wr={} is less than notifPerQp={}; notification requires at least "
        "notifPerQp RQ slots. Either reduce notifPerQp or disable notification.",
        maxQpWr, config.notifPerQp);
    throw std::runtime_error("Device RQ capacity insufficient for configured notifPerQp");
  }

  uint32_t desiredSendWr = config.maxSendWr > 0 ? static_cast<uint32_t>(config.maxSendWr) : 8192u;
  uint32_t desiredRecvWr = config.enableNotification ? config.notifPerQp : 0u;
  uint32_t desiredCqe = config.maxCqeNum > 0 ? static_cast<uint32_t>(config.maxCqeNum) : 16384u;
  std::optional<uint32_t> desiredMsgSge =
      config.maxMsgSge > 0 ? std::optional<uint32_t>(static_cast<uint32_t>(config.maxMsgSge))
                           : std::nullopt;

  env::Override("MORI_IO_QP_MAX_SEND_WR", desiredSendWr, mori::env::detail::ParsePositiveU32);
  env::Override("MORI_IO_QP_MAX_RECV_WR", desiredRecvWr, mori::env::detail::ParsePositiveU32);
  env::Override("MORI_IO_QP_MAX_CQE", desiredCqe, mori::env::detail::ParsePositiveU32);
  env::Override("MORI_IO_QP_MAX_MSG_SGE", desiredMsgSge, mori::env::detail::ParsePositiveU32);
  // Alias for convenience: keep both MORI_IO_QP_MAX_MSG_SGE and MORI_IO_QP_MAX_SGE.
  env::Override("MORI_IO_QP_MAX_SGE", desiredMsgSge, mori::env::detail::ParsePositiveU32);

  if (config.enableNotification && desiredRecvWr < config.notifPerQp) {
    MORI_IO_WARN("MORI_IO_QP_MAX_RECV_WR={} is less than notifPerQp={}; clamping to notifPerQp",
                 desiredRecvWr, config.notifPerQp);
    desiredRecvWr = config.notifPerQp;
  }

  epConfig.maxMsgsNum = std::min(desiredSendWr, maxQpWr);
  // RQ must fit NotifManager's pre-posted recv WQEs (config.notifPerQp) when notification is
  // enabled. MORI_IO_QP_MAX_RECV_WR can raise this baseline, but not lower it.
  epConfig.maxRecvWr = desiredRecvWr > 0 ? std::min(desiredRecvWr, maxQpWr) : 0;
  epConfig.maxCqeNum = std::min(desiredCqe, maxCqe);
  uint32_t minRequiredCqe = epConfig.maxMsgsNum + epConfig.maxRecvWr;
  if (epConfig.maxCqeNum < minRequiredCqe) {
    uint32_t newCqeNum = std::min(minRequiredCqe, maxCqe);
    MORI_IO_WARN(
        "maxCqeNum ({}) is smaller than SQ+RQ depth ({}+{}={}); increasing maxCqeNum to {}",
        epConfig.maxCqeNum, epConfig.maxMsgsNum, epConfig.maxRecvWr, minRequiredCqe, newCqeNum);
    epConfig.maxCqeNum = newCqeNum;
  }
  if (desiredMsgSge.has_value()) {
    if (*desiredMsgSge > maxSge) {
      MORI_IO_WARN("maxMsgSge={} is greater than max_sge={}; clamping to max_sge", *desiredMsgSge,
                   maxSge);
      *desiredMsgSge = maxSge;
    }
    epConfig.maxMsgSge = *desiredMsgSge;
  } else {
    epConfig.maxMsgSge = std::min(maxSge, is_ionic ? 2u : 4u);
  }

  // Inline capacity for the small notification SEND (NotifMessage). Providers such as
  // bnxt_re reject IBV_SEND_INLINE with ENOMEM unless the QP was created with enough
  // max_inline_data, so request a small but sufficient amount here.
  uint32_t desiredInline = config.enableNotification ? 64u : 0u;
  env::Override("MORI_IO_QP_MAX_INLINE_DATA", desiredInline, mori::env::detail::ParsePositiveU32);
  epConfig.maxInlineData = desiredInline;

  return epConfig;
}

application::RdmaEndpoint RdmaManager::CreateEndpoint(int devId) {
  std::unique_lock<std::shared_mutex> lock(mu);

  application::RdmaDeviceContext* devCtx = GetOrCreateDeviceContext(devId);

  application::RdmaEndpoint rdmaEp = devCtx->CreateRdmaEndpoint(GetRdmaEndpointConfig(devId));
  numQps_.fetch_add(1, std::memory_order_relaxed);
  // A newly allocated CQ/QP may reuse an address from a retired endpoint.
  Verbs().ForgetAsyncEndpoint(devCtx->GetIbvContext(), rdmaEp.handle.qpn, rdmaEp.ibvHandle.cq);
  if (config.pollCqMode == PollCqMode::EVENT)
    SYSCALL_RETURN_ZERO(ibv_req_notify_cq(rdmaEp.ibvHandle.cq, 0));
  return rdmaEp;
}

std::unique_lock<std::mutex> RdmaManager::HoldAsyncEvents() {
  if (!asyncEventMonitor_) return {};
  return asyncEventMonitor_->HoldEvents();
}

bool RdmaManager::DestroyEndpointNoThrow(int devId, const application::RdmaEndpoint& ep,
                                         bool releaseFailures) noexcept {
  try {
    std::unique_lock<std::mutex> events = HoldAsyncEvents();
    std::unique_lock<std::shared_mutex> lock(mu);
    if (devId < 0 || devId >= static_cast<int>(deviceCtxs.size()) || deviceCtxs[devId] == nullptr) {
      MORI_IO_WARN("DestroyEndpointNoThrow: invalid devId={} for qpn={}", devId, ep.handle.qpn);
      return false;
    }
    const bool destroyed = deviceCtxs[devId]->DestroyRdmaEndpointNoThrow(ep);
    // Drop it only once gone, so the number cannot be reused under a stale owner.
    if (destroyed) {
      numQps_.fetch_sub(1, std::memory_order_relaxed);
      Verbs().ForgetAsyncEndpoint(availDevices[devId].first->GetIbvContext(), ep.handle.qpn,
                                  ep.ibvHandle.cq);
      const PeerFailureTracker::QpKey key{DeviceName(devId), ep.handle.qpn};
      if (releaseFailures) {
        peerFailures_.ReleaseQp(key);
      } else {
        peerFailures_.ForgetQp(key);
      }
    }
    return destroyed;
  } catch (const std::exception& e) {
    MORI_IO_ERROR("DestroyEndpointNoThrow caught exception for devId={} qpn={}: {}", devId,
                  ep.handle.qpn, e.what());
  } catch (...) {
    MORI_IO_ERROR("DestroyEndpointNoThrow caught unknown exception for devId={} qpn={}", devId,
                  ep.handle.qpn);
  }
  return false;
}

EndpointId RdmaManager::ConnectEndpoint(EngineKey remoteKey, int devId,
                                        application::RdmaEndpoint local, int rdevId,
                                        application::RdmaEndpointHandle remote, TopoKeyPair topoKey,
                                        int weight, const RemoteNic& remoteNic) {
  // Looked up before the manager's lock is taken: the metrics table has its own.
  NicFlowCounters* nicStats = nullptr;
  if (internal::IoMetrics* metrics = internal::IoMetrics::Get()) {
    NicFlowIdentity id;
    id.ibdev = DeviceName(devId);
    id.netdev = DeviceNetdev(devId);
    id.remoteHost = metrics->HostLabel(remoteNic.hostname);
    // An older peer does not say which device it used; its index is all we have.
    id.remoteIbdev = remoteNic.ibdev.empty() ? "dev" + std::to_string(rdevId) : remoteNic.ibdev;
    id.remoteNetdev = remoteNic.netdev;
    nicStats = metrics->NicFlow(id);
  }

  std::unique_lock<std::shared_mutex> lock(mu);

  // Checked under the same lock FenceRemoteEngine takes, so a handshake already in
  // flight cannot slip an endpoint in behind the fence.
  if (fencedPeers_.count(remoteKey) != 0) {
    throw PeerIsFencedError("engine " + remoteKey +
                            " is fenced; connections are refused until it is unfenced");
  }

  // Before the transition below, which can itself raise a fatal event.
  peerFailures_.RegisterQp(
      PeerFailureTracker::QpKey{availDevices[devId].first->Name(), local.handle.qpn}, remoteKey,
      local.handle.portId, local.ibvHandle.cq);

  deviceCtxs[devId]->ConnectEndpoint(local.handle, remote);
  RemoteEngineMeta& meta = remotes[remoteKey];
  auto epConfig = GetRdmaEndpointConfig(devId);
  // Admission stops short of the send queue's size; completion markers use the rest.
  const int sqSize = static_cast<int>(epConfig.maxMsgsNum);
  const int markerSlots = sqSize > 2 * kCompletionMarkerSlots ? kCompletionMarkerSlots : 0;
  EpPair ep{weight,
            devId,
            rdevId,
            remoteKey,
            local,
            remote,
            std::make_shared<std::atomic<int>>(0),
            sqSize - markerSlots,
            std::make_shared<std::atomic<bool>>(false),
            std::make_shared<SubmissionLedger>(config.notifPerQp),
            std::make_shared<SqAdmissionEvent>()};
  ep.markerSlots = markerSlots;
  ep.nicStats = nicStats;
  meta.rTable[topoKey].push_back(ep);

  EndpointId id = nextEndpointId_.fetch_add(1);
  auto rt = std::make_shared<EndpointRuntime>(id, ep);
  endpointsById_[id] = rt;
  endpointsEpoch_.fetch_add(1, std::memory_order_release);
  return id;
}

std::string RdmaManager::DeviceName(int devId) const {
  if (devId < 0 || devId >= static_cast<int>(availDevices.size())) return {};
  return availDevices[devId].first->Name();
}

std::string RdmaManager::DeviceNetdev(int devId) const {
  if (devId < 0 || devId >= static_cast<int>(availNetdevs_.size())) return {};
  return availNetdevs_[devId];
}

size_t RdmaManager::DropPeerFailures(const EngineKey& remote) {
  // An async event the monitor already took is reported before the purge, not behind it.
  std::unique_lock<std::mutex> events = HoldAsyncEvents();
  return peerFailures_.DropPending(remote);
}

bool RdmaManager::PopPeerFailure(PeerFailureEvent* out) { return peerFailures_.Pop(out); }

bool RdmaManager::IsQpAlive(int devId, uint32_t qpNum) const {
  return peerFailures_.IsQpAlive(PeerFailureTracker::QpKey{DeviceName(devId), qpNum});
}

bool RdmaManager::NeedsQpReplacement(int devId, uint32_t qpNum) const {
  return peerFailures_.NeedsQpReplacement(PeerFailureTracker::QpKey{DeviceName(devId), qpNum});
}

bool RdmaManager::RejectIfPortDown(const EpPairVec& eps, TransferStatus* status) {
  for (const auto& ep : eps) {
    if (!portDown_[ep.ldevId].load(std::memory_order_relaxed)) continue;
    portRejected_[ep.ldevId].fetch_add(1, std::memory_order_relaxed);
    // Reuse the engine's existing log deduplication. The port transition was
    // already logged once; do not emit an ERROR for every rejected transfer.
    auto meta = std::make_shared<CqCallbackMeta>(status, 0, 0);
    internal::PublishCurrentIoCallDiagnostics(meta);
    meta->diagnostics.MarkRootCause();
    meta->diagnostics.TryMarkLogged(internal::IoFailureKind::RootCause);
    const auto& [device, port] = availDevices[ep.ldevId];
    status->Update(
        StatusCode::ERR_RDMA_OP,
        "local port " + device->Name() + ":" + std::to_string(port) +
            " is down (IBV_EVENT_PORT_ERR); rejecting new submissions until it is ACTIVE again");
    return true;
  }
  return false;
}

void RdmaManager::RecordPeerUnreachable(const EpPair& ep, const char* statusText) {
  PeerFailureReport report;
  report.scope = FailureScope::kQp;
  report.event.reason = PeerFailureReason::PEER_UNREACHABLE;
  report.event.remoteEngineKey = ep.remoteEngineKey;
  report.event.qpNum = ep.local.handle.qpn;
  report.event.portNum = ep.local.handle.portId;
  report.event.deviceName = DeviceName(ep.ldevId);
  report.event.detail = std::string("completion status ") +
                        (statusText != nullptr ? statusText : "unknown") +
                        ": peer did not acknowledge within the transport retry budget";
  peerFailures_.Report(report);
}

void RdmaManager::RecordQpFailed(const EpPair& ep) {
  peerFailures_.MarkQpFailed(PeerFailureTracker::QpKey{DeviceName(ep.ldevId), ep.local.handle.qpn});
}

std::shared_ptr<EndpointRuntime> RdmaManager::GetEndpointRuntime(EndpointId id) {
  std::shared_lock<std::shared_mutex> lock(mu);
  auto it = endpointsById_.find(id);
  if (it == endpointsById_.end()) return nullptr;
  return it->second;
}

application::RdmaDeviceContext* RdmaManager::GetRdmaDeviceContext(int devId) {
  std::shared_lock<std::shared_mutex> lock(mu);
  return deviceCtxs[devId];
}

bool EndpointAffectedByAsyncEvent(const QpErrorEvent& event, const EpPair& ep) {
  const auto& handle = ep.local.ibvHandle;
  if (handle.qp == nullptr) return false;
  switch (event.scope) {
    case QpErrorEvent::Scope::kQueuePair:
      // qp_num is only unique within one device, and a node with several NICs
      // hands out the same number on each of them. Without the context check a
      // QP_FATAL on one NIC would fail transfers on a healthy endpoint of
      // another that happens to share the number.
      return handle.qp->context == event.context && ep.local.handle.qpn == event.qpNum;
    case QpErrorEvent::Scope::kCompletionQueue:
      return handle.cq != nullptr && static_cast<const void*>(handle.cq) == event.cq;
    case QpErrorEvent::Scope::kDevice:
      return handle.qp->context == event.context;
  }
  return false;
}

namespace {

const char* AsyncEventScopeReason(QpErrorEvent::Scope scope) {
  switch (scope) {
    case QpErrorEvent::Scope::kQueuePair:
      return "queue pair entered Error state and must be rebuilt before it can carry traffic again";
    case QpErrorEvent::Scope::kCompletionQueue:
      return "completion queue failed, so no further completion can be reaped for this endpoint";
    case QpErrorEvent::Scope::kDevice:
      return "device reported a fatal error affecting every endpoint on its context";
  }
  return "endpoint is unusable";
}

}  // namespace

int RdmaManager::FailInFlightTransfers(const QpErrorEvent& event) {
  SnapshotVector runtimes;
  SnapshotEndpointRuntimes(runtimes);

  const std::string message = std::string("verbs async event ") + event.eventName + ": " +
                              AsyncEventScopeReason(event.scope);

  int failed = 0;
  int affectedEps = 0;
  for (const auto& rt : runtimes) {
    if (!rt || !rt->ep.ledger) continue;
    if (!EndpointAffectedByAsyncEvent(event, rt->ep)) continue;

    ++affectedEps;
    // Close admission before failing the ledger, not after: the endpoint cannot
    // carry traffic again without being rebuilt, and turning submitters away
    // first keeps the window in which one can still reach the ledger as small as
    // possible. FailAll() closes the ledger outright, which is what actually
    // makes this airtight for a submitter already past the check.
    if (rt->ep.degraded) rt->ep.degraded->store(true, kSqAdmissionOrder);
    failed += rt->ep.ledger->FailAll(StatusCode::ERR_RDMA_OP, message, rt->ep.sqDepth.get());
    NotifySqStateChanged(rt->ep);
  }

  if (affectedEps > 0) {
    MORI_IO_ERROR(
        "async event {}: failed {} in-flight transfer(s) across {} endpoint(s); endpoints marked "
        "degraded and will reject new submissions until rebuilt",
        event.eventName, failed, affectedEps);
  } else if (event.scope == QpErrorEvent::Scope::kQueuePair) {
    MORI_IO_WARN("async event {}: no live endpoint matched (qpn={}); nothing to fail",
                 event.eventName, event.qpNum);
  } else {
    MORI_IO_WARN("async event {}: no live endpoint matched; nothing to fail", event.eventName);
  }
  return failed;
}

bool RdmaManager::RetireEndpointWithFailedCq(const EpPair& ep, int pollResult) {
  // The QP first: callers reuse their buffers once a transfer has failed, and the NIC may
  // still be at work on them.
  if (ModifyQpToError(Verbs(), ep.local.ibvHandle.qp) != 0) return false;
  RecordQpFailed(ep);
  if (ep.degraded) ep.degraded->store(true, kSqAdmissionOrder);
  int failed = 0;
  if (ep.ledger) {
    failed = ep.ledger->FailAll(StatusCode::ERR_RDMA_OP,
                                "the connection's completion queue can no longer be read",
                                ep.sqDepth.get());
  }
  NotifySqStateChanged(ep);
  MORI_IO_ERROR(
      "polling the CQ of qpn={} (peer {}) failed with {}: failed {} in-flight transfer(s); the "
      "next one connects anew",
      ep.local.handle.qpn, ep.remoteEngineKey, pollResult, failed);
  return true;
}

FenceResult RdmaManager::FenceRemoteEngine(const EngineKey& remoteKey, SnapshotVector* released,
                                           CutCause cause) {
  // The caller runs one fence or unfence at a time (RdmaBackend::fenceMu_): a concurrent
  // fence would find the route table already emptied by this one and report the peer cut
  // off before these QPs are.
  // Detach the peer's endpoints under the lock so no new session can pick one up
  // from here on. The verbs calls below run without it: FailAll() can wait for an
  // in-flight post, and neither step needs the table.
  EpPairVec victims;
  bool known = false;
  {
    std::unique_lock<std::shared_mutex> lock(mu);
    fencedPeers_.insert(remoteKey);
    // Retry what an earlier fence of this peer could not cut.
    auto uncut = uncutEndpoints_.find(remoteKey);
    if (uncut != uncutEndpoints_.end()) {
      victims = std::move(uncut->second);
      uncutEndpoints_.erase(uncut);
      known = true;
    }
    auto it = remotes.find(remoteKey);
    if (it != remotes.end()) {
      // An entry stays after its connections are gone, so the peer is still known.
      known = true;
      for (auto& [topo, eps] : it->second.rTable) {
        victims.insert(victims.end(), eps.begin(), eps.end());
      }
      it->second.rTable.clear();
      // Remote keys cached for the fenced incarnation must not outlive it: a peer
      // that comes back may have registered different memory under the same ids.
      it->second.mTable.clear();
    }
    // A memory-region reply still in flight must not refill the cache either.
    ++remoteMemoryEpochs_[remoteKey];
  }

  FenceResult result;
  result.supported = true;
  result.peerKnown = known;

  const bool deregistering = cause == CutCause::kDeregistration;
  const std::string message = "peer " + remoteKey +
                              (deregistering ? " was deregistered" : " was fenced") +
                              "; its connection was shut down";
  EpPairVec stillUncut;
  CutConnections cut;
  // Cut every QP of the peer first. This is the step the caller relies on, so it must not
  // wait behind the bookkeeping below. It also comes before any transfer is failed: all
  // QPs of a transfer lead to this peer, so failing one transfer's work on a cut QP while
  // a sibling QP was still running would let its caller reuse buffers the NIC still uses.
  std::vector<bool> isCut(victims.size(), false);
  for (size_t i = 0; i < victims.size(); ++i) {
    const EpPair& ep = victims[i];
    application::RdmaDeviceContext* devCtx = GetRdmaDeviceContext(ep.ldevId);
    isCut[i] = devCtx != nullptr && devCtx->ModifyEndpointToErrorNoThrow(ep.local);
    if (!isCut[i]) {
      ++result.endpointsFailed;
      stillUncut.push_back(ep);
      MORI_IO_ERROR("{}: could not move qpn={} (peer {}) to Error; peer may still write",
                    deregistering ? "deregister" : "fence", ep.local.handle.qpn, remoteKey);
      // Keep going: fencing the remaining QPs still narrows what the peer can do,
      // and the caller learns from endpointsFailed that the fence is incomplete.
    } else {
      ++result.endpointsFenced;
      cut.localQpns.push_back(ep.local.handle.qpn);
      cut.peerQpns.push_back(ep.remote.qpn);
    }
  }
  for (size_t i = 0; i < victims.size(); ++i) {
    const EpPair& ep = victims[i];
    // A session built concurrently can still hold this QP; marking it failed gets that
    // session replaced. Nothing else would: refused posts and, without notifications, an
    // empty receive queue produce no completion to report the QP.
    RecordQpFailed(ep);

    // Refuse new posts, as after a fatal async event.
    if (ep.degraded) ep.degraded->store(true, kSqAdmissionOrder);
    // On a cut QP, fail whatever was in flight so no waiter hangs on a completion the
    // dead QP will never deliver. A QP still running keeps its transfers: their
    // completions end them, and failing them now would let a caller reuse buffers the
    // NIC is still reading or writing. (A transfer that also has work on such a QP stays
    // in flight only once a status waits for all its QPs, which #907 brings.)
    if (isCut[i] && ep.ledger) {
      result.transfersFailed +=
          ep.ledger->FailAll(StatusCode::ERR_RDMA_OP, message, ep.sqDepth.get());
    }
    NotifySqStateChanged(ep);
  }

  std::unique_lock<std::shared_mutex> lock(mu);
  // Handed to the caller, which destroys them once the peer is unfenced. Until then they
  // stay, so their QP numbers cannot go to new QPs (see RdmaBackend::FencedRelease).
  for (const auto& [id, rt] : endpointsById_) {
    if (released == nullptr) break;
    for (size_t i = 0; i < victims.size(); ++i) {
      if (isCut[i] && victims[i].ldevId == rt->ep.ldevId &&
          victims[i].local.handle.qpn == rt->ep.local.handle.qpn) {
        released->push_back(rt);
        break;
      }
    }
  }
  CutConnections& allCut = cutConnections_[remoteKey];
  allCut.localQpns.insert(allCut.localQpns.end(), cut.localQpns.begin(), cut.localQpns.end());
  allCut.peerQpns.insert(allCut.peerQpns.end(), cut.peerQpns.begin(), cut.peerQpns.end());
  if (result.endpointsFailed > 0) {
    result.message = std::to_string(result.endpointsFailed) + " of " +
                     std::to_string(victims.size()) + " endpoint(s) of peer " + remoteKey +
                     (deregistering ? " could not be cut" : " could not be fenced");
    EpPairVec& uncut = uncutEndpoints_[remoteKey];
    uncut.insert(uncut.end(), stillUncut.begin(), stillUncut.end());
  }
  return result;
}

bool RdmaManager::IsPeerFenced(const EngineKey& remoteKey) const {
  std::shared_lock<std::shared_mutex> lock(mu);
  return fencedPeers_.count(remoteKey) != 0;
}

bool RdmaManager::UnfenceRemoteEngine(const EngineKey& remoteKey, CutConnections* cut) {
  std::unique_lock<std::shared_mutex> lock(mu);
  // uncutEndpoints_ stays: the peer can still write through those QPs, so the next
  // fence must try them again.
  auto it = cutConnections_.find(remoteKey);
  if (it != cutConnections_.end()) {
    if (cut != nullptr) *cut = std::move(it->second);
    cutConnections_.erase(it);
  }
  return fencedPeers_.erase(remoteKey) != 0;
}

int RdmaManager::RetireEndpointsCutByPeer(const EngineKey& remoteKey, const CutConnections& cut) {
  if (cut.localQpns.size() != cut.peerQpns.size()) return 0;
  EpPairVec retired;
  {
    std::shared_lock<std::shared_mutex> lock(mu);
    auto it = remotes.find(remoteKey);
    if (it == remotes.end()) return 0;
    for (const auto& [topo, eps] : it->second.rTable) {
      for (const auto& ep : eps) {
        // QP numbers are unique per device only; matching both ends rules out a QP of
        // another device that happens to share ours.
        for (size_t i = 0; i < cut.localQpns.size(); ++i) {
          if (ep.local.handle.qpn == cut.localQpns[i] && ep.remote.qpn == cut.peerQpns[i]) {
            retired.push_back(ep);
            break;
          }
        }
      }
    }
  }
  for (const auto& ep : retired) RecordQpFailed(ep);
  return static_cast<int>(retired.size());
}

bool RdmaManager::HasIonicDevice() const {
  for (const auto& [device, portId] : availDevices) {
    const ibv_device_attr_ex* attr = device->GetDeviceAttr();
    if (attr && attr->orig_attr.vendor_id ==
                    static_cast<uint32_t>(application::RdmaDeviceVendorId::Pensando)) {
      return true;
    }
  }
  return false;
}

void RdmaManager::SnapshotEndpointRuntimes(SnapshotVector& result) {
  std::shared_lock<std::shared_mutex> lock(mu);
  result.resize(endpointsById_.size());
  size_t i = 0;
  for (const auto& [_, rt] : endpointsById_) {
    result[i++] = rt;
  }
}

application::RdmaDeviceContext* RdmaManager::GetOrCreateDeviceContext(int devId) {
  assert(devId < deviceCtxs.size());
  application::RdmaDeviceContext* devCtx = deviceCtxs[devId];
  if (devCtx == nullptr) {
    devCtx = availDevices[devId].first->CreateRdmaDeviceContext();
    deviceCtxs[devId] = devCtx;
  }
  return devCtx;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                      Notification Manager                                      */
/* ---------------------------------------------------------------------------------------------- */
NotifManager::NotifManager(RdmaManager* rdmaMgr, const RdmaBackendConfig& cfg)
    : rdma(rdmaMgr), config(cfg) {}

NotifManager::~NotifManager() { Shutdown(); }

void NotifManager::RegisterEndpoint(const std::shared_ptr<EndpointRuntime>& rt) {
  std::lock_guard<std::mutex> lock(mu);
  // An unfence can take the endpoint out between its connect and this call: then it is
  // gone from RdmaManager, or about to be unregistered under this lock, and must not be
  // registered again.
  if (rt == nullptr || rdma->GetEndpointRuntime(rt->id) == nullptr) return;

  if (config.pollCqMode == PollCqMode::EVENT) {
    epoll_event ev;
    ev.events = EPOLLIN;
    ev.data.u64 = rt->id;
    assert(rt->ep.local.ibvHandle.compCh);
    SYSCALL_RETURN_ZERO(epoll_ctl(epfd, EPOLL_CTL_ADD, rt->ep.local.ibvHandle.compCh->fd, &ev));
  }

  // Skip notification setup if disabled
  if (!config.enableNotification) {
    registeredRuntimes_[rt->id] = rt;
    return;
  }

  if (notifCtxById_.find(rt->id) != notifCtxById_.end()) return;

  registeredRuntimes_[rt->id] = rt;

  void* buf;
  SYSCALL_RETURN_ZERO(
      posix_memalign(reinterpret_cast<void**>(&buf), PAGESIZE,
                     static_cast<size_t>(config.notifPerQp) * sizeof(NotifMessage)));
  application::RdmaMemoryRegion mr =
      rdma->RegisterLocalBuffer(rt->ep.ldevId, buf, config.notifPerQp * sizeof(NotifMessage));

  auto notifIt = notifCtxById_.insert({rt->id, {mr, buf}}).first;
  // Publish the (rehash-stable, node-based map) context pointer so the poll loop
  // can read it locklessly. release pairs with the acquire load in ProcessOneCqe.
  rt->notifCtx.store(&notifIt->second, std::memory_order_release);

  struct ibv_qp* qp = rt->ep.local.ibvHandle.qp;
  assert(qp);

  for (uint64_t i = 0; i < config.notifPerQp; i++) {
    struct ibv_sge sge{};
    sge.addr = mr.addr + i * sizeof(NotifMessage);
    sge.length = sizeof(NotifMessage);
    sge.lkey = mr.lkey;

    struct ibv_recv_wr wr{};
    wr.wr_id = i;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    struct ibv_recv_wr* bad = nullptr;
    SYSCALL_RETURN_ZERO(Verbs().PostRecv(qp, &wr, &bad));
  }
}

NotifManager::FlushDrainStats NotifManager::ProcessOneCqe(
    const std::shared_ptr<EndpointRuntime>& rt) {
  const EpPair& ep = rt->ep;
  ibv_cq* cq = ep.local.ibvHandle.cq;
  FlushDrainStats flushDrain;
  if (rt->cqFailed) return flushDrain;

  // Resolve notif context locklessly: it is published once at registration and
  // the containing map is node-based, so the cached pointer stays valid. acquire
  // pairs with the release store in RegisterEndpoint.
  QpNotifContext* notifCtxPtr =
      config.enableNotification
          ? static_cast<QpNotifContext*>(rt->notifCtx.load(std::memory_order_acquire))
          : nullptr;

  const int batchSize = 32;
  struct ibv_wc wc[batchSize];
  int n = 0;

  while ((n = Verbs().PollCq(cq, batchSize, wc)) > 0) {
    for (int i = 0; i < n; ++i) {
      if (wc[i].status != IBV_WC_SUCCESS) {
        const bool isFlush = (wc[i].status == IBV_WC_WR_FLUSH_ERR);
        const CqeFailureOrigin failureOrigin =
            ClassifyCqeFailureOrigin(wc[i].wr_id, config.notifPerQp);
        const CqeFailureAdvice failureAdvice =
            isFlush ? CqeFailureAdvice{ibv_wc_status_str(wc[i].status), {}}
                    : DescribeCqeFailure(wc[i].status, failureOrigin, config);

        if (isFlush) {
          flushDrain.Record(wc[i].qp_num);
          MORI_IO_DEBUG("ProcessOneCqe: flush error #{}: wr_id={} qp_num={}", flushDrain.count,
                        wc[i].wr_id, wc[i].qp_num);
        } else {
          // Non-flush error: this is the root cause — always log at ERROR.
          if (failureAdvice.HasHint()) {
            MORI_IO_ERROR(
                "ProcessOneCqe: [ROOT CAUSE] CQE error: wr_id={} status={}({}) qp_num={} "
                "vendor_err={} hint={}",
                wc[i].wr_id, static_cast<uint32_t>(wc[i].status), failureAdvice.statusText,
                wc[i].qp_num, wc[i].vendor_err, failureAdvice.hint);
          } else {
            MORI_IO_ERROR(
                "ProcessOneCqe: [ROOT CAUSE] CQE error: wr_id={} status={}({}) qp_num={} "
                "vendor_err={}",
                wc[i].wr_id, static_cast<uint32_t>(wc[i].status), failureAdvice.statusText,
                wc[i].qp_num, wc[i].vendor_err);
          }

          // Retries exhausted: the one status that is about the peer, not us.
          if (wc[i].status == IBV_WC_RETRY_EXC_ERR && rdma != nullptr) {
            rdma->RecordPeerUnreachable(ep, failureAdvice.statusText);
          }
        }
        // Any error completion, a flush included, means the QP is in the error
        // state, so later sessions must not use it. Recorded before the status
        // below: a caller that sees the failure and retries gets a new QP.
        if (wc[i].status != IBV_WC_RETRY_EXC_ERR && rdma != nullptr) {
          rdma->RecordQpFailed(ep);
        }

        int mergedBatchSize = 0;
        auto meta = ep.ledger
                        ? ep.ledger->ReleaseByCqe(wc[i].wr_id, ep.sqDepth.get(), &mergedBatchSize)
                        : nullptr;
        // ADDITIVE (MORI_ROCTX_TRANSFER=1): stop the post-to-completion range for this
        // signaled WR on a FAILED/flush CQE (no-op if none was started for it).
        mori::io::MoriRoctxTransferStop(ep.ledger ? ep.ledger.get() : nullptr, wc[i].wr_id);
        if (meta) {
          if (isFlush) {
            meta->diagnostics.MarkFlushCascade();
          } else {
            meta->diagnostics.MarkRootCause();
          }
          LogAsyncTransferFailureIfNeeded(&meta->diagnostics,
                                          static_cast<uint32_t>(StatusCode::ERR_RDMA_OP),
                                          failureAdvice.ComposeStatusMessage());
          // The transfer fails, but reports only once its WRs on other QPs are done too.
          meta->Account(mergedBatchSize, StatusCode::ERR_RDMA_OP,
                        failureAdvice.ComposeStatusMessage(), /*rootCause=*/!isFlush);
          // A closed ledger means a fatal async event already retired this
          // endpoint, so its degraded flag is terminal rather than the
          // partial-post kind this path recovers from.
          if (ep.degraded && ep.degraded->load(kSqAdmissionOrder) && ep.ledger &&
              !ep.ledger->Closed()) {
            const int orphanedReleased = ep.ledger->ReleaseOrphanedByRecovery(ep.sqDepth.get());
            ep.degraded->store(false, kSqAdmissionOrder);
            MORI_IO_WARN(
                "ProcessOneCqe: recovered degraded EP eid={} qpn={} by releasing {} orphaned WRs",
                rt->id, ep.local.handle.qpn, orphanedReleased);
          }
          NotifySqStateChanged(ep);
        } else if (IsNotifSendWrId(wc[i].wr_id)) {
          if (ep.sqDepth) {
            ep.sqDepth->fetch_sub(1, kSqAdmissionOrder);
            NotifySqStateChanged(ep);
          }
          if (!isFlush) {
            MORI_IO_WARN(
                "ProcessOneCqe: failed notification SEND CQE, transfer_id={}, released 1 sqDepth",
                ExtractTransferIdFromWrId(wc[i].wr_id));
          }
        } else if (wc[i].wr_id < config.notifPerQp) {
          if (!isFlush) {
            MORI_IO_WARN("ProcessOneCqe: failed notification RECV CQE, wr_id={} (recv_idx)",
                         wc[i].wr_id);
          }
        } else {
          if (!isFlush) {
            MORI_IO_WARN(
                "ProcessOneCqe: failed CQE wr_id={} in ledger range but no record found, "
                "sqDepth may be stale",
                wc[i].wr_id);
          }
        }
        continue;
      }

      if (wc[i].opcode == IBV_WC_RECV) {
        // Skip RECV processing if notification is disabled
        if (!config.enableNotification) {
          MORI_IO_WARN("Received unexpected RECV completion when notification is disabled");
          continue;
        }

        std::lock_guard<std::mutex> lock(mu);

        assert(notifCtxPtr != nullptr);
        QpNotifContext& ctx = *notifCtxPtr;

        // FIXME: this notif mechenism has bug when notif index is wrapped around
        uint64_t idx = wc[i].wr_id;
        NotifMessage msg = reinterpret_cast<NotifMessage*>(ctx.mr.addr)[idx];
        assert(msg.totalNum > 0);

        EngineKey ekey = ep.remoteEngineKey;
        // The fence gave up on this peer's transfers, and its QPs are not used again, so
        // the receive is neither counted nor replenished. Checked under `mu`, so a count
        // taken before the fence is the one ForgetNotifications erases.
        if (rdma->IsPeerFenced(ekey)) continue;
        if (notifPool[ekey].find(msg.id) == notifPool[ekey].end()) {
          notifPool[ekey][msg.id] = msg.totalNum;
        }
        notifPool[ekey][msg.id] -= 1;
        MORI_IO_TRACE(
            "NotifManager receive notif message from engine {} id {} qp {} total num {} cur num {}",
            ekey.c_str(), msg.id, msg.qpIndex, msg.totalNum, notifPool[ekey][msg.id]);
        // replenish recv wr
        struct ibv_sge sge{};
        sge.addr = ctx.mr.addr + idx * sizeof(NotifMessage);
        sge.length = sizeof(NotifMessage);
        sge.lkey = ctx.mr.lkey;

        struct ibv_recv_wr wr{};
        wr.wr_id = idx;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        struct ibv_recv_wr* bad = nullptr;
        SYSCALL_RETURN_ZERO(Verbs().PostRecv(ep.local.ibvHandle.qp, &wr, &bad));
      } else if (wc[i].opcode == IBV_WC_SEND) {
        if (!IsNotifSendWrId(wc[i].wr_id)) {
          MORI_IO_WARN(
              "ProcessOneCqe: unexpected SEND completion with non-notification wr_id {}; "
              "releasing 1 sqDepth under current SEND invariant",
              wc[i].wr_id);
        }
        if (ep.sqDepth) {
          ep.sqDepth->fetch_sub(1, kSqAdmissionOrder);
          NotifySqStateChanged(ep);
        }
      } else {
        // Batch path: wr_id carries a recordId from the SubmissionLedger.
        uint64_t recordId = wc[i].wr_id;
        int mergedBatchSize = 0;
        auto meta = ep.ledger
                        ? ep.ledger->ReleaseByCqe(recordId, ep.sqDepth.get(), &mergedBatchSize)
                        : nullptr;
        // ADDITIVE (MORI_ROCTX_TRANSFER=1): stop the post-to-completion range after
        // processing the signaled WR's successful CQE.
        mori::io::MoriRoctxTransferStop(ep.ledger ? ep.ledger.get() : nullptr, recordId);
        if (meta) {
          NotifySqStateChanged(ep);
          MORI_IO_TRACE("ProcessOneCqe: batch CQE for task {} total={} finished={} cur={}",
                        meta->id, meta->totalBatchSize, meta->finishedBatchSize.load(),
                        mergedBatchSize);
          meta->Account(mergedBatchSize, StatusCode::SUCCESS, ibv_wc_status_str(wc[i].status));
        } else {
          MORI_IO_WARN(
              "ProcessOneCqe: no ledger record for wr_id {} (recordId {}); sqDepth may be stale",
              wc[i].wr_id, recordId);
        }
      }
    }
  }

  // libionic does this when it meets a completion it cannot place ("wqe is not posted"): it
  // stays at that one, so every later poll fails too, and prints a line each time.
  if (n < 0 && rdma != nullptr) rt->cqFailed = rdma->RetireEndpointWithFailedCq(ep, n);

  if (!flushDrain.Empty()) {
    MORI_IO_DEBUG("ProcessOneCqe: drain — {} flush errors on eid={} qp_num={}", flushDrain.count,
                  rt->id, flushDrain.firstQpNum);
  }
  return flushDrain;
}

void NotifManager::EmitFlushSummaryIfNeeded(const FlushRoundStats& roundStats) {
  if (roundStats.Empty()) {
    flushSummaryStreak_ = 0;
    return;
  }

  flushSummaryStreak_++;
  const bool shouldLog =
      (flushSummaryStreak_ == 1) ||
      (flushSummaryStreak_ < 64 && (flushSummaryStreak_ & (flushSummaryStreak_ - 1)) == 0) ||
      (flushSummaryStreak_ % 1000 == 0);

  if (shouldLog) {
    if (flushSummaryStreak_ == 1) {
      MORI_IO_ERROR(
          "CQ poll round summary: {} flush errors across {} endpoint(s); "
          "representative eid={} qp_num={}. "
          "Flush errors are cascaded from QP(s) entering Error State. "
          "Check: (1) peer process alive, (2) PFC / network congestion, "
          "(3) ibv_devinfo / dmesg for HW errors",
          roundStats.total, roundStats.endpointCount, roundStats.sampleEndpointId,
          roundStats.sampleQpNum);
    } else {
      MORI_IO_WARN(
          "CQ poll round summary: {} flush errors across {} endpoint(s); "
          "representative eid={} qp_num={}; in "
          "consecutive flush round #{} (rate-limited). "
          "Flush errors are cascaded from QP(s) entering Error State. "
          "Check: (1) peer process alive, (2) PFC / network congestion, "
          "(3) ibv_devinfo / dmesg for HW errors",
          roundStats.total, roundStats.endpointCount, roundStats.sampleEndpointId,
          roundStats.sampleQpNum, flushSummaryStreak_);
    }
  }
}

void NotifManager::MainLoop() {
  if (config.pollCqMode == PollCqMode::EVENT) {
    constexpr int maxEvents = 128;
    epoll_event events[maxEvents];
    while (running.load()) {
      FlushRoundStats roundStats;
      bool handledCqEvent = false;
      int nfds = epoll_wait(epfd, events, maxEvents, 0 /*ms*/);
      for (int i = 0; i < nfds; ++i) {
        EndpointId eid = events[i].data.u64;

        std::shared_ptr<EndpointRuntime> rt;
        {
          std::lock_guard<std::mutex> lock(mu);
          auto it = registeredRuntimes_.find(eid);
          if (it == registeredRuntimes_.end()) continue;
          rt = it->second;
        }

        struct ibv_comp_channel* ch = rt->ep.local.ibvHandle.compCh;

        struct ibv_cq* cq = nullptr;
        void* evCtx = nullptr;
        if (Verbs().GetCqEvent(ch, &cq, &evCtx)) continue;
        ibv_ack_cq_events(cq, 1);
        ibv_req_notify_cq(cq, 0);

        handledCqEvent = true;
        roundStats.Merge(rt->id, ProcessOneCqe(rt));
      }
      if (handledCqEvent) {
        EmitFlushSummaryIfNeeded(roundStats);
      }
    }
  } else {
    // The endpoint set is effectively append-only and changes rarely, but this
    // is a tight busy-poll loop. Rebuilding the snapshot every iteration would
    // take a shared_lock and heap-allocate on every spin (a large fraction of
    // this thread's CPU). Instead cache it and only rebuild when the epoch moves.
    RdmaManager::SnapshotVector snapshot;
    uint64_t snapshotEpoch = rdma->EndpointsEpoch() - 1;
    while (running.load()) {
      uint64_t curEpoch = rdma->EndpointsEpoch();
      if (curEpoch != snapshotEpoch) {
        rdma->SnapshotEndpointRuntimes(snapshot);
        snapshotEpoch = curEpoch;
      }
      if (snapshot.empty()) {
        EmitFlushSummaryIfNeeded(FlushRoundStats{});
        std::this_thread::yield();
        continue;
      }
      FlushRoundStats roundStats;
      for (auto& rt : snapshot) {
        roundStats.Merge(rt->id, ProcessOneCqe(rt));
      }
      EmitFlushSummaryIfNeeded(roundStats);
    }
  }
}

bool NotifManager::PopInboundTransferStatus(const EngineKey& remote, TransferUniqueId id,
                                            TransferStatus* status) {
  std::lock_guard<std::mutex> lock(mu);
  if (notifPool[remote].find(id) != notifPool[remote].end()) {
    if (notifPool[remote][id] == 0) {
      status->SetCode(StatusCode::SUCCESS);
      return true;
    }
  }
  return false;
}

void NotifManager::UnregisterEndpoint(const EndpointRuntime& rt) {
  std::lock_guard<std::mutex> lock(mu);
  registeredRuntimes_.erase(rt.id);
  if (config.pollCqMode == PollCqMode::EVENT && rt.ep.local.ibvHandle.compCh != nullptr) {
    epoll_ctl(epfd, EPOLL_CTL_DEL, rt.ep.local.ibvHandle.compCh->fd, nullptr);
  }
}

void NotifManager::ReleaseEndpoint(const EndpointRuntime& rt) {
  // Under `mu`, as RegisterEndpoint registers these buffers.
  std::lock_guard<std::mutex> lock(mu);
  auto it = notifCtxById_.find(rt.id);
  if (it == notifCtxById_.end()) return;
  rdma->DeregisterLocalBuffer(rt.ep.ldevId, it->second.buf);
  free(it->second.buf);
  notifCtxById_.erase(it);
}

void NotifManager::ForgetNotifications(const EngineKey& remote) {
  std::lock_guard<std::mutex> lock(mu);
  notifPool.erase(remote);
}

void NotifManager::Start() {
  if (running.load()) return;
  if (config.pollCqMode == PollCqMode::EVENT) {
    epfd = epoll_create1(EPOLL_CLOEXEC);
    assert(epfd >= 0);
  }
  running.store(true);
  thd = std::thread([this] { MainLoop(); });
}

void NotifManager::Shutdown() {
  running.store(false);
  if (config.pollCqMode == PollCqMode::EVENT) {
    epfd = close(epfd);
  }
  if (thd.joinable()) thd.join();
}

/* ----------------------------------------------------------------------------------------------
 */
/*                                      Control Plane Server */
/* ----------------------------------------------------------------------------------------------
 */
ControlPlaneServer::ControlPlaneServer(const std::string& k, const std::string& host, int port,
                                       const RdmaBackendConfig& cfg, RdmaManager* rdmaMgr,
                                       NotifManager* notifMgr)
    : myEngKey(k), config(cfg) {
  ctx.reset(new application::TCPContext(host, port));
  rdma = rdmaMgr;
  notif = notifMgr;
}

ControlPlaneServer::~ControlPlaneServer() { Shutdown(); }

void ControlPlaneServer::RegisterRemoteEngine(const EngineDesc& rdesc) {
  std::lock_guard<std::mutex> lock(mu);
  engines[rdesc.key] = rdesc;
}

std::optional<EngineDesc> ControlPlaneServer::DeregisterRemoteEngine(const EngineDesc& rdesc) {
  std::lock_guard<std::mutex> lock(mu);
  auto it = engines.find(rdesc.key);
  if (it == engines.end()) return std::nullopt;
  EngineDesc registered = std::move(it->second);
  engines.erase(it);
  return registered;
}

std::optional<int> ControlPlaneServer::TryGetRemoteEnginePort(const EngineKey& ekey) const {
  std::lock_guard<std::mutex> lock(mu);
  auto it = engines.find(ekey);
  if (it == engines.end()) return std::nullopt;
  return it->second.port;
}

void ControlPlaneServer::BuildRdmaConn(EngineKey ekey, TopoKeyPair topo, int nicRank) {
  // Refuse before the handshake: the peer would otherwise build its half of a
  // connection that this side then has to throw away.
  if (rdma->IsPeerFenced(ekey)) {
    throw PeerIsFencedError("BuildRdmaConn: engine " + ekey +
                            " is fenced; connections are refused until it is unfenced");
  }
  application::TCPEndpointHandle tcph;
  std::string remoteHostname;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto engineIt = engines.find(ekey);
    if (engineIt == engines.end()) {
      throw std::runtime_error("BuildRdmaConn: remote engine " + ekey + " is not registered");
    }
    EngineDesc& rdesc = engineIt->second;
    remoteHostname = rdesc.MetricsHost();
    tcph = ctx->Connect(rdesc.host, rdesc.port);
  }
  TcpEndpointGuard tcpGuard(ctx.get(), tcph);

  int requestedNics = ResolveRequestedNics(config, topo.local, topo.remote);
  auto candidates = rdma->Search(topo.local, requestedNics);
  if (candidates.empty()) {
    throw std::runtime_error("BuildRdmaConn: no matching local RDMA NIC candidate");
  }
  int rank = std::min<int>(nicRank, static_cast<int>(candidates.size()) - 1);
  auto [devId, weight] = candidates[rank];

  application::RdmaEndpoint lep = rdma->CreateEndpoint(devId);
  PendingEndpointGuard pendingEndpoint(rdma, devId, lep);

  Protocol p(tcph);
  p.WriteMessageRegEndpoint({myEngKey, topo, devId, lep.handle, rank, devId,
                             rdma->DeviceName(devId), rdma->DeviceNetdev(devId),
                             mori::metrics::HostId()});
  MessageHeader hdr = p.ReadMessageHeader();
  if (hdr.type == MessageType::Fenced) {
    throw FencedByPeerError("BuildRdmaConn: engine " + ekey +
                            " has fenced this engine and refuses connections until it unfences it");
  }
  ExpectMessage(hdr, MessageType::RegEndpoint, "BuildRdmaConn reply from " + ekey);
  MessageRegEndpoint msg = p.ReadMessageRegEndpoint(hdr.len);

  EndpointId eid = rdma->ConnectEndpoint(ekey, devId, lep, msg.devId, msg.eph, topo, weight,
                                         {remoteHostname, msg.ibdev, msg.netdev});
  pendingEndpoint.Commit();
  auto ert = rdma->GetEndpointRuntime(eid);
  notif->RegisterEndpoint(ert);
  MORI_IO_INFO("Built RdmaConn for engine {} with topo local({},{}) remote({},{})", ekey,
               topo.local.deviceId, topo.local.loc, topo.remote.deviceId, topo.remote.loc);
}

namespace {
// How long a notice of cut connections may wait on its peer. The notice is best effort, and
// only worth having while it beats the peer's own discovery of the cut, its transport retry
// budget (about 2 s at the defaults). A live peer accepts the connection within a round
// trip, so this only bounds the wait on an unreachable one, which holds up the notices
// queued behind it and Shutdown.
constexpr int kCutNoticeTimeoutMs = 500;
}  // namespace

void ControlPlaneServer::NotifyUnfenced(const EngineKey& ekey, const CutConnections& cut) noexcept {
  QueueCutNotice(CutNotice{ekey, cut, {}, 0});
}

void ControlPlaneServer::NotifyDeregistered(const EngineDesc& rdesc,
                                            const CutConnections& cut) noexcept {
  if (cut.localQpns.empty()) return;
  try {
    QueueCutNotice(CutNotice{rdesc.key, cut, rdesc.host, rdesc.port});
  } catch (...) {
  }
}

void ControlPlaneServer::QueueCutNotice(CutNotice notice) noexcept {
  try {
    std::lock_guard<std::mutex> lock(unfencedMu_);
    if (unfencedStop_) return;
    auto it = std::find_if(unfencedPending_.begin(), unfencedPending_.end(), [&](const auto& n) {
      return n.ekey == notice.ekey && n.host == notice.host && n.port == notice.port;
    });
    if (it == unfencedPending_.end()) {
      unfencedPending_.push_back(std::move(notice));
    } else {
      CutConnections& merged = it->cut;
      const CutConnections& cut = notice.cut;
      merged.localQpns.insert(merged.localQpns.end(), cut.localQpns.begin(), cut.localQpns.end());
      merged.peerQpns.insert(merged.peerQpns.end(), cut.peerQpns.begin(), cut.peerQpns.end());
    }
    if (!unfencedThd_.joinable()) unfencedThd_ = std::thread([this] { UnfencedSenderLoop(); });
    unfencedCv_.notify_one();
  } catch (const std::exception& e) {
    // The peer then reconnects once its QP replacement backoff expires, as for a lost notice.
    MORI_IO_WARN("Could not queue the notice of cut connections to engine {}: {}", notice.ekey,
                 e.what());
  }
}

void ControlPlaneServer::UnfencedSenderLoop() {
  std::unique_lock<std::mutex> lock(unfencedMu_);
  while (true) {
    unfencedCv_.wait(lock, [this] { return unfencedStop_ || !unfencedPending_.empty(); });
    if (unfencedStop_) return;
    CutNotice notice = std::move(unfencedPending_.front());
    unfencedPending_.erase(unfencedPending_.begin());
    lock.unlock();
    SendUnfenced(notice);
    lock.lock();
  }
}

void ControlPlaneServer::SendUnfenced(const CutNotice& notice) noexcept {
  const EngineKey& ekey = notice.ekey;
  const CutConnections& cut = notice.cut;
  try {
    std::string host = notice.host;
    int port = notice.port;
    if (host.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      auto it = engines.find(ekey);
      if (it == engines.end()) return;
      host = it->second.host;
      port = it->second.port;
    }
    application::TCPEndpointHandle tcph = ctx->Connect(host, port, kCutNoticeTimeoutMs);
    TcpEndpointGuard tcpGuard(ctx.get(), tcph);
    Protocol(tcph).WriteMessageUnfenced({myEngKey, cut.peerQpns, cut.localQpns});
  } catch (const std::exception& e) {
    MORI_IO_WARN(
        "Could not tell engine {} which of its connections were cut ({}); it reconnects once "
        "its QP replacement backoff expires",
        ekey, e.what());
  } catch (...) {
  }
}

void ControlPlaneServer::RegisterMemory(MemoryDesc& desc) {
  std::lock_guard<std::mutex> lock(memsMu);
  mems[desc.id] = desc;
}

void ControlPlaneServer::DeregisterMemory(const MemoryDesc& desc) {
  std::lock_guard<std::mutex> lock(memsMu);
  mems.erase(desc.id);
}

std::optional<application::RdmaMemoryRegion> ControlPlaneServer::LocalMemoryRegion(
    int devId, MemoryUniqueId id) {
  // Under memsMu: DeregisterMemory erases `mems` before it drops the MR, so an MR registered
  // here is dropped with it.
  std::lock_guard<std::mutex> lock(memsMu);
  auto it = mems.find(id);
  if (it == mems.end()) return std::nullopt;
  auto mr = rdma->GetLocalMemory(devId, id);
  if (!mr.has_value()) mr = rdma->RegisterLocalMemory(devId, it->second);
  return mr;
}

application::RdmaMemoryRegion ControlPlaneServer::AskRemoteMemoryRegion(EngineKey ekey, int rdevId,
                                                                        MemoryUniqueId id) {
  application::TCPEndpointHandle tcph;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto engineIt = engines.find(ekey);
    if (engineIt == engines.end()) {
      throw std::runtime_error("AskRemoteMemoryRegion: remote engine " + ekey +
                               " is not registered");
    }
    EngineDesc& rdesc = engineIt->second;
    tcph = ctx->Connect(rdesc.host, rdesc.port);
  }
  TcpEndpointGuard tcpGuard(ctx.get(), tcph);

  Protocol p(tcph);
  p.WriteMessageAskMemoryRegion({ekey, rdevId, id, {}});
  MessageHeader hdr = p.ReadMessageHeader();
  ExpectMessage(hdr, MessageType::AskMemoryRegion, "AskRemoteMemoryRegion reply from " + ekey);
  MessageAskMemoryRegion msg = p.ReadMessageAskMemoryRegion(hdr.len);

  return msg.mr;
}

void ControlPlaneServer::AcceptRemoteEngineConn() {
  application::TCPEndpointHandleVec newEps = ctx->Accept();
  for (auto& ep : newEps) {
    epoll_event ev{};
    ev.events = EPOLLIN | EPOLLET;
    ev.data.fd = ep.fd;
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, ep.fd, &ev) != 0) {
      MORI_IO_ERROR("ControlPlaneServer: epoll_ctl ADD failed for fd {}: errno={} ({})", ep.fd,
                    errno, strerror(errno));
      ctx->CloseEndpointNoThrow(ep);
      continue;
    }
    eps.insert({ep.fd, ep});
  }
}

void ControlPlaneServer::HandleControlPlaneProtocol(int fd) {
  auto epIt = eps.find(fd);
  if (epIt == eps.end()) {
    throw ProtocolError("ControlPlaneServer: no TCP endpoint for fd " + std::to_string(fd));
  }
  application::TCPEndpointHandle tcph = epIt->second;

  Protocol p(tcph);
  MessageHeader hdr = p.ReadMessageHeader();

  switch (hdr.type) {
    case MessageType::RegEndpoint: {
      MessageRegEndpoint msg = p.ReadMessageRegEndpoint(hdr.len);
      int rdevId = msg.devId;

      // A fenced peer gets no connection, and is told why: a refusal it can tell apart
      // from a failing path does not push its QP replacement into a long backoff.
      if (rdma->IsPeerFenced(msg.ekey)) {
        MORI_IO_DEBUG("RegEndpoint refused: engine {} is fenced", msg.ekey);
        p.WriteMessageFenced();
        break;
      }

      // Rail affinity: if the sender provided a valid railId, use the same
      // availDevices index so that both endpoints sit on the same network rail
      // (leaf switch pair), reducing cross-spine hops.
      int devId = -1;
      int weight = 1;
      bool railAffinityEnabled = false;
      const char* envRailAffinity = std::getenv("MORI_IO_RAIL_AFFINITY");
      if (envRailAffinity != nullptr && std::string(envRailAffinity) == "1") {
        railAffinityEnabled = true;
      }

      if (railAffinityEnabled && msg.railId >= 0 &&
          msg.railId < static_cast<int>(rdma->NumAvailDevices())) {
        devId = msg.railId;
        MORI_IO_TRACE("Rail affinity: using railId={} from sender", msg.railId);
      } else {
        // Fallback: original behavior (topo search + nicRank)
        int requestedNics = ResolveRequestedNics(config, msg.topo.remote, msg.topo.local);
        auto candidates = rdma->Search(msg.topo.remote, requestedNics);
        if (candidates.empty()) {
          throw ProtocolError("RegEndpoint: no matching local RDMA NIC candidate");
        }
        int rank = std::min<int>(msg.nicRank, static_cast<int>(candidates.size()) - 1);
        std::tie(devId, weight) = candidates[rank];
      }

      application::RdmaEndpoint lep = rdma->CreateEndpoint(devId);
      PendingEndpointGuard pendingEndpoint(rdma, devId, lep);
      // The peer may connect before it is registered here.
      std::string remoteHostname = msg.metricsHost;
      if (remoteHostname.empty()) {
        std::lock_guard<std::mutex> lock(mu);
        auto engineIt = engines.find(msg.ekey);
        if (engineIt != engines.end()) remoteHostname = engineIt->second.MetricsHost();
      }
      EndpointId eid;
      try {
        eid = rdma->ConnectEndpoint(msg.ekey, devId, lep, rdevId, msg.eph, msg.topo, weight,
                                    {remoteHostname, msg.ibdev, msg.netdev});
      } catch (const PeerIsFencedError&) {
        // Fenced after the check above; the guard destroys the endpoint.
        p.WriteMessageFenced();
        break;
      }
      pendingEndpoint.Commit();
      auto ert = rdma->GetEndpointRuntime(eid);
      notif->RegisterEndpoint(ert);
      p.WriteMessageRegEndpoint(MessageRegEndpoint{
          myEngKey, msg.topo, devId, lep.handle, 0, devId, rdma->DeviceName(devId),
          rdma->DeviceNetdev(devId), mori::metrics::HostId()});
      break;
    }
    case MessageType::Unfenced: {
      MessageUnfenced msg = p.ReadMessageUnfenced(hdr.len);
      MORI_IO_INFO("Engine {} unfenced or deregistered this engine", msg.ekey);
      // In our terms: the sender's QPs are the peer's.
      if (onUnfenced) onUnfenced(msg.ekey, CutConnections{msg.yourQpns, msg.myQpns});
      break;
    }
    case MessageType::AskMemoryRegion: {
      MessageAskMemoryRegion msg = p.ReadMessageAskMemoryRegion(hdr.len);
      // TODO: we should add status code for NOT_FOUND
      auto localMr = LocalMemoryRegion(msg.devId, msg.id);
      p.WriteMessageAskMemoryRegion(
          {msg.ekey, msg.devId, msg.id, localMr.value_or(application::RdmaMemoryRegion{})});
      break;
    }
    default:
      throw ProtocolError("unsupported control-plane message type " +
                          std::to_string(static_cast<int>(hdr.type)));
  }

  DropConnection(fd);
}

void ControlPlaneServer::DropConnection(int fd) noexcept {
  if (fd < 0) return;
  if (epfd >= 0 && epoll_ctl(epfd, EPOLL_CTL_DEL, fd, NULL) != 0) {
    int err = errno;
    if (err != ENOENT && err != EBADF) {
      MORI_IO_DEBUG("ControlPlaneServer: epoll_ctl DEL failed for fd {}: errno={} ({})", fd, err,
                    strerror(err));
    }
  }
  eps.erase(fd);
  if (ctx) ctx->CloseEndpointNoThrow(fd);
}

void ControlPlaneServer::MainLoop() {
  constexpr int maxEvents = 128;
  epoll_event events[maxEvents];

  while (running.load()) {
    int nfds = epoll_wait(epfd, events, maxEvents, 5 /*ms*/);

    for (int i = 0; i < nfds; ++i) {
      int fd = events[i].data.fd;

      // Add new endpoints into epoll list
      if (fd == ctx->GetListenFd()) {
        AcceptRemoteEngineConn();
        continue;
      }

      try {
        HandleControlPlaneProtocol(fd);
      } catch (const std::exception& e) {
        MORI_IO_ERROR("control-plane handler for fd {} failed: {}; dropping connection", fd,
                      e.what());
        DropConnection(fd);
      } catch (...) {
        MORI_IO_ERROR(
            "control-plane handler for fd {} failed with unknown exception; dropping "
            "connection",
            fd);
        DropConnection(fd);
      }
    }
  }
}

void ControlPlaneServer::Start() {
  if (running.load()) return;

  // Create epoll fd
  epfd = epoll_create1(EPOLL_CLOEXEC);
  assert(epfd >= 0);

  // Add TCP listen fd
  epoll_event ev{};
  ev.events = EPOLLIN | EPOLLET;
  ctx->Listen();
  ev.data.fd = ctx->GetListenFd();
  SYSCALL_RETURN_ZERO(epoll_ctl(epfd, EPOLL_CTL_ADD, ctx->GetListenFd(), &ev));

  running.store(true);
  thd = std::thread([this] { MainLoop(); });
}

void ControlPlaneServer::Shutdown() {
  {
    std::lock_guard<std::mutex> lock(unfencedMu_);
    unfencedStop_ = true;
    if (!unfencedPending_.empty()) {
      MORI_IO_WARN("Dropping {} notice(s) of cut connections at shutdown", unfencedPending_.size());
      unfencedPending_.clear();
    }
  }
  unfencedCv_.notify_all();
  if (unfencedThd_.joinable()) unfencedThd_.join();
  running.store(false);
  if (thd.joinable()) thd.join();
  if (epfd >= 0) {
    close(epfd);
    epfd = -1;
  }
}

/* ----------------------------------------------------------------------------------------------
 */
/*                                       RdmaBackendSession */
/* ----------------------------------------------------------------------------------------------
 */
std::vector<int> BuildDesiredQpCounts(int totalQp, int numRanks) {
  std::vector<int> counts(numRanks, 0);
  if (totalQp <= 0 || numRanks <= 0) return counts;
  const int base = totalQp / numRanks;
  const int rem = totalQp % numRanks;
  for (int rank = 0; rank < numRanks; ++rank) {
    counts[rank] = base + (rank < rem ? 1 : 0);
  }
  return counts;
}

EpPairVec InterleaveEndpointsByLocalDevice(const EpPairVec& eps,
                                           const std::vector<int>& localDevOrder,
                                           const std::vector<int>& wantPerRank) {
  assert(localDevOrder.size() == wantPerRank.size());
  std::unordered_map<int, size_t> rankByDev;
  for (size_t rank = 0; rank < localDevOrder.size(); ++rank) {
    rankByDev[localDevOrder[rank]] = rank;
  }

  std::vector<EpPairVec> buckets(localDevOrder.size());
  int wantTotal = 0;
  for (int want : wantPerRank) wantTotal += want;

  for (const auto& ep : eps) {
    auto it = rankByDev.find(ep.ldevId);
    if (it == rankByDev.end()) continue;
    size_t rank = it->second;
    if (static_cast<int>(buckets[rank].size()) < wantPerRank[rank]) {
      buckets[rank].push_back(ep);
    }
  }

  EpPairVec interleaved;
  interleaved.reserve(wantTotal);
  for (size_t round = 0; interleaved.size() < static_cast<size_t>(wantTotal); ++round) {
    bool progressed = false;
    for (size_t rank = 0; rank < buckets.size(); ++rank) {
      if (round >= buckets[rank].size()) continue;
      interleaved.push_back(buckets[rank][round]);
      progressed = true;
      if (interleaved.size() == static_cast<size_t>(wantTotal)) break;
    }
    if (!progressed) break;
  }

  return interleaved;
}

/* ----------------------------------------------------------------------------------------------
 */
RdmaBackendSession::RdmaBackendSession(const RdmaBackendConfig& config,
                                       std::vector<application::RdmaMemoryRegion> localMrPerEp,
                                       std::vector<application::RdmaMemoryRegion> remoteMrPerEp,
                                       const EpPairVec& e, Executor* exec, RdmaManager* rdma,
                                       MemoryLocationType localLoc)
    : config(config),
      localMrPerEp(std::move(localMrPerEp)),
      remoteMrPerEp(std::move(remoteMrPerEp)),
      eps(e),
      executor(exec),
      rdma_(rdma),
      localLoc_(localLoc) {}

// After the data WRs of a transfer were posted (`ret`): reports a post that ended the
// transfer by itself, then posts the notification when notifications are on.
static void FinishSubmission(const EpPairVec& eps, const std::shared_ptr<CqCallbackMeta>& meta,
                             TransferStatus* status, TransferUniqueId id, RdmaOpRet ret,
                             bool notify, RdmaManager* rdma) {
  assert(!ret.Init());
  if (ret.Failed()) {
    // A QP the submission had to cut to bound its WRs is dead: mark it, so the next
    // transfer replaces it instead of posting into it. A QP that went to Error any other
    // way is marked by its error completions or its async event.
    if (rdma != nullptr) {
      for (const auto& ep : eps) {
        if (std::find(ret.cutQps.begin(), ret.cutQps.end(), ep.local.ibvHandle.qp) !=
            ret.cutQps.end()) {
          rdma->RecordQpFailed(ep);
        }
      }
    }
    // The post gave up. What it never posted is accounted here; what it did post is still
    // on the wire and is accounted by its completions, so the transfer fails only once
    // none of its WRs can still move data.
    assert(ret.postedCredits <= meta->totalBatchSize);
    meta->Account(meta->totalBatchSize - ret.postedCredits, ret.code, ret.message);
  } else if (ret.Succeeded()) {
    // Nothing was posted, so no CQE ends this transfer.
    if (TransferStatus* s = meta->status.exchange(nullptr, std::memory_order_acq_rel)) {
      meta->ReportData(s, ret.code, ret.message);
    }
  }
  if (!notify) return;
  RdmaOpRet notifRet = ret.Failed() ? RdmaOpRet{StatusCode::SUCCESS, ""}
                                    : RdmaNotifyTransfer(eps, &meta->dataStatus, id);
  meta->ReportNotification(status, notifRet.code, notifRet.message);
}

void RdmaBackendSession::ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                                   TransferStatus* status, TransferUniqueId id, bool isRead) {
  MORI_IO_FUNCTION_TIMER;
  status->SetCode(StatusCode::IN_PROGRESS);
  if (rdma_ && rdma_->RejectIfPortDown(eps, status)) return;
  auto callbackMeta = std::make_shared<CqCallbackMeta>(status, id, 1);
  callbackMeta->awaitsNotification = config.enableNotification;
  internal::PublishCurrentIoCallDiagnostics(callbackMeta);

  RdmaOpRet ret = RdmaBatchReadWrite(eps, localMrPerEp, remoteMrPerEp, {localOffset},
                                     {remoteOffset}, {size}, callbackMeta, id, isRead, 1,
                                     config.enableTransferChunking ? config.chunkBytes : 0,
                                     config.maxChunksPerTransfer, config.enableTransferChunking);
  FinishSubmission(eps, callbackMeta, status, id, ret, config.enableNotification, rdma_);
}

void RdmaBackendSession::BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                        const SizeVec& sizes, TransferStatus* status,
                                        TransferUniqueId id, bool isRead) {
  MORI_IO_FUNCTION_TIMER;
  status->SetCode(StatusCode::IN_PROGRESS);
  if (rdma_ && rdma_->RejectIfPortDown(eps, status)) return;

  const bool chunk = config.enableTransferChunking;
  const bool canUseWorkerChunking =
      executor != nullptr && chunk && localLoc_ == MemoryLocationType::GPU;
  if (executor != nullptr && chunk && !canUseWorkerChunking) {
    bool expected = false;
    if (warnedChunkedWorkerFallback_->compare_exchange_strong(expected, true,
                                                              std::memory_order_relaxed)) {
      MORI_IO_WARN(
          "executor skipped for chunked transfer: worker chunking requires GPU local memory "
          "(localLoc={}); falling back to inline posting",
          MemoryLocationTypeName(localLoc_));
    }
  }

  int totalCredit = 0;
  if (canUseWorkerChunking) {
    const uint64_t maxMessageSize = eps.front().local.maxMsgSize;
    uint64_t totalWrCount = 0;
    for (size_t size : sizes) {
      if (size > std::numeric_limits<uint32_t>::max()) {
        status->Update(StatusCode::ERR_INVALID_ARGS,
                       "single request size exceeds UINT32_MAX; split it before submitting");
        return;
      }
      const uint64_t requestWrCount =
          CountChunksForSize(size, config.chunkBytes, config.maxChunksPerTransfer, maxMessageSize);
      if (requestWrCount == 0 ||
          totalWrCount > static_cast<uint64_t>(std::numeric_limits<int>::max()) - requestWrCount) {
        status->Update(StatusCode::ERR_INVALID_ARGS, "final WR count exceeds int range");
        return;
      }
      totalWrCount += requestWrCount;
    }
    totalCredit = static_cast<int>(totalWrCount);
  } else {
    if (sizes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      status->Update(StatusCode::ERR_INVALID_ARGS, "batch size exceeds int range");
      return;
    }
    totalCredit = static_cast<int>(sizes.size());
  }

  auto callbackMeta = std::make_shared<CqCallbackMeta>(status, id, totalCredit);
  callbackMeta->awaitsNotification = config.enableNotification;
  internal::PublishCurrentIoCallDiagnostics(callbackMeta);
  RdmaOpRet ret;
  if (canUseWorkerChunking) {
    ExecutorReq req{eps,
                    localMrPerEp.front(),
                    localOffsets,
                    remoteMrPerEp.front(),
                    remoteOffsets,
                    sizes,
                    callbackMeta,
                    id,
                    config.postBatchSize,
                    isRead,
                    config.chunkBytes,
                    config.maxChunksPerTransfer};
    ret = executor->RdmaBatchReadWrite(req);
  } else if (executor != nullptr && !chunk) {
    ExecutorReq req{eps,
                    localMrPerEp.front(),
                    localOffsets,
                    remoteMrPerEp.front(),
                    remoteOffsets,
                    sizes,
                    callbackMeta,
                    id,
                    config.postBatchSize,
                    isRead,
                    0,
                    1};
    ret = executor->RdmaBatchReadWrite(req);
  } else {
    RdmaTransferControl control{};
    control.chunkBytes = chunk ? config.chunkBytes : 0;
    control.maxChunks = config.maxChunksPerTransfer;
    control.creditByWrCount = chunk;
    ret = RdmaBatchReadWrite(eps, localMrPerEp, remoteMrPerEp, localOffsets, remoteOffsets, sizes,
                             callbackMeta, id, isRead, config.postBatchSize, control);
  }
  FinishSubmission(eps, callbackMeta, status, id, ret, config.enableNotification, rdma_);
}

bool RdmaBackendSession::Alive() const {
  // Liveness of the transport, not progress of a transfer: only an observed fatal
  // event makes this false, so a slow but reachable peer stays alive.
  if (rdma_ == nullptr) return true;
  for (const auto& ep : eps) {
    // A closed ledger marks a QP retired for good, by a fence or a fatal event; a QP a
    // fence destroyed is no longer known by number, which may already be another's.
    if (ep.ledger && ep.ledger->Closed()) return false;
    if (!rdma_->IsQpAlive(ep.ldevId, ep.local.handle.qpn)) return false;
  }
  return true;
}

bool RdmaBackendSession::NeedsQpReplacement() const {
  if (rdma_ == nullptr) return false;
  for (const auto& ep : eps) {
    if (ep.ledger && ep.ledger->Closed()) return true;
    if (rdma_->NeedsQpReplacement(ep.ldevId, ep.local.handle.qpn)) return true;
  }
  return false;
}

/* ----------------------------------------------------------------------------------------------
 */
/*                                           RdmaBackend */
/* ----------------------------------------------------------------------------------------------
 */

bool RdmaBackend::HasActiveDevices() {
  application::RdmaContext ctx(application::RdmaBackendType::IBVerbs);
  return !GetActiveDevicePortList(ctx.GetRdmaDeviceList()).empty();
}

RdmaBackendConfig ResolveRdmaBackendConfig(const RdmaBackendConfig& beConfig) {
  RdmaBackendConfig config = beConfig;
  env::Override("MORI_IO_ENABLE_NOTIFICATION", config.enableNotification,
                mori::env::detail::ParseBool);
  env::Override("MORI_IO_ENABLE_CHUNKING", config.enableTransferChunking,
                mori::env::detail::ParseBool);
  env::Override("MORI_IO_CHUNK_BYTES", config.chunkBytes, mori::env::detail::ParsePositiveInt);
  env::Override("MORI_IO_MAX_CHUNKS", config.maxChunksPerTransfer,
                mori::env::detail::ParsePositiveInt);
  env::Override("MORI_IO_NUM_NICS_PER_TRANSFER", config.numNicsPerTransfer,
                mori::env::detail::ParsePositiveInt);
  // Perf-sweep / ops overrides for knobs that otherwise only have a config
  // field.  postBatchSize accepts any int (-1 = auto), the rest are positive.
  env::Override("MORI_IO_QP_PER_TRANSFER", config.qpPerTransfer,
                mori::env::detail::ParsePositiveInt);
  env::Override("MORI_IO_POST_BATCH_SIZE", config.postBatchSize, ParsePostBatchSize);
  env::Override("MORI_IO_NUM_WORKER_THREADS", config.numWorkerThreads,
                mori::env::detail::ParsePositiveInt);
  env::Override("MORI_IO_POLL_CQ_MODE", config.pollCqMode, ParsePollCqMode);
  ValidateRdmaNotificationConfig(config);
  ValidateRdmaTransferConfig(config);
  return config;
}

RdmaBackend::RdmaBackend(EngineKey k, const IOEngineConfig& engConfig,
                         const RdmaBackendConfig& beConfig)
    : myEngKey(k), config(ResolveRdmaBackendConfig(beConfig)) {
  auto rdmaCtx = std::make_unique<application::RdmaContext>(application::RdmaBackendType::IBVerbs);
  rdma.reset(new mori::io::RdmaManager(config, rdmaCtx.get()));
  (void)rdmaCtx.release();

  notif.reset(new NotifManager(rdma.get(), config));
  notif->Start();

  server.reset(new ControlPlaneServer(myEngKey, engConfig.host, engConfig.port, config, rdma.get(),
                                      notif.get()));
  server->SetUnfencedHandler([this](const EngineKey& remote, const CutConnections& cut) {
    const int retired = rdma->RetireEndpointsCutByPeer(remote, cut);
    if (retired > 0) {
      MORI_IO_INFO("Engine {} cut {} of our connection(s) to it; rebuilding them", remote, retired);
    }
    ForgetQpReplacementBackoff(remote);
  });
  server->Start();

  int releaseDelayMs = static_cast<int>(fenceReleaseDelay_.count());
  env::Override("MORI_IO_FENCE_RELEASE_DELAY_MS", releaseDelayMs,
                mori::env::detail::ParsePositiveInt);
  fenceReleaseDelay_ = std::chrono::milliseconds(releaseDelayMs);

  if (config.qpPerTransfer == 1 && rdma->HasIonicDevice()) {
    MORI_IO_WARN(
        "ionic NIC detected with qpPerTransfer=1: single-QP ionic performance is prone to SQ "
        "full under load; consider increasing qpPerTransfer (e.g. 4) and setting "
        "numWorkerThreads to the same value");
  }

  bool useInlineOnly = UsesInlineOnly(config);
  if (config.numWorkerThreads > 1 && useInlineOnly) {
    MORI_IO_WARN(
        "numWorkerThreads={} is ignored because multi-NIC transfer is enabled; using "
        "single-thread inline posting",
        config.numWorkerThreads);
  }
  if (config.numWorkerThreads > 1 && !useInlineOnly) {
    executor.reset(
        new MultithreadExecutor(std::min(config.qpPerTransfer, config.numWorkerThreads)));
    executor->Start();
  }

  std::stringstream ss;
  ss << config;
  MORI_IO_INFO("RdmaBackend created with config: {}", ss.str().c_str());
}

RdmaBackend::~RdmaBackend() {
  // What is still waiting for its delay goes with the device contexts, all at once.
  {
    std::lock_guard<std::mutex> lock(releaseMu_);
    releaseStop_ = true;
  }
  releaseCv_.notify_all();
  if (releaseThd_.joinable()) releaseThd_.join();
  notif->Shutdown();
  server->Shutdown();
  if (executor.get() != nullptr) {
    executor->Shutdown();
  }
}

void RdmaBackend::RegisterRemoteEngine(const EngineDesc& rdesc) {
  server->RegisterRemoteEngine(rdesc);
  std::lock_guard<std::mutex> lock(registeredKeysMu_);
  registeredKeys_.insert(rdesc.key);
}

void RdmaBackend::DeregisterRemoteEngine(const EngineDesc& rdesc) {
  const EngineKey& ekey = rdesc.key;
  // Unregistered first, so no new connection to it starts. The notice below goes to the
  // address the engine was registered with: the caller's description may be one taken
  // before the engine bound its port.
  const std::optional<EngineDesc> registered = server->DeregisterRemoteEngine(rdesc);
  const EngineDesc& notified =
      registered.has_value() && registered->port != 0 ? *registered : rdesc;
  {
    std::lock_guard<std::mutex> lock(registeredKeysMu_);
    registeredKeys_.erase(ekey);
  }
  if (!rdma) return;
  // Builds of a connection to it already under way are waited out, so none lands behind the
  // reset below. Taken before fenceMu_, under which nothing may wait on the network.
  std::vector<std::shared_ptr<std::mutex>> buildLocks;
  {
    std::lock_guard<std::mutex> guard(connBuildMapMu_);
    for (const auto& [key, buildLock] : connBuildMu_) {
      if (key.remoteEngineKey == ekey) buildLocks.push_back(buildLock);
    }
  }
  // In one order for every caller: two deregistrations of the engine may list them differently.
  std::sort(buildLocks.begin(), buildLocks.end());
  std::vector<std::unique_lock<std::mutex>> buildGuards;
  for (const auto& buildLock : buildLocks) buildGuards.emplace_back(*buildLock);
  {
    // A fence of the engine and at once its unfence. The fence cuts every connection to it
    // and forgets its routes, memory regions, cached sessions and notifications, so
    // registering it again, e.g. after it restarted under the same key, builds new QPs and
    // fetches its memory regions anew. The unfence releases the cut QPs after the delay
    // (see FencedRelease) and tells the engine which were cut, so that, if it is still up,
    // it rebuilds its ends on its next transfer. One hold of fenceMu_, so no fence or
    // unfence of the application comes in between. An engine the application fenced stays
    // fenced, holding what its fence cut, until the application unfences it.
    std::lock_guard<std::mutex> fenceGuard(fenceMu_);
    if (!rdma->IsPeerFenced(ekey)) {
      const FenceResult cut = FenceLocked(ekey, CutCause::kDeregistration);
      if (cut.endpointsFailed > 0) {
        MORI_IO_WARN(
            "Deregistering engine {}: {} connection(s) could not be cut and stay up; the engine "
            "can still write through them",
            ekey, cut.endpointsFailed);
      }
      UnfenceLocked(ekey, &notified);
    }
  }
  // Its queued failures are about connections that are gone. A caller that reconnects on a
  // failure would otherwise take the next one, of the same failure, for the new connection.
  rdma->DropPeerFailures(ekey);
}

bool RdmaBackend::IsRegistered(const EngineKey& remote) const {
  std::lock_guard<std::mutex> lock(registeredKeysMu_);
  return registeredKeys_.count(remote) != 0;
}

void RdmaBackend::RegisterMemory(MemoryDesc& desc) { server->RegisterMemory(desc); }

void RdmaBackend::DeregisterMemory(const MemoryDesc& desc) {
  server->DeregisterMemory(desc);
  rdma->DeregisterLocalMemory(desc);
  InvalidateSessionsForMemory(desc.id);
}

bool RdmaBackend::CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const {
  (void)local;
  auto rport = server->TryGetRemoteEnginePort(remote.engineKey);
  return rport.has_value() && rport.value() != internal::kXgmiOnlyFallbackPlaceholderPort;
}

void RdmaBackend::ReadWrite(const MemoryDesc& localDest, size_t localOffset,
                            const MemoryDesc& remoteSrc, size_t remoteOffset, size_t size,
                            TransferStatus* status, TransferUniqueId id, bool isRead) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<RdmaBackendSession> sess = GetOrCreateSessionCached(localDest, remoteSrc);
  sess->ReadWrite(localOffset, remoteOffset, size, status, id, isRead);
}

void RdmaBackend::BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                 const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                 const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                                 bool isRead) {
  MORI_IO_FUNCTION_TIMER;
  assert(localOffsets.size() == remoteOffsets.size());
  assert(sizes.size() == remoteOffsets.size());
  size_t batchSize = sizes.size();
  if (batchSize == 0) {
    status->SetCode(StatusCode::SUCCESS);
    return;
  }

  std::shared_ptr<RdmaBackendSession> sess = GetOrCreateSessionCached(localDest, remoteSrc);
  sess->BatchReadWrite(localOffsets, remoteOffsets, sizes, status, id, isRead);
}

BackendSession* RdmaBackend::CreateSession(const MemoryDesc& local, const MemoryDesc& remote) {
  auto sess = std::make_unique<RdmaBackendSession>();
  CreateSession(local, remote, *sess);
  return sess.release();
}

namespace {
constexpr std::chrono::milliseconds kReplaceRetryInterval{1000};
// How often a fenced engine asks to be let back in. Each try is one refused handshake.
constexpr std::chrono::milliseconds kFencedRetryInterval{200};
constexpr std::chrono::milliseconds kMinQpReplacementInterval{1000};
constexpr std::chrono::milliseconds kMaxQpReplacementInterval{60000};

// CreateSession refused to build QPs in place of failed ones until retryAt.
class QpReplacementBackoff : public std::runtime_error {
 public:
  QpReplacementBackoff(const std::string& what, std::chrono::steady_clock::time_point retryAt)
      : std::runtime_error(what), retryAt(retryAt) {}
  std::chrono::steady_clock::time_point retryAt;
};
}  // namespace

std::chrono::milliseconds RdmaBackend::PaceQpReplacement(const ConnBuildKey& key, bool enforce) {
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> guard(connBuildMapMu_);
  QpReplacementPacing& pacing = qpReplacementPacing_[key];
  const auto allowedAt = pacing.lastAt + pacing.interval;
  if (enforce && now < allowedAt) {
    const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(now - pacing.lastAt);
    throw QpReplacementBackoff("QPs failed again " + std::to_string(since.count()) +
                                   " ms after their last replacement; replacements are " +
                                   std::to_string(pacing.interval.count()) + " ms apart",
                               allowedAt);
  }
  // Needing another replacement within twice the wait means the path is still bad, so
  // the wait doubles; needing one later than that starts over.
  pacing.interval = pacing.interval.count() > 0 && now < allowedAt + pacing.interval
                        ? std::min(pacing.interval * 2, kMaxQpReplacementInterval)
                        : kMinQpReplacementInterval;
  pacing.lastAt = now;
  return pacing.interval;
}

void RdmaBackend::CreateSession(const MemoryDesc& local, const MemoryDesc& remote,
                                RdmaBackendSession& sess, bool paceQpReplacement) {
  TopoKey localKey{local.deviceId, local.loc, local.numaNode};
  TopoKey remoteKey{remote.deviceId, remote.loc, remote.numaNode};
  TopoKeyPair kp{localKey, remoteKey};

  EngineKey ekey = remote.engineKey;

  auto buildLock = GetConnBuildLock(ekey, kp);
  std::lock_guard<std::mutex> connGuard(*buildLock);

  std::vector<std::pair<int, int>> localCandidates;
  int effectiveNumNics = 1;
  int requestedNics = ResolveRequestedNics(config, kp.local, kp.remote);
  if (requestedNics > 1) {
    localCandidates = rdma->Search(kp.local, requestedNics);
    if (localCandidates.empty()) {
      throw std::runtime_error("RdmaBackend::CreateSession: no local RDMA candidate found");
    }
    effectiveNumNics = std::max(1, std::min({requestedNics, config.qpPerTransfer,
                                             static_cast<int>(localCandidates.size())}));
  }
  std::vector<int> desiredPerRank = BuildDesiredQpCounts(config.qpPerTransfer, effectiveNumNics);

  const int failedEpNum =
      rdma->CountEndpoint(ekey, kp) - static_cast<int>(rdma->GetLiveEndpoints(ekey, kp).size());
  int builtEpNum = 0;
  std::chrono::milliseconds nextReplacementWait{0};
  auto paceReplacement = [&](int missing) {
    if (failedEpNum > 0 && missing > 0) {
      nextReplacementWait = PaceQpReplacement(ConnBuildKey{ekey, kp}, paceQpReplacement);
    }
  };

  if (effectiveNumNics == 1) {
    int epNum = static_cast<int>(rdma->GetLiveEndpoints(ekey, kp).size());
    paceReplacement(config.qpPerTransfer - epNum);
    for (int i = epNum; i < config.qpPerTransfer; ++i) {
      server->BuildRdmaConn(ekey, kp, 0);
      ++builtEpNum;
    }
  } else {
    std::unordered_map<int, int> rankByDev;
    for (int rank = 0; rank < effectiveNumNics; ++rank) {
      rankByDev[localCandidates[rank].first] = rank;
    }

    EpPairVec existing = rdma->GetLiveEndpoints(ekey, kp);
    std::vector<int> haveByRank(effectiveNumNics, 0);
    for (const auto& ep : existing) {
      auto it = rankByDev.find(ep.ldevId);
      if (it != rankByDev.end()) haveByRank[it->second] += 1;
    }

    int missing = 0;
    for (int rank = 0; rank < effectiveNumNics; ++rank) {
      missing += std::max(0, desiredPerRank[rank] - haveByRank[rank]);
    }
    paceReplacement(missing);
    for (int rank = 0; rank < effectiveNumNics; ++rank) {
      for (int count = haveByRank[rank]; count < desiredPerRank[rank]; ++count) {
        server->BuildRdmaConn(ekey, kp, rank);
        ++builtEpNum;
      }
    }
  }
  if (failedEpNum > 0 && builtEpNum > 0) {
    MORI_IO_WARN(
        "CreateSession: built {} QP(s) to engine {} in place of failed ones ({} failed so far); "
        "another replacement within {} ms waits until then",
        builtEpNum, ekey, failedEpNum, nextReplacementWait.count());
  }

  EpPairVec eps = rdma->GetLiveEndpoints(ekey, kp);
  if (static_cast<int>(eps.size()) < config.qpPerTransfer) {
    throw std::runtime_error("RdmaBackend::CreateSession: insufficient RDMA endpoints");
  }

  EpPairVec epSet;
  if (effectiveNumNics == 1) {
    epSet = {eps.begin(), eps.begin() + config.qpPerTransfer};
  } else {
    std::vector<int> localDevOrder;
    localDevOrder.reserve(effectiveNumNics);
    for (int rank = 0; rank < effectiveNumNics; ++rank) {
      localDevOrder.push_back(localCandidates[rank].first);
    }
    epSet = InterleaveEndpointsByLocalDevice(eps, localDevOrder, desiredPerRank);
    if (static_cast<int>(epSet.size()) != config.qpPerTransfer) {
      throw std::runtime_error(
          "RdmaBackend::CreateSession: failed to assemble multi-NIC endpoint set");
    }
  }

  std::unordered_map<int, application::RdmaMemoryRegion> localMrByDev;
  std::unordered_map<int, application::RdmaMemoryRegion> remoteMrByDev;
  std::vector<application::RdmaMemoryRegion> localMrPerEp;
  std::vector<application::RdmaMemoryRegion> remoteMrPerEp;
  localMrPerEp.reserve(epSet.size());
  remoteMrPerEp.reserve(epSet.size());

  for (const auto& ep : epSet) {
    if (localMrByDev.find(ep.ldevId) == localMrByDev.end()) {
      auto localMr = server->LocalMemoryRegion(ep.ldevId, local.id);
      if (!localMr.has_value()) {
        throw std::runtime_error("RdmaBackend::CreateSession: local memory " +
                                 std::to_string(local.id) + " is not registered");
      }
      localMrByDev[ep.ldevId] = *localMr;
    }

    if (remoteMrByDev.find(ep.rdevId) == remoteMrByDev.end()) {
      // Read before the lookup: a fence between the two then makes the epoch stale.
      const uint64_t epoch = rdma->RemoteMemoryEpoch(ekey);
      auto remoteMr = rdma->GetRemoteMemory(ekey, ep.rdevId, remote.id);
      if (!remoteMr.has_value()) {
        application::RdmaMemoryRegion fetchedMr =
            server->AskRemoteMemoryRegion(ekey, ep.rdevId, remote.id);
        if (fetchedMr.length != remote.size) {
          std::stringstream ss;
          ss << "RdmaBackend::CreateSession: remote MR size mismatch for engine " << ekey
             << " rdevId=" << ep.rdevId << " memId=" << remote.id << " expected=" << remote.size
             << " got=" << fetchedMr.length;
          throw std::runtime_error(ss.str());
        }
        remoteMr = fetchedMr;
        rdma->RegisterRemoteMemory(ekey, ep.rdevId, remote.id, *remoteMr, epoch);
      }
      remoteMrByDev[ep.rdevId] = *remoteMr;
    }

    localMrPerEp.push_back(localMrByDev.at(ep.ldevId));
    remoteMrPerEp.push_back(remoteMrByDev.at(ep.rdevId));
  }

  sess = RdmaBackendSession(config, std::move(localMrPerEp), std::move(remoteMrPerEp), epSet,
                            executor.get(), rdma.get(), local.loc);
}

bool RdmaBackend::PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                           TransferStatus* status) {
  return notif->PopInboundTransferStatus(remote, id, status);
}

bool RdmaBackend::PopPeerFailure(PeerFailureEvent* out) {
  if (!rdma) return false;
  return rdma->PopPeerFailure(out);
}

FenceResult RdmaBackend::FenceRemoteEngine(const EngineKey& remote) {
  if (!rdma) return FenceResult{};
  std::lock_guard<std::mutex> fenceGuard(fenceMu_);
  return FenceLocked(remote);
}

FenceResult RdmaBackend::FenceLocked(const EngineKey& remote, CutCause cause) {
  // Fence before dropping sessions. The other way round, a CreateSession racing
  // with us could still see the old endpoints, cache a session over them, and leave
  // it pointing at dead QPs once the fence lands.
  // Kept until the peer is unfenced: see FencedRelease.
  FencedRelease& held = heldUntilUnfence_[remote];
  held.cause = cause;
  FenceResult result = rdma->FenceRemoteEngine(remote, &held.endpoints, cause);
  result.peerKnown = result.peerKnown || IsRegistered(remote);
  notif->ForgetNotifications(remote);

  std::lock_guard<std::mutex> lock(sessionCacheMu);
  for (auto it = sessionCache.begin(); it != sessionCache.end();) {
    if (it->first.remoteEngineKey == remote) {
      held.sessions.push_back(std::move(it->second));
      it = sessionCache.erase(it);
    } else {
      ++it;
    }
  }
  return result;
}

void RdmaBackend::ScheduleRelease(FencedRelease release) {
  if (release.endpoints.empty() && release.sessions.empty()) return;
  release.at = std::chrono::steady_clock::now() + fenceReleaseDelay_;
  std::lock_guard<std::mutex> lock(releaseMu_);
  if (releaseStop_) return;
  releases_.push_back(std::move(release));
  if (!releaseThd_.joinable()) releaseThd_ = std::thread([this] { ReleaseLoop(); });
  releaseCv_.notify_one();
}

void RdmaBackend::ReleaseLoop() {
  std::unique_lock<std::mutex> lock(releaseMu_);
  while (!releaseStop_) {
    if (releases_.empty()) {
      releaseCv_.wait(lock);
      continue;
    }
    if (releaseCv_.wait_until(lock, releases_.front().at) == std::cv_status::no_timeout) {
      continue;
    }
    FencedRelease release = std::move(releases_.front());
    releases_.pop_front();
    lock.unlock();
    release.sessions.clear();
    for (const auto& rt : release.endpoints) {
      // The QP first: its receive queue refers to the notification buffer, which stays
      // if the QP could not be destroyed.
      if (rdma->DestroyEndpointNoThrow(rt->ep.ldevId, rt->ep.local, /*releaseFailures=*/true)) {
        notif->ReleaseEndpoint(*rt);
      }
    }
    MORI_IO_DEBUG("Released {} endpoint(s) cut by a {}", release.endpoints.size(),
                  release.cause == CutCause::kDeregistration ? "deregistration" : "fence");
    lock.lock();
  }
}

bool RdmaBackend::UnfenceRemoteEngine(const EngineKey& remote) {
  if (!rdma) return false;
  // Not while a fence of the peer is under way: it would go on to treat the peer as fenced
  // after this let it back in. Connections and notifications are let back in at once, by
  // the one record RdmaManager keeps.
  std::lock_guard<std::mutex> fenceGuard(fenceMu_);
  return UnfenceLocked(remote, nullptr);
}

bool RdmaBackend::UnfenceLocked(const EngineKey& remote, const EngineDesc* deregistered) {
  CutConnections cut;
  if (!rdma->UnfenceRemoteEngine(remote, &cut)) return false;
  // What the fences cut goes now, after the delay: the peer may reach this engine again,
  // and its QPs to them were cut.
  auto held = heldUntilUnfence_.find(remote);
  if (held != heldUntilUnfence_.end()) {
    rdma->RemoveEndpoints(held->second.endpoints);
    for (const auto& rt : held->second.endpoints) notif->UnregisterEndpoint(*rt);
    ScheduleRelease(std::move(held->second));
    heldUntilUnfence_.erase(held);
  }
  // Sessions of ours that raced the fence wait to be replaced; they may try again now.
  ForgetQpReplacementBackoff(remote);
  // The peer's QPs died because of the fence, and it paces their replacement as if its path
  // were failing, up to a minute after repeated fences. Telling it which ones lets it rebuild
  // now, even those it has not used since and still takes for live.
  if (deregistered != nullptr) {
    server->NotifyDeregistered(*deregistered, cut);
  } else {
    server->NotifyUnfenced(remote, cut);
  }
  return true;
}

void RdmaBackend::ForgetQpReplacementBackoff(const EngineKey& remote) {
  {
    std::lock_guard<std::mutex> guard(connBuildMapMu_);
    for (auto it = qpReplacementPacing_.begin(); it != qpReplacementPacing_.end();) {
      it = it->first.remoteEngineKey == remote ? qpReplacementPacing_.erase(it) : std::next(it);
    }
  }
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  for (auto it = replaceRetryAt.begin(); it != replaceRetryAt.end();) {
    it = it->first.remoteEngineKey == remote ? replaceRetryAt.erase(it) : std::next(it);
  }
}

std::shared_ptr<RdmaBackendSession> RdmaBackend::GetOrCreateSessionCached(
    const MemoryDesc& local, const MemoryDesc& remote) {
  SessionCacheKey key{remote.engineKey, local.id, remote.id};
  const ConnBuildKey connKey{remote.engineKey,
                             TopoKeyPair{TopoKey{local.deviceId, local.loc, local.numaNode},
                                         TopoKey{remote.deviceId, remote.loc, remote.numaNode}}};
  std::shared_ptr<RdmaBackendSession> failed;
  {
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    auto it = sessionCache.find(key);
    if (it != sessionCache.end()) {
      if (!it->second->NeedsQpReplacement()) return it->second;
      auto retry = replaceRetryAt.find(connKey);
      if (retry != replaceRetryAt.end() && std::chrono::steady_clock::now() < retry->second) {
        return it->second;
      }
      failed = it->second;
    }
  }
  // create outside lock (CreateSession may allocate / block); then insert
  auto newSess = std::make_shared<RdmaBackendSession>();
  try {
    CreateSession(local, remote, *newSess, /*paceQpReplacement=*/failed != nullptr);
  } catch (const std::exception& e) {
    if (failed == nullptr) throw;
    // Only a refusal from the peer; this engine's own fence of the peer says nothing about
    // how the peer will receive us.
    const bool fenced = dynamic_cast<const FencedByPeerError*>(&e) != nullptr;
    if (fenced) {
      // The peer cut this engine off on purpose, which says nothing about the path. Forget
      // the replacement pacing, so getting back in once it unfences does not wait it out.
      std::lock_guard<std::mutex> guard(connBuildMapMu_);
      qpReplacementPacing_.erase(connKey);
    }
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    auto it = sessionCache.find(key);
    if (it == sessionCache.end()) throw;
    if (it->second == failed) {
      // The peer may be gone, the path keeps failing, or the peer fenced us. Keep the
      // failed session: a transfer on it ends with an error status, which callers
      // handle, while an exception would escape them.
      const auto now = std::chrono::steady_clock::now();
      const auto* backoff = dynamic_cast<const QpReplacementBackoff*>(&e);
      const auto retryAt = backoff != nullptr ? backoff->retryAt
                           : fenced           ? now + kFencedRetryInterval
                                              : now + kReplaceRetryInterval;
      const auto waitMs = std::chrono::duration_cast<std::chrono::milliseconds>(retryAt - now);
      if (fenced) {
        MORI_IO_DEBUG("Engine {} has fenced us, asking again in {} ms", remote.engineKey,
                      waitMs.count());
      } else {
        MORI_IO_WARN("Cannot replace a failed session to engine {}, retrying in {} ms: {}",
                     remote.engineKey, waitMs.count(), e.what());
      }
      replaceRetryAt[connKey] = retryAt;
    }
    return it->second;
  }
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  auto it = sessionCache.find(key);
  if (it == sessionCache.end()) {
    auto [emplacedIt, inserted] = sessionCache.emplace(key, std::move(newSess));
    return emplacedIt->second;
  }
  if (it->second == failed) {
    it->second = std::move(newSess);
    replaceRetryAt.erase(connKey);
  }
  return it->second;
}

void RdmaBackend::InvalidateSessionsForMemory(MemoryUniqueId id) {
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  for (auto it = sessionCache.begin(); it != sessionCache.end();) {
    // Every engine numbers its memory from 0: the remote side is this memory only in a
    // session with this engine itself. A transfer may be using any other session.
    if (it->first.localMemId == id ||
        (it->first.remoteMemId == id && it->first.remoteEngineKey == myEngKey)) {
      it = sessionCache.erase(it);
    } else {
      ++it;
    }
  }
}

std::shared_ptr<std::mutex> RdmaBackend::GetConnBuildLock(const EngineKey& remoteEngineKey,
                                                          const TopoKeyPair& topo) {
  std::lock_guard<std::mutex> guard(connBuildMapMu_);
  ConnBuildKey key{remoteEngineKey, topo};
  auto& lockPtr = connBuildMu_[key];
  if (!lockPtr) lockPtr = std::make_shared<std::mutex>();
  return lockPtr;
}

}  // namespace io
}  // namespace mori
