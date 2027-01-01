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
#include "mori/io/engine.hpp"

#include <hip/hip_runtime_api.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mori/io/env.hpp"
#include "mori/io/logging.hpp"
#include "mori/metrics/metrics.hpp"
#include "mori/ras/ras.hpp"
#include "mori/utils/host_utils.hpp"
#include "src/io/call_diagnostics_internal.hpp"
#include "src/io/fabric/backend_impl.hpp"
#include "src/io/rdma/backend_impl.hpp"
#include "src/io/roctx_mori.hpp"  // ADDITIVE: MORI_ROCTX-gated host-send roctx markers
#include "src/io/sim/backend_impl.hpp"
#include "src/io/xgmi/backend_impl.hpp"
#ifdef MORI_USE_LIBFABRIC
#include "src/io/ofi/backend_impl.hpp"
#endif

namespace mori {
namespace io {

namespace {

uint64_t NewIncarnation() {
  uint64_t id = 0;
  try {
    std::random_device rd;
    id = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  } catch (const std::exception&) {
  }
  // Without a random device, the clock and pid still differ between incarnations.
  if (id == 0) {
    id = static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count()) ^
         (static_cast<uint64_t>(getpid()) << 40);
  }
  return id != 0 ? id : 1;
}

// Whether `rows` rows of `size` bytes, `pitch` bytes apart from `offset`, end within `length`
// bytes. False on overflow too.
bool StridedExtentFits(size_t offset, size_t rows, size_t pitch, size_t size, size_t length) {
  size_t span = 0;
  if (rows > 1 && __builtin_mul_overflow(rows - 1, pitch, &span)) return false;
  size_t end = 0;
  if (__builtin_add_overflow(offset, span, &end) || __builtin_add_overflow(end, size, &end)) {
    return false;
  }
  return end <= length;
}

template <typename... Args>
inline void LogTransferFailure(const std::shared_ptr<internal::IoCallDiagnostics>& diagnostics,
                               const char* fmt, Args&&... args) {
  internal::IoFailureKind failureKind =
      diagnostics ? diagnostics->CurrentFailureKind() : internal::IoFailureKind::None;
  if (failureKind == internal::IoFailureKind::None) {
    failureKind = internal::IoFailureKind::RootCause;
  }
  if (diagnostics && !diagnostics->TryMarkLogged(failureKind)) {
    return;
  }
  if (failureKind == internal::IoFailureKind::FlushCascade) {
    MORI_IO_DEBUG(fmt, std::forward<Args>(args)...);
  } else {
    MORI_IO_ERROR(fmt, std::forward<Args>(args)...);
  }
}

std::string NoBackendReason(
    const std::unordered_map<BackendType, std::unique_ptr<Backend>>& backends,
    const MemoryDesc& local, const MemoryDesc& remote) {
  if (backends.empty()) return "No backend created, create a backend first";
  const char* location = local.loc == MemoryLocationType::GPU   ? "GPU"
                         : local.loc == MemoryLocationType::CPU ? "CPU"
                                                                : "Unknown";
  std::string message = "No backend can handle local mem " + std::to_string(local.id) + " (" +
                        location + " " + std::to_string(local.deviceId) + ") -> engine " +
                        remote.engineKey + " mem " + std::to_string(remote.id) + ": ";
  const char* separator = "";
  for (auto type : {BackendType::XGMI, BackendType::FABRIC, BackendType::RDMA, BackendType::OFI,
                    BackendType::TCP}) {
    auto it = backends.find(type);
    if (it == backends.end()) continue;
    message +=
        separator + sim::BackendTypeName(type) + ": " + it->second->RejectReason(local, remote);
    separator = "; ";
  }
  return message;
}

std::string QueryDeviceBusId(int deviceId) {
  if (deviceId < 0) {
    return "";
  }

  char busId[32] = {0};
  hipError_t err = hipDeviceGetPCIBusId(busId, sizeof(busId), deviceId);
  if (err != hipSuccess) {
    MORI_IO_WARN("Failed to query PCI bus id for device {}: {}", deviceId, hipGetErrorString(err));
    return "";
  }
  std::string result(busId);
  for (auto& c : result) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return result;
}

bool IsAutoXgmiEnabled() {
  const char* v = std::getenv("MORI_DISABLE_AUTO_XGMI");
  return v != nullptr && v[0] == '0';
}

int DetectNumaNode(void* addr) {
#if defined(SYS_get_mempolicy)
  int node = -1;
  long rc = syscall(SYS_get_mempolicy, &node, nullptr, 0,
                    reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(addr)),
                    MPOL_F_NODE | MPOL_F_ADDR);
  return rc == 0 ? node : -1;
#else
  (void)addr;
  return -1;
#endif
}

uint64_t SumSizes(const SizeVec& sizes) {
  uint64_t total = 0;
  for (size_t n : sizes) total += n;
  return total;
}

// The bytes of a strided batch: entry k is rows[k] rows of sizes[k] bytes.
uint64_t SumStridedSizes(const SizeVec& sizes, const SizeVec& rows) {
  uint64_t total = 0;
  for (size_t k = 0; k < sizes.size(); ++k) total += static_cast<uint64_t>(sizes[k]) * rows[k];
  return total;
}

}  // namespace

/* ---------------------------------------------------------------------------------------------- */
/*                                         IOEngineSession                                        */
/* ---------------------------------------------------------------------------------------------- */
TransferUniqueId IOEngineSession::AllocateTransferUniqueId() {
  return engine->AllocateTransferUniqueId();
}

void IOEngineSession::Read(size_t localOffset, size_t remoteOffset, size_t size,
                           TransferStatus* status, TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Session read");
  status->StartMeter(flow, IoOp::kRead, size);
  backendSess->Read(localOffset, remoteOffset, size, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Session read error {} message {}", status->CodeUint32(),
                       status->Message());
  }
}

void IOEngineSession::Write(size_t localOffset, size_t remoteOffset, size_t size,
                            TransferStatus* status, TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Session write");
  status->StartMeter(flow, IoOp::kWrite, size);
  backendSess->Write(localOffset, remoteOffset, size, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Session write error {} message {}", status->CodeUint32(),
                       status->Message());
  }
  return;
}

void IOEngineSession::BatchRead(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                const SizeVec& sizes, TransferStatus* status, TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Session batch read");
  status->StartMeter(flow, IoOp::kRead, flow != nullptr ? SumSizes(sizes) : 0);
  backendSess->BatchRead(localOffsets, remoteOffsets, sizes, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Session batch read error {} message {}", status->CodeUint32(),
                       status->Message());
  }
}

void IOEngineSession::BatchWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                 const SizeVec& sizes, TransferStatus* status,
                                 TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  // ADDITIVE (MORI_ROCTX=1): brackets the host write dispatch for this transfer.
  mori::io::MoriRoctxRange _mori_roctx_("mori.io.session_batch_write", static_cast<uint64_t>(id));
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Session batch write");
  status->StartMeter(flow, IoOp::kWrite, flow != nullptr ? SumSizes(sizes) : 0);
  backendSess->BatchWrite(localOffsets, remoteOffsets, sizes, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Session batch write error {} message {}", status->CodeUint32(),
                       status->Message());
  }
}

bool IOEngineSession::Alive() { return backendSess->Alive(); }

/* ---------------------------------------------------------------------------------------------- */
/*                                            IOEngine                                            */
/* ---------------------------------------------------------------------------------------------- */

IOEngine::IOEngine(EngineKey key, IOEngineConfig config) : config(config) {
  // Initialize descriptor
  desc.key = key;
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  desc.nodeId = mori::ResolveNodeId(hostname);
  desc.hostname = std::string(hostname);
  desc.metricsHost = mori::metrics::HostId();
  desc.host = config.host;
  desc.port = config.port;
  desc.pid = static_cast<int>(getpid());
  desc.incarnation = NewIncarnation();
  // RAS starts with the process's first engine. Built out, disabled, or failed to start, it
  // returns nullptr and the engine advertises no RAS endpoint.
  if (ras::RasRuntime* rt =
          ras::RasRuntime::EnsureStarted({desc.nodeId, desc.hostname, desc.host, desc.pid})) {
    ras::RasEndpoint ep = rt->Endpoint();
    desc.ras = RasDesc{ep.host, ep.port, ep.token, ep.uuid.hi, ep.uuid.lo};
    rt->Enqueue(ras::EngineRegistered{desc.key});
  }
  if (internal::IoMetrics* metrics = internal::IoMetrics::Get()) metrics->EnsureRegistered();
  MORI_IO_INFO("Create engine key {} node_id {} hostname {}", key, desc.nodeId, hostname);
}

IOEngine::~IOEngine() {
  if (ras::RasRuntime* rt = ras::RasRuntime::Get()) rt->Enqueue(ras::EngineUnregistered{desc.key});
}

void IOEngine::CreateBackend(BackendType type, const BackendConfig& beConfig) {
  std::unique_lock<std::shared_mutex> backendsGuard(backendsMu_);
  std::vector<BackendType> existing;
  for (const auto& it : backends) existing.push_back(it.first);
  CreateBackendLocked(type, beConfig);
  // Memory registered before this call goes to the backends it added (an RDMA backend may
  // add XGMI too), as RegisterMemory gives later memory to every backend.
  for (auto& it : backends) {
    if (std::find(existing.begin(), existing.end(), it.first) != existing.end()) continue;
    for (auto& mem : mems_) it.second->RegisterMemory(mem.second);
  }
}

void IOEngine::CreateBackendLocked(BackendType type, const BackendConfig& beConfig) {
  if (sim::IsEnabled()) {
    CreateSimBackend(type, beConfig);
    return;
  }

  if (backends.find(type) != backends.end()) {
    MORI_IO_WARN("Backend type {} already exists, skip duplicate creation",
                 static_cast<uint32_t>(type));
    return;
  }

  if (type == BackendType::RDMA) {
    if (!RdmaBackend::HasActiveDevices()) {
      if (!IsAutoXgmiEnabled()) {
        throw std::runtime_error(
            "no active RDMA device on this host; "
            "set MORI_DISABLE_AUTO_XGMI=0 to enable XGMI-only fallback");
      }

      if (!SupportsXgmiBackendByP2P()) {
        throw std::runtime_error(
            "no active RDMA device and no usable GPU P2P; cannot create any backend");
      }

      desc.port = internal::kXgmiOnlyFallbackPlaceholderPort;
      this->config.port = internal::kXgmiOnlyFallbackPlaceholderPort;

      if (backends.find(BackendType::XGMI) != backends.end()) {
        InvalidateRouteCache();
        return;
      }

      MORI_IO_WARN("No active RDMA device; falling back to XGMI-only mode (port={})",
                   internal::kXgmiOnlyFallbackPlaceholderPort);

      XgmiBackendConfig xgmiConfig{};
      auto backend = std::make_unique<XgmiBackend>(desc.key, config, xgmiConfig);
      backends.insert({BackendType::XGMI, std::move(backend)});
      InvalidateRouteCache();
      CaptureBackendDesc(BackendType::XGMI);
      return;
    }

    if (config.port == internal::kXgmiOnlyFallbackPlaceholderPort) {
      throw std::runtime_error(
          "IOEngineConfig.port=" + std::to_string(internal::kXgmiOnlyFallbackPlaceholderPort) +
          " is reserved as XGMI-only fallback sentinel");
    }

    auto backend = std::make_unique<RdmaBackend>(desc.key, config,
                                                 static_cast<const RdmaBackendConfig&>(beConfig));

    if (config.port == 0) {
      auto bound_port_opt = backend->GetListenPort();
      if (!bound_port_opt.has_value() || bound_port_opt.value() == 0) {
        MORI_IO_ERROR("IOEngine key {} failed to retrieve bound port after RDMA backend init",
                      desc.key);
        assert(false && "Failed to retrieve bound port after RDMA backend init");
      } else {
        uint16_t bound_port = bound_port_opt.value();
        if (bound_port == internal::kXgmiOnlyFallbackPlaceholderPort) {
          throw std::runtime_error("RDMA control-plane bound to sentinel port " +
                                   std::to_string(bound_port));
        }
        desc.port = bound_port;
        this->config.port = bound_port;
        MORI_IO_INFO("IOEngine key {} bound ephemeral port {}", desc.key, bound_port);
      }
    }

    backends.insert({type, std::move(backend)});
    InvalidateRouteCache();
    CaptureBackendDesc(type);
    EnsureXgmiBackendCreatedIfSupported();
  } else if (type == BackendType::XGMI) {
    auto backend = std::make_unique<XgmiBackend>(desc.key, config,
                                                 static_cast<const XgmiBackendConfig&>(beConfig));
    backends.insert({type, std::move(backend)});
    InvalidateRouteCache();
    CaptureBackendDesc(type);
  } else if (type == BackendType::FABRIC) {
    auto backend = std::make_unique<FabricBackend>(
        desc.key, config, static_cast<const FabricBackendConfig&>(beConfig));
    backends.insert({type, std::move(backend)});
    InvalidateRouteCache();
    CaptureBackendDesc(type);
  } else if (type == BackendType::OFI) {
#ifdef MORI_USE_LIBFABRIC
    const auto& ofiCfg = static_cast<const OfiBackendConfig&>(beConfig);
    auto be = std::make_unique<OfiBackend>(desc.key, config, ofiCfg);
    // OFI carries peer addresses inline in EngineDesc; no control-plane port.
    backends.insert({type, std::move(be)});
    InvalidateRouteCache();
    CaptureBackendDesc(type);
#else
    throw std::runtime_error("MORI was built without libfabric support (MORI_USE_LIBFABRIC=OFF)");
#endif
  } else if (type == BackendType::TCP) {
    throw std::runtime_error(
        "TCP backend is only available in simulation mode (MORI_IO_SIM_ENABLE=1)");
  } else {
    assert(false && "not implemented");
  }
  MORI_IO_INFO("Create backend type {}", static_cast<uint32_t>(type));
}

void IOEngine::CreateSimBackend(BackendType requested, const BackendConfig& beConfig) {
  BackendType type = sim::ResolveBackendType(requested);
  if (type != BackendType::RDMA && type != BackendType::TCP && type != BackendType::XGMI) {
    throw std::runtime_error("MORI_IO_SIM_ENABLE supports RDMA, TCP and XGMI backends, not " +
                             sim::BackendTypeName(type));
  }
  if (backends.find(type) != backends.end()) {
    MORI_IO_WARN("Simulated backend type {} already exists, skip duplicate creation",
                 sim::BackendTypeName(type));
    return;
  }
  // Both serve their control plane on the engine port, so one engine can only have one of them.
  for (BackendType other : {BackendType::RDMA, BackendType::TCP}) {
    if (type != BackendType::XGMI && other != type && backends.count(other) != 0) {
      throw std::runtime_error("Simulated " + sim::BackendTypeName(type) +
                               " cannot be added to an engine that has simulated " +
                               sim::BackendTypeName(other) +
                               "; use MORI_IO_SIM_BACKEND to choose the network instead");
    }
  }

  std::optional<RdmaBackendConfig> rdmaConfig;
  if (requested == BackendType::RDMA) {
    rdmaConfig = ResolveRdmaBackendConfig(static_cast<const RdmaBackendConfig&>(beConfig));
  }
  bool enableNotification = rdmaConfig ? rdmaConfig->enableNotification : true;
  auto backend = std::make_unique<SimBackend>(type, desc, config, enableNotification);

  // RDMA timing depends on the QP and worker counts, so a catalog entry measured with other
  // counts is only an approximation.
  const sim::LinkProfile& profile = backend->Profile();
  if (type == BackendType::RDMA && rdmaConfig &&
      ((profile.measuredQpPerTransfer > 0 &&
        profile.measuredQpPerTransfer != rdmaConfig->qpPerTransfer) ||
       (profile.measuredNumWorkerThreads > 0 &&
        profile.measuredNumWorkerThreads != rdmaConfig->numWorkerThreads))) {
    MORI_IO_WARN(
        "Simulated RDMA timing from {} was measured with qp_per_transfer={} num_worker_threads={}, "
        "this engine uses {} and {}",
        profile.source, profile.measuredQpPerTransfer, profile.measuredNumWorkerThreads,
        rdmaConfig->qpPerTransfer, rdmaConfig->numWorkerThreads);
  }

  if (requested == BackendType::RDMA && type == BackendType::XGMI) {
    // Same engine desc as the XGMI-only fallback taken on a host without RDMA devices.
    desc.port = internal::kXgmiOnlyFallbackPlaceholderPort;
    config.port = internal::kXgmiOnlyFallbackPlaceholderPort;
  } else if (auto port = backend->GetListenPort(); port.has_value() && config.port == 0) {
    desc.port = *port;
    config.port = *port;
  }

  backends.insert({type, std::move(backend)});
  InvalidateRouteCache();
  CaptureBackendDesc(type);
  MORI_IO_INFO("Create simulated backend type {} (requested {})", sim::BackendTypeName(type),
               sim::BackendTypeName(requested));
  if (type == BackendType::RDMA) EnsureXgmiBackendCreatedIfSupported();
}

bool IOEngine::SupportsXgmiBackendByP2P() const {
  // Simulated GPUs on one node are all peers of each other.
  if (sim::IsEnabled()) return true;

  int numDevices = 0;
  hipError_t err = hipGetDeviceCount(&numDevices);
  if (err != hipSuccess) {
    MORI_IO_WARN("XGMI probe skipped: hipGetDeviceCount failed: {}", hipGetErrorString(err));
    return false;
  }

  if (numDevices <= 0) {
    MORI_IO_INFO("XGMI probe skipped: no GPU device found");
    return false;
  }

  if (numDevices == 1) {
    MORI_IO_INFO("XGMI probe succeeded with single GPU device");
    return true;
  }

  for (int src = 0; src < numDevices; ++src) {
    for (int dst = 0; dst < numDevices; ++dst) {
      if (src == dst) continue;
      int canAccess = 0;
      err = hipDeviceCanAccessPeer(&canAccess, src, dst);
      if (err != hipSuccess) {
        MORI_IO_WARN("XGMI probe cannot query P2P from device {} to {}: {}", src, dst,
                     hipGetErrorString(err));
        continue;
      }
      if (canAccess != 0) {
        MORI_IO_INFO("XGMI probe succeeded: P2P is available between GPU {} and {}", src, dst);
        return true;
      }
    }
  }

  MORI_IO_INFO("XGMI probe skipped: no GPU peer access found");
  return false;
}

void IOEngine::EnsureXgmiBackendCreatedIfSupported() {
  if (!IsAutoXgmiEnabled()) {
    const char* disableAutoXgmi = std::getenv("MORI_DISABLE_AUTO_XGMI");
    if (disableAutoXgmi != nullptr && disableAutoXgmi[0] != '\0' && disableAutoXgmi[0] != '0') {
      MORI_IO_INFO("Auto XGMI creation is disabled by MORI_DISABLE_AUTO_XGMI");
    }
    return;
  }

  MORI_IO_INFO("Auto XGMI creation is enabled by MORI_DISABLE_AUTO_XGMI=0");

  if (backends.find(BackendType::XGMI) != backends.end()) {
    return;
  }

  if (!SupportsXgmiBackendByP2P()) {
    return;
  }

  try {
    std::unique_ptr<Backend> backend;
    if (sim::IsEnabled()) {
      backend = std::make_unique<SimBackend>(BackendType::XGMI, desc, config, false);
    } else {
      XgmiBackendConfig xgmiConfig{};
      backend = std::make_unique<XgmiBackend>(desc.key, config, xgmiConfig);
    }
    backends.insert({BackendType::XGMI, std::move(backend)});
    InvalidateRouteCache();
    CaptureBackendDesc(BackendType::XGMI);
    MORI_IO_INFO("Auto-created XGMI backend after RDMA initialization");
  } catch (const std::exception& e) {
    MORI_IO_WARN("Auto-create XGMI backend failed: {}", e.what());
  } catch (...) {
    MORI_IO_WARN("Auto-create XGMI backend failed due to unknown error");
  }
}

void IOEngine::RemoveBackend(BackendType type) {
  std::unique_lock<std::shared_mutex> backendsGuard(backendsMu_);
  backends.erase(type);
  desc.backendDescs.erase(type);
  InvalidateRouteCache();
}

EngineDesc IOEngine::GetEngineDesc() const {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  return desc;
}

void IOEngine::CaptureBackendDesc(BackendType type) {
  auto it = backends.find(type);
  if (it != backends.end()) {
    desc.backendDescs[type] = it->second->GetEngineDescBlob();
  }
}

namespace {

// False when the two descriptions of a key cannot be of one process.
bool SameProcess(const EngineDesc& a, const EngineDesc& b) {
  if (a.incarnation != 0 && b.incarnation != 0) return a.incarnation == b.incarnation;
  // One is from an engine older than the incarnation: what stays fixed while a process
  // lives. Not the port, set when the RDMA backend is created, nor the backend descriptors,
  // which grow as backends are created.
  return a.nodeId == b.nodeId && a.hostname == b.hostname && a.host == b.host && a.pid == b.pid &&
         a.ras == b.ras;
}

}  // namespace

IOEngine::RegistrationGuard::RegistrationGuard(IOEngine* engine, const EngineKey& key)
    : engine_(engine), key_(key) {
  {
    std::lock_guard<std::mutex> lock(engine_->remoteEnginesMu_);
    std::shared_ptr<std::mutex>& mu = engine_->registrationMu_[key_];
    if (!mu) mu = std::make_shared<std::mutex>();
    mu_ = mu;
  }
  mu_->lock();
}

IOEngine::RegistrationGuard::~RegistrationGuard() {
  mu_->unlock();
  // Guards take and give up their copy under remoteEnginesMu_, so a count of one here means
  // the map holds the only one: no thread holds the key's lock or waits for it.
  std::lock_guard<std::mutex> lock(engine_->remoteEnginesMu_);
  mu_.reset();
  auto it = engine_->registrationMu_.find(key_);
  if (it != engine_->registrationMu_.end() && it->second.use_count() == 1) {
    engine_->registrationMu_.erase(it);
  }
}

void IOEngine::RegisterRemoteEngine(const EngineDesc& remote) {
  RegistrationGuard keyGuard(this, remote.key);
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  std::optional<EngineDesc> replaced;
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu_);
    auto it = remoteEngines_.find(remote.key);
    if (it != remoteEngines_.end() && !SameProcess(it->second, remote)) replaced = it->second;
  }
  if (replaced.has_value()) {
    // The connections, memory regions and mappings kept for the key are the old process's.
    MORI_IO_WARN(
        "Remote engine {} is registered again for another process ({}:{} pid {}, was {}:{} pid "
        "{}) without being deregistered; deregistering the old one first",
        remote.key, remote.host, remote.port, remote.pid, replaced->host, replaced->port,
        replaced->pid);
    DeregisterRemoteEngineLocked(*replaced);
  }
  for (auto& it : backends) {
    it.second->RegisterRemoteEngine(remote);
  }
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu_);
    remoteEngines_[remote.key] = remote;
  }
  {
    // Before the cache is cleared: the next route to this engine looks it up.
    std::lock_guard<std::mutex> lock(remoteHostsMu);
    remoteHosts[remote.key] = remote.MetricsHost();
  }
  InvalidateRouteCache();
  if (ras::RasRuntime* rt = ras::RasRuntime::Get()) {
    const RasDesc& r = remote.ras;
    rt->Enqueue(ras::PeerAdded{desc.key, remote.key, remote.nodeId, remote.hostname, remote.pid,
                               ras::RasEndpoint{r.host, r.port, r.token, {r.uuidHi, r.uuidLo}}});
  }
  MORI_IO_INFO("Register remote engine {} node_id {} hostname {}", remote.key.c_str(),
               remote.nodeId.c_str(), remote.hostname.c_str());
}

void IOEngine::DeregisterRemoteEngine(const EngineDesc& remote) {
  RegistrationGuard keyGuard(this, remote.key);
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu_);
    auto it = remoteEngines_.find(remote.key);
    if (it != remoteEngines_.end() && !SameProcess(it->second, remote)) {
      // The key was registered over since: this is a late cleanup of the old process, and
      // the backends' state for the key is the new one's.
      MORI_IO_WARN(
          "Not deregistering remote engine {} for {}:{} pid {}: the key is registered for "
          "another process ({}:{} pid {})",
          remote.key, remote.host, remote.port, remote.pid, it->second.host, it->second.port,
          it->second.pid);
      return;
    }
  }
  DeregisterRemoteEngineLocked(remote);
}

void IOEngine::DeregisterRemoteEngineLocked(const EngineDesc& remote) {
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu_);
    remoteEngines_.erase(remote.key);
  }
  for (auto& it : backends) {
    it.second->DeregisterRemoteEngine(remote);
  }
  {
    std::lock_guard<std::mutex> lock(remoteHostsMu);
    remoteHosts.erase(remote.key);
  }
  InvalidateRouteCache();
  if (ras::RasRuntime* rt = ras::RasRuntime::Get()) {
    rt->Enqueue(ras::PeerRemoved{desc.key, remote.key});
  }
  MORI_IO_INFO("Deregister remote engine {}", remote.key.c_str());
}

FenceResult IOEngine::FenceRemoteEngine(const EngineKey& remote) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  FenceResult total;
  std::string unsupported;
  for (auto& it : backends) {
    FenceResult part = it.second->FenceRemoteEngine(remote);
    if (!part.supported) {
      // Skipped: it has no path from the peer. One with a path it cannot cut (XGMI, OFI,
      // fabric) reports it as a failed endpoint instead, which keeps the result not ok.
      continue;
    }
    total.supported = true;
    total.endpointsFenced += part.endpointsFenced;
    total.endpointsFailed += part.endpointsFailed;
    total.transfersFailed += part.transfersFailed;
    total.peerKnown = total.peerKnown || part.peerKnown;
    if (!part.message.empty()) {
      if (!total.message.empty()) total.message += "; ";
      total.message += part.message;
    }
  }
  if (total.supported && !total.peerKnown) {
    if (!total.message.empty()) total.message += "; ";
    total.message += "no connection with engine " + remote +
                     " was ever seen and it is not registered: is the key right?";
  }
  MORI_IO_INFO(
      "Fence remote engine {}: supported={} known={} fenced={} failed={} transfers_failed={}",
      remote.c_str(), total.supported, total.peerKnown, total.endpointsFenced,
      total.endpointsFailed, total.transfersFailed);
  return total;
}

bool IOEngine::UnfenceRemoteEngine(const EngineKey& remote) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  bool wasFenced = false;
  for (auto& it : backends) {
    wasFenced = it.second->UnfenceRemoteEngine(remote) || wasFenced;
  }
  MORI_IO_INFO("Unfence remote engine {}: was_fenced={}", remote.c_str(), wasFenced);
  return wasFenced;
}

MemoryDesc IOEngine::RegisterMemory(void* data, size_t size, int device, MemoryLocationType loc) {
  MemoryDesc memDesc;
  memDesc.engineKey = desc.key;
  memDesc.id = nextMemUid.fetch_add(1, std::memory_order_relaxed);
  memDesc.deviceId = device;
  if (loc == MemoryLocationType::GPU) {
    memDesc.deviceBusId = sim::IsEnabled() ? "sim:" + SimGpuName(device) : QueryDeviceBusId(device);
    // Only the host that has the GPU can work this out; a simulated GPU is its ordinal.
    memDesc.gpuIndex = sim::IsEnabled()
                           ? device
                           : mori::metrics::PhysicalGpuIndexForPciCached(memDesc.deviceBusId);
  }
  memDesc.data = reinterpret_cast<uintptr_t>(data);
  memDesc.size = size;
  memDesc.loc = loc;
  if (loc == MemoryLocationType::CPU && data != nullptr) {
    memDesc.numaNode = DetectNumaNode(data);
  }
  if (sim::IsEnabled()) sim::PlaceMemory(memDesc);

  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (auto& it : backends) {
    it.second->RegisterMemory(memDesc);
  }
  {
    std::lock_guard<std::mutex> lock(memsMu_);
    mems_[memDesc.id] = memDesc;
  }
  MORI_IO_TRACE("Register memory address {} size {} device {} loc {} with id {}", data, size,
                device, static_cast<uint32_t>(loc), memDesc.id);
  return memDesc;
}

MemoryDesc IOEngine::RegisterFabricMemory(void* data, size_t size, int device,
                                          const MemoryDesc& exported) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  auto backend = backends.find(BackendType::FABRIC);
  if (backends.size() != 1 || backend == backends.end() || data == nullptr || size == 0)
    throw std::invalid_argument("adopted memory requires a FABRIC-only engine and valid local VA");
  if (size > exported.size ||
      std::all_of(exported.fabricHandle.begin(), exported.fabricHandle.end(),
                  [](char b) { return b == 0; }))
    throw std::invalid_argument(
        "adopted memory requires a FABRIC token covering the requested range");
  MemoryDesc memory = exported;
  memory.engineKey = desc.key;
  memory.id = nextMemUid.fetch_add(1, std::memory_order_relaxed);
  memory.deviceId = device;
  memory.deviceBusId = QueryDeviceBusId(device);
  memory.gpuIndex = mori::metrics::PhysicalGpuIndexForPciCached(memory.deviceBusId);
  memory.data = reinterpret_cast<uintptr_t>(data);
  memory.size = size;
  memory.loc = MemoryLocationType::GPU;
  backend->second->RegisterMemory(memory);
  {
    std::lock_guard<std::mutex> lock(memsMu_);
    mems_[memory.id] = memory;
  }
  return memory;
}

void IOEngine::DeregisterMemory(const MemoryDesc& desc) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (auto& it : backends) {
    it.second->DeregisterMemory(desc);
  }
  {
    std::lock_guard<std::mutex> lock(memsMu_);
    mems_.erase(desc.id);
  }
  MORI_IO_TRACE("Deregister memory {} at address {}", desc.id, desc.data);
}

TransferUniqueId IOEngine::AllocateTransferUniqueId() {
  TransferUniqueId id = nextTransferUid.fetch_add(1, std::memory_order_relaxed);
  MORI_IO_TRACE("Allocate transfer uid {}", id);
  return id;
}

IoFlowCounters* IOEngine::ResolveFlow(BackendType type, const MemoryDesc& local,
                                      const MemoryDesc& remote) {
  internal::IoMetrics* metrics = internal::IoMetrics::Get();
  if (metrics == nullptr) return nullptr;

  // The `gpu` label of one end: the physical GPU index, "cpu" for host memory.
  auto gpuLabel = [](const MemoryDesc& mem) {
    return mem.loc == MemoryLocationType::GPU
               ? mori::metrics::GpuLabel(mem.gpuIndex, mem.deviceBusId)
               : std::string("cpu");
  };
  IoFlowIdentity id;
  id.backend = sim::BackendTypeName(type);  // "XGMI" -> "xgmi"
  std::transform(id.backend.begin(), id.backend.end(), id.backend.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  id.localGpu = gpuLabel(local);
  id.remoteGpu = gpuLabel(remote);
  std::string remoteHostname;
  if (remote.engineKey == desc.key) {
    remoteHostname = desc.MetricsHost();
  } else {
    std::lock_guard<std::mutex> lock(remoteHostsMu);
    auto it = remoteHosts.find(remote.engineKey);
    if (it != remoteHosts.end()) remoteHostname = it->second;
  }
  id.remoteHost = metrics->HostLabel(remoteHostname);
  return metrics->Flow(id);
}

Backend* IOEngine::SelectBackend(const MemoryDesc& local, const MemoryDesc& remote,
                                 IoFlowCounters** flow) {
  if (flow != nullptr) *flow = nullptr;
  if (backends.empty()) {
    return nullptr;
  }
  auto cacheRoute = [&](const RouteCacheKey& key, BackendType type) {
    RouteEntry entry{type, ResolveFlow(type, local, remote)};
    UpdateRouteCache(key, entry);
    if (flow != nullptr) *flow = entry.flow;
  };

  RouteCacheKey routeKey{remote.engineKey, local.loc, remote.loc, local.deviceId,
                         remote.deviceId,  local.id,  remote.id};

  if (auto cached = QueryRouteCache(routeKey); cached.has_value()) {
    auto cachedBackend = backends.find(cached->type);
    if (cachedBackend != backends.end() && cachedBackend->second->CanHandle(local, remote)) {
      if (flow != nullptr) *flow = cached->flow;
      return cachedBackend->second.get();
    }
  }

  auto xgmiIt = backends.find(BackendType::XGMI);
  bool isIntraNodeCapable = xgmiIt != backends.end() && xgmiIt->second->CanHandle(local, remote);
  // For intra-node GPU transfers, prefer XGMI when it can handle this pair.
  if (isIntraNodeCapable) {
    cacheRoute(routeKey, BackendType::XGMI);
    return xgmiIt->second.get();
  }

  // Next prefer FABRIC: cross-node GPU pairs in the same scale-up domain (vPOD)
  // reachable over the UALink super-node fabric, which is faster than RDMA.
  std::string fabricReason;
  auto fabricIt = backends.find(BackendType::FABRIC);
  if (fabricIt != backends.end()) {
    fabricReason = fabricIt->second->RejectReason(local, remote);
    if (fabricReason.empty()) {
      cacheRoute(routeKey, BackendType::FABRIC);
      return fabricIt->second.get();
    }
  }

  for (auto type : {BackendType::RDMA, BackendType::OFI, BackendType::TCP}) {
    auto it = backends.find(type);
    if (it != backends.end() && it->second->CanHandle(local, remote)) {
      cacheRoute(routeKey, type);
      if (!fabricReason.empty()) {
        MORI_IO_INFO("FABRIC not used for local mem {} -> engine {} mem {}: {}; using {}", local.id,
                     remote.engineKey, remote.id, fabricReason, sim::BackendTypeName(type));
      }
      return it->second.get();
    }
  }

  // No backend can handle this pair (e.g. cross-node under XGMI-only fallback).
  return nullptr;
}

void IOEngine::InvalidateRouteCache() {
  std::unique_lock<std::shared_mutex> lock(routeCacheMu);
  routeCache.clear();
}

void IOEngine::UpdateRouteCache(const RouteCacheKey& key, RouteEntry entry) {
  std::unique_lock<std::shared_mutex> lock(routeCacheMu);
  routeCache[key] = entry;
}

std::optional<IOEngine::RouteEntry> IOEngine::QueryRouteCache(const RouteCacheKey& key) const {
  std::shared_lock<std::shared_mutex> lock(routeCacheMu);
  auto it = routeCache.find(key);
  if (it == routeCache.end()) {
    return std::nullopt;
  }
  return it->second;
}

#define SELECT_BACKEND_AND_RETURN_IF_NONE(local, remote, status, backend) \
  backend = SelectBackend(local, remote, &flow);                          \
  if (backend == nullptr) {                                               \
    const std::string reason = NoBackendReason(backends, local, remote);  \
    if (status != nullptr) {                                              \
      status->Update(StatusCode::ERR_BAD_STATE, reason);                  \
    }                                                                     \
    MORI_IO_ERROR("{}", reason);                                          \
    return;                                                               \
  }

void IOEngine::Read(const MemoryDesc& localDest, size_t localOffset, const MemoryDesc& remoteSrc,
                    size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Engine read");
  sim::PostTimeScope postTime;  // before the lock: it sleeps after the lock is released
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  Backend* backend = nullptr;
  IoFlowCounters* flow = nullptr;
  SELECT_BACKEND_AND_RETURN_IF_NONE(localDest, remoteSrc, status, backend);
  // Before the backend sees it: a backend may finish the transfer in this call.
  status->StartMeter(flow, IoOp::kRead, size);
  backend->Read(localDest, localOffset, remoteSrc, remoteOffset, size, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Engine read error {} message {}", status->CodeUint32(),
                       status->Message());
  }
}

void IOEngine::Write(const MemoryDesc& localSrc, size_t localOffset, const MemoryDesc& remoteDest,
                     size_t remoteOffset, size_t size, TransferStatus* status,
                     TransferUniqueId id) {
  MORI_IO_FUNCTION_TIMER;
  std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
  internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Engine write");
  sim::PostTimeScope postTime;  // before the lock: it sleeps after the lock is released
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  Backend* backend = nullptr;
  IoFlowCounters* flow = nullptr;
  SELECT_BACKEND_AND_RETURN_IF_NONE(localSrc, remoteDest, status, backend);
  status->StartMeter(flow, IoOp::kWrite, size);
  backend->Write(localSrc, localOffset, remoteDest, remoteOffset, size, status, id);
  if (status->Failed()) {
    LogTransferFailure(diagnostics, "Engine write error {} message {}", status->CodeUint32(),
                       status->Message());
  }
}

void IOEngine::BatchRead(const MemDescVec& localDest, const BatchSizeVec& localOffsets,
                         const MemDescVec& remoteSrc, const BatchSizeVec& remoteOffsets,
                         const BatchSizeVec& sizes, TransferStatusPtrVec& status,
                         TransferUniqueIdVec& ids) {
  MORI_IO_FUNCTION_TIMER;
  size_t batchSize = localDest.size();
  assert(batchSize == remoteSrc.size());
  assert(batchSize == localOffsets.size());
  assert(batchSize == remoteOffsets.size());
  assert(batchSize == sizes.size());
  assert(batchSize == status.size());
  assert(batchSize == ids.size());

  sim::PostTimeScope postTime;  // before the lock: it sleeps after the lock is released
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (size_t i = 0; i < batchSize; i++) {
    std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
    internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Engine batch read");
    Backend* backend = nullptr;
    IoFlowCounters* flow = nullptr;
    SELECT_BACKEND_AND_RETURN_IF_NONE(localDest[i], remoteSrc[i], status[i], backend);
    status[i]->StartMeter(flow, IoOp::kRead, flow != nullptr ? SumSizes(sizes[i]) : 0);
    backend->BatchRead(localDest[i], localOffsets[i], remoteSrc[i], remoteOffsets[i], sizes[i],
                       status[i], ids[i]);
    if (status[i]->Failed()) {
      LogTransferFailure(diagnostics, "Engine batch read error {} message {}",
                         status[i]->CodeUint32(), status[i]->Message());
    }
  }
}

void IOEngine::BatchReadStrided(const MemDescVec& localDest, const BatchSizeVec& localOffsets,
                                const MemDescVec& remoteSrc, const BatchSizeVec& remoteOffsets,
                                const BatchSizeVec& sizes, const BatchSizeVec& rows,
                                const BatchSizeVec& localPitches, const BatchSizeVec& remotePitches,
                                TransferStatusPtrVec& status, TransferUniqueIdVec& ids) {
  MORI_IO_FUNCTION_TIMER;
  size_t batchSize = localDest.size();
  if (remoteSrc.size() != batchSize || localOffsets.size() != batchSize ||
      remoteOffsets.size() != batchSize || sizes.size() != batchSize || rows.size() != batchSize ||
      localPitches.size() != batchSize || remotePitches.size() != batchSize ||
      status.size() != batchSize || ids.size() != batchSize) {
    const char* msg = "Engine strided batch read: per-batch lists differ in length";
    MORI_IO_ERROR("{}", msg);
    for (TransferStatus* st : status) st->Update(StatusCode::ERR_INVALID_ARGS, msg);
    return;
  }

  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (size_t i = 0; i < batchSize; i++) {
    std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
    internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Engine strided batch read");
    const size_t n = sizes[i].size();
    if (localOffsets[i].size() != n || remoteOffsets[i].size() != n || rows[i].size() != n ||
        localPitches[i].size() != n || remotePitches[i].size() != n) {
      status[i]->Update(StatusCode::ERR_INVALID_ARGS,
                        "Engine strided batch read: per-entry lists differ in length");
      continue;
    }
    // HIP reads a pitch of 0 as "rows tightly packed", not as one row repeated, so XGMI would
    // copy other bytes than the row-by-row backends, and past the extent checked below.
    bool zeroPitch = false;
    for (size_t k = 0; k < n && !zeroPitch; k++) {
      zeroPitch = sizes[i][k] != 0 && rows[i][k] > 1 &&
                  (localPitches[i][k] == 0 || remotePitches[i][k] == 0);
    }
    if (zeroPitch) {
      status[i]->Update(StatusCode::ERR_INVALID_ARGS,
                        "Engine strided batch read: zero pitch for an entry of more than one row");
      continue;
    }
    // The last row of an entry ends at off + (rows - 1) * pitch + size. Checked here, against the
    // registered lengths, so that every backend rejects a stray entry alike (RDMA checks its
    // regions too, but XGMI does not).
    bool inRange = true;
    for (size_t k = 0; k < n && inRange; k++) {
      if (sizes[i][k] == 0 || rows[i][k] == 0) continue;
      inRange = StridedExtentFits(localOffsets[i][k], rows[i][k], localPitches[i][k], sizes[i][k],
                                  localDest[i].size) &&
                StridedExtentFits(remoteOffsets[i][k], rows[i][k], remotePitches[i][k], sizes[i][k],
                                  remoteSrc[i].size);
    }
    if (!inRange) {
      status[i]->Update(StatusCode::ERR_INVALID_ARGS,
                        "Engine strided batch read: length out of range");
      continue;
    }
    Backend* backend = nullptr;
    IoFlowCounters* flow = nullptr;
    SELECT_BACKEND_AND_RETURN_IF_NONE(localDest[i], remoteSrc[i], status[i], backend);
    status[i]->StartMeter(flow, IoOp::kRead,
                          flow != nullptr ? SumStridedSizes(sizes[i], rows[i]) : 0);
    backend->BatchReadWriteStrided(localDest[i], localOffsets[i], remoteSrc[i], remoteOffsets[i],
                                   sizes[i], rows[i], localPitches[i], remotePitches[i], status[i],
                                   ids[i], true);
    if (status[i]->Failed()) {
      LogTransferFailure(diagnostics, "Engine strided batch read error {} message {}",
                         status[i]->CodeUint32(), status[i]->Message());
    }
  }
}

void IOEngine::BatchWrite(const MemDescVec& localSrc, const BatchSizeVec& localOffsets,
                          const MemDescVec& remoteDest, const BatchSizeVec& remoteOffsets,
                          const BatchSizeVec& sizes, TransferStatusPtrVec& status,
                          TransferUniqueIdVec& ids) {
  MORI_IO_FUNCTION_TIMER;
  // ADDITIVE (MORI_ROCTX=1): brackets the host engine-level batch write.
  mori::io::MoriRoctxRange _mori_roctx_("mori.io.engine_batch_write");
  size_t batchSize = localSrc.size();
  assert(batchSize == remoteDest.size());
  assert(batchSize == localOffsets.size());
  assert(batchSize == remoteOffsets.size());
  assert(batchSize == sizes.size());
  assert(batchSize == status.size());
  assert(batchSize == ids.size());

  sim::PostTimeScope postTime;  // before the lock: it sleeps after the lock is released
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (size_t i = 0; i < batchSize; i++) {
    std::shared_ptr<internal::IoCallDiagnostics> diagnostics;
    internal::ScopedIoCallDiagnosticsCapture capture(&diagnostics, "Engine batch write");
    Backend* backend = nullptr;
    IoFlowCounters* flow = nullptr;
    SELECT_BACKEND_AND_RETURN_IF_NONE(localSrc[i], remoteDest[i], status[i], backend);
    status[i]->StartMeter(flow, IoOp::kWrite, flow != nullptr ? SumSizes(sizes[i]) : 0);
    backend->BatchWrite(localSrc[i], localOffsets[i], remoteDest[i], remoteOffsets[i], sizes[i],
                        status[i], ids[i]);
    if (status[i]->Failed()) {
      LogTransferFailure(diagnostics, "Engine batch write error {} message {}",
                         status[i]->CodeUint32(), status[i]->Message());
    }
  }
}

std::optional<IOEngineSession> IOEngine::CreateSession(const MemoryDesc& local,
                                                       const MemoryDesc& remote) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  IOEngineSession sess{};
  sess.engine = this;

  Backend* backend = SelectBackend(local, remote, &sess.flow);
  if (backend == nullptr) {
    MORI_IO_WARN("{}", NoBackendReason(backends, local, remote));
    return std::nullopt;
  }
  sess.backendSess.reset(backend->CreateSession(local, remote));
  if (sess.backendSess == nullptr) {
    return std::nullopt;
  }

  return sess;
}

void IOEngine::LoadScatterGatherModule(const std::string& hsacoPath) {
  std::unique_lock<std::shared_mutex> backendsGuard(backendsMu_);
  auto it = backends.find(BackendType::XGMI);
  if (it == backends.end()) return;
  // A simulated XGMI backend has no kernels to load.
  if (auto* xgmi = dynamic_cast<XgmiBackend*>(it->second.get())) {
    xgmi->LoadScatterGatherModule(hsacoPath);
  }
}

void IOEngine::LoadFabricCopyModule(const std::string& hsacoPath) {
  std::unique_lock<std::shared_mutex> backendsGuard(backendsMu_);
  auto it = backends.find(BackendType::FABRIC);
  if (it == backends.end()) return;
  if (auto* fabric = dynamic_cast<FabricBackend*>(it->second.get())) {
    fabric->LoadFabricCopyModule(hsacoPath);
  }
}

bool IOEngine::PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                        TransferStatus* status) {
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (auto& it : backends) {
    bool popped = it.second->PopInboundTransferStatus(remote, id, status);
    if (popped) return true;
  }
  return false;
}

bool IOEngine::PopPeerFailure(PeerFailureEvent* out) {
  if (out == nullptr) return false;
  std::shared_lock<std::shared_mutex> backendsGuard(backendsMu_);
  for (auto& it : backends) {
    if (it.second->PopPeerFailure(out)) return true;
  }
  return false;
}

StatusCode IOEngine::WaitAll(const std::vector<TransferStatus*>& statuses, int timeoutMs) {
  if (statuses.empty()) return StatusCode::SUCCESS;

  if (timeoutMs == 0) {
    bool anyInProgress = false;
    for (TransferStatus* status : statuses) {
      if (status == nullptr) continue;
      StatusCode rc = status->WaitFor(0);
      if (rc == StatusCode::IN_PROGRESS) {
        anyInProgress = true;
        continue;
      }
      if (rc != StatusCode::SUCCESS) return rc;
    }
    return anyInProgress ? StatusCode::IN_PROGRESS : StatusCode::SUCCESS;
  }

  if (timeoutMs < 0) {
    StatusCode firstError = StatusCode::SUCCESS;
    for (TransferStatus* status : statuses) {
      if (status == nullptr) continue;
      StatusCode rc = status->WaitFor(-1);
      if (rc != StatusCode::SUCCESS && firstError == StatusCode::SUCCESS) {
        firstError = rc;
      }
    }
    return firstError;
  }

  using Clock = std::chrono::steady_clock;
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
  StatusCode firstError = StatusCode::SUCCESS;
  for (TransferStatus* status : statuses) {
    if (status == nullptr) continue;

    const auto now = Clock::now();
    if (now >= deadline) {
      return firstError != StatusCode::SUCCESS ? firstError : StatusCode::IN_PROGRESS;
    }

    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    const int remainingMs = remaining.count() > std::numeric_limits<int>::max()
                                ? std::numeric_limits<int>::max()
                                : static_cast<int>(remaining.count());
    StatusCode rc = status->WaitFor(remainingMs);
    if (rc == StatusCode::IN_PROGRESS) {
      return firstError != StatusCode::SUCCESS ? firstError : StatusCode::IN_PROGRESS;
    }
    if (rc != StatusCode::SUCCESS && firstError == StatusCode::SUCCESS) {
      firstError = rc;
    }
  }
  return firstError;
}

}  // namespace io
}  // namespace mori
