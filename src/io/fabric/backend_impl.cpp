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
#include "src/io/fabric/backend_impl.hpp"

#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>

#include "mori/io/logging.hpp"
#include "mori/utils/hip_compat.hpp"
#include "mori/utils/hip_drain.hpp"
#include "mori/utils/host_utils.hpp"
#include "src/io/fabric/copy_plan.hpp"
#include "src/io/fabric/copy_test_hooks.hpp"
#include "src/io/fabric/sdma_copy.hpp"

namespace mori {
namespace io {
namespace fabric {
namespace {
thread_local CopyTestHooks* copyTestHooks = nullptr;
}
void SetCopyTestHooks(CopyTestHooks* hooks) { copyTestHooks = hooks; }
}  // namespace fabric
namespace {
// Provisional MI455 default: 192 CUs x 8; tune only after hardware measurements.
constexpr uint32_t kDefaultFabricCopyMaxBlocks = 1536;
uint32_t ReadFabricCopyMaxBlocks() {
  const char* value = std::getenv("MORI_IO_FABRIC_COPY_MAX_BLOCKS");
  if (!value) return kDefaultFabricCopyMaxBlocks;
  uint32_t parsed = 0;
  const char* end = value + std::strlen(value);
  auto result = std::from_chars(value, end, parsed);
  if (result.ec == std::errc{} && result.ptr == end && parsed > 0) return parsed;
  static std::once_flag warning;
  std::call_once(warning, [value]() {
    MORI_IO_WARN("FABRIC: invalid MORI_IO_FABRIC_COPY_MAX_BLOCKS='{}'; using {}", value,
                 kDefaultFabricCopyMaxBlocks);
  });
  return kDefaultFabricCopyMaxBlocks;
}

// Lowercase a PCI bus ID so HIP (may return uppercase) and sysfs (lowercase)
// spellings compare equal.
std::string NormalizeBusId(const std::string& busId) {
  std::string result = busId;
  for (auto& c : result) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return result;
}

bool IsFabricHandleEmpty(const std::array<char, kFabricHandleSize>& handle) {
  return std::all_of(handle.begin(), handle.end(), [](char c) { return c == 0; });
}

// Keep caller-visible HIP current device unchanged across MORI internals.
class ScopedHipDeviceGuard {
 public:
  ScopedHipDeviceGuard() {
    if (hipGetDevice(&originalDevice_) != hipSuccess) {
      valid_ = false;
    }
  }
  ~ScopedHipDeviceGuard() {
    if (valid_) (void)hipSetDevice(originalDevice_);
  }

 private:
  int originalDevice_{0};
  bool valid_{true};
};

// Round a user size up to the device's fabric-allocation granularity, so an
// imported handle can be reserved/mapped as a whole allocation.
size_t AlignToFabricGranularity(int device, size_t size) {
  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.requestedHandleType = hipMemHandleTypeFabricCompat;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;

  size_t gran = 0;
  hipError_t err =
      hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended);
  if (err != hipSuccess || gran == 0) {
    (void)hipGetLastError();
    gran = 2ull * 1024 * 1024;  // conservative 2 MiB fallback
  }
  return ((size + gran - 1) / gran) * gran;
}

// Deferred completion for an event-backed transfer. Mirrors the XGMI backend:
// the status polls/waits on the HIP event and finalizes exactly once.
struct TransferCompletion {
  TransferStatus* status{nullptr};
  hipEvent_t event{nullptr};
  hipStream_t stream{nullptr};
  int eventDevice{-1};
  EventPool* eventPool{nullptr};
  std::function<void()> cleanup;
  std::once_flag completionOnce;
  std::atomic<bool> completed{false};
  std::mutex eventMu;

  void FinalizeBlocking() {
    std::lock_guard<std::mutex> lock(eventMu);
    std::call_once(completionOnce, [this]() {
      hipError_t err = hipEventSynchronize(event);
      if (err == hipSuccess) {
        status->SetCode(StatusCode::SUCCESS);
      } else {
        WaitForHipStreamDrain(stream, eventDevice, "FABRIC event wait");
        status->Update(StatusCode::ERR_GPU_OP, std::string("FABRIC: hipEventSynchronize failed: ") +
                                                   hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
    });
  }

  void FinalizeNonBlocking() {
    std::lock_guard<std::mutex> lock(eventMu);
    if (completed.load(std::memory_order_acquire)) return;

    hipError_t err = hipEventQuery(event);
    if (err == hipErrorNotReady) {
      (void)hipGetLastError();
      return;
    }
    std::call_once(completionOnce, [this, err]() {
      if (err == hipSuccess) {
        status->SetCode(StatusCode::SUCCESS);
      } else {
        WaitForHipStreamDrain(stream, eventDevice, "FABRIC event query");
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("FABRIC: hipEventQuery failed: ") + hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
    });
  }
};

void ArmTransferCompletion(TransferStatus* status, hipEvent_t event, hipStream_t stream,
                           int eventDevice, EventPool* eventPool,
                           std::function<void()> cleanup = {}) {
  auto completion = std::make_shared<TransferCompletion>();
  completion->status = status;
  completion->event = event;
  completion->stream = stream;
  completion->eventDevice = eventDevice;
  completion->eventPool = eventPool;
  completion->cleanup = std::move(cleanup);
  status->SetWaitCallback([completion]() { completion->FinalizeBlocking(); });
  status->SetProgressCallback([completion]() { completion->FinalizeNonBlocking(); });
}

// Completion of a transfer the SDMA engines carry: the status polls or waits
// on the copy and settles exactly once, and never while a copy is in flight.
struct SdmaTransferCompletion {
  TransferStatus* status{nullptr};
  std::unique_ptr<fabric::SdmaCopy> copy;
  std::mutex mu;
  bool completed{false};

  void Finalize(bool blocking) {
    std::lock_guard<std::mutex> lock(mu);
    if (completed) return;
    const auto state = blocking ? copy->Wait() : copy->Poll();
    if (state == fabric::SdmaCopy::State::kPending) return;
    completed = true;
    if (state == fabric::SdmaCopy::State::kDone) {
      status->SetCode(StatusCode::SUCCESS);
    } else {
      // Nothing is in flight, and the destination is not complete. The next
      // transfers use the copy kernel.
      status->Update(StatusCode::ERR_GPU_OP, "FABRIC: SDMA copy failed: " + copy->error());
    }
  }
};

void ArmSdmaTransferCompletion(TransferStatus* status, std::unique_ptr<fabric::SdmaCopy> copy) {
  auto completion = std::make_shared<SdmaTransferCompletion>();
  completion->status = status;
  completion->copy = std::move(copy);
  status->SetWaitCallback([completion]() { completion->Finalize(true); });
  status->SetProgressCallback([completion]() { completion->Finalize(false); });
}

// Registry backing FabricMalloc / FabricFree.
struct FabricAllocation {
  hipMemGenericAllocationHandle_t handle{};
  size_t size{0};
};
std::mutex g_fabricAllocMu;
std::unordered_map<void*, FabricAllocation> g_fabricAllocs;

}  // namespace

/* ---------------------------------------------------------------------------------------------- */
/*                                  Fabric allocation helpers                                     */
/* ---------------------------------------------------------------------------------------------- */
void* FabricMalloc(size_t size, int device) {
  if (size == 0) return nullptr;

  ScopedHipDeviceGuard guard;
  if (hipSetDevice(device) != hipSuccess) {
    MORI_IO_WARN("FABRIC: FabricMalloc failed to set device {}", device);
    return nullptr;
  }

  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.requestedHandleType = hipMemHandleTypeFabricCompat;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  prop.allocFlags.gpuDirectRDMACapable = 1;

  size_t gran = 0;
  if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended) !=
          hipSuccess ||
      gran == 0) {
    MORI_IO_WARN("FABRIC: FabricMalloc granularity query failed on device {}", device);
    return nullptr;
  }
  size_t aligned = ((size + gran - 1) / gran) * gran;

  hipMemGenericAllocationHandle_t handle{};
  hipError_t err = hipMemCreate(&handle, aligned, &prop, 0);
  if (err != hipSuccess) {
    MORI_IO_WARN("FABRIC: FabricMalloc hipMemCreate failed: {}", hipGetErrorString(err));
    return nullptr;
  }

  void* ptr = nullptr;
  err = hipMemAddressReserve(&ptr, aligned, 0, 0, 0);
  if (err != hipSuccess) {
    (void)hipMemRelease(handle);
    MORI_IO_WARN("FABRIC: FabricMalloc hipMemAddressReserve failed: {}", hipGetErrorString(err));
    return nullptr;
  }
  err = hipMemMap(ptr, aligned, 0, handle, 0);
  if (err != hipSuccess) {
    (void)hipMemAddressFree(ptr, aligned);
    (void)hipMemRelease(handle);
    MORI_IO_WARN("FABRIC: FabricMalloc hipMemMap failed: {}", hipGetErrorString(err));
    return nullptr;
  }
  hipMemAccessDesc access = {};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = device;
  access.flags = hipMemAccessFlagsProtReadWrite;
  err = hipMemSetAccess(ptr, aligned, &access, 1);
  if (err != hipSuccess) {
    (void)hipMemUnmap(ptr, aligned);
    (void)hipMemAddressFree(ptr, aligned);
    (void)hipMemRelease(handle);
    MORI_IO_WARN("FABRIC: FabricMalloc hipMemSetAccess failed: {}", hipGetErrorString(err));
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(g_fabricAllocMu);
    g_fabricAllocs[ptr] = {handle, aligned};
  }
  MORI_IO_TRACE("FABRIC: FabricMalloc device={} size={} aligned={} ptr={}", device, size, aligned,
                ptr);
  return ptr;
}

void FabricFree(void* ptr) {
  if (ptr == nullptr) return;
  FabricAllocation alloc;
  {
    std::lock_guard<std::mutex> lock(g_fabricAllocMu);
    auto it = g_fabricAllocs.find(ptr);
    if (it == g_fabricAllocs.end()) {
      MORI_IO_WARN("FABRIC: FabricFree unknown pointer {}", ptr);
      return;
    }
    alloc = it->second;
    g_fabricAllocs.erase(it);
  }
  (void)hipMemUnmap(ptr, alloc.size);
  (void)hipMemRelease(alloc.handle);
  (void)hipMemAddressFree(ptr, alloc.size);
  MORI_IO_TRACE("FABRIC: FabricFree ptr={} size={}", ptr, alloc.size);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                     FabricBackendSession                                       */
/* ---------------------------------------------------------------------------------------------- */
FabricBackendSession::FabricBackendSession(const FabricBackendConfig& config, void* localAddr,
                                           void* remoteAddr, int localDevice,
                                           FabricBackend* backend, StreamPool* streamPool,
                                           EventPool* eventPool)
    : config(config),
      localAddr(localAddr),
      remoteAddr(remoteAddr),
      localDevice(localDevice),
      backend(backend),
      streamPool(streamPool),
      eventPool(eventPool) {}

void FabricBackendSession::ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                                     TransferStatus* status, TransferUniqueId id, bool isRead) {
  BatchReadWrite({localOffset}, {remoteOffset}, {size}, status, id, isRead);
}

void FabricBackendSession::BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                          const SizeVec& sizes, TransferStatus* status,
                                          TransferUniqueId id, bool isRead) {
  assert(sizes.size() == localOffsets.size());
  assert(sizes.size() == remoteOffsets.size());
  ScopedHipDeviceGuard deviceGuard;
  hipError_t err = hipSetDevice(localDevice);
  if (err != hipSuccess) {
    status->Update(StatusCode::ERR_GPU_OP,
                   std::string("FABRIC: Failed to set device: ") + hipGetErrorString(err));
    return;
  }
  const auto funcs = backend->GetFabricCopyFunctions(localDevice);
  std::vector<fabric::CopySegment> segments;
  segments.reserve(sizes.size());
  for (size_t i = 0; i < sizes.size(); ++i) {
    uint64_t local = reinterpret_cast<uintptr_t>(localAddr) + localOffsets[i];
    uint64_t remote = reinterpret_cast<uintptr_t>(remoteAddr) + remoteOffsets[i];
    segments.push_back({isRead ? remote : local, isRead ? local : remote, sizes[i]});
  }
  auto plan = fabric::PlanCopy(std::move(segments), backend->FabricCopyMaxBlocks(),
                               static_cast<bool>(funcs), isRead);
  if (!plan.error.empty()) {
    status->Update(StatusCode::ERR_GPU_OP, plan.error);
    return;
  }
  if (plan.segments.empty()) {
    status->SetCode(StatusCode::SUCCESS);
    return;
  }

  // MORI_IO_FABRIC_COPY_SDMA: the merged segments go to this GPU's SDMA engines
  // instead of its compute units. One the engines did not start is launched as
  // a kernel below; one they started and did not finish fails this transfer.
  if (backend->FabricCopySdma() && fabric::copyTestHooks == nullptr && fabric::SdmaCopyUsable()) {
    std::string sdmaError;
    if (auto copy = fabric::SdmaCopy::Submit(localDevice, plan.segments, &sdmaError,
                                             fabric::SdmaCopy::Stalled::kKeepWaiting)) {
      status->SetCode(StatusCode::IN_PROGRESS);
      ArmSdmaTransferCompletion(status, std::move(copy));
      MORI_IO_TRACE("FABRIC: Transfer issued on SDMA, id={}, segments={}, isRead={}", id,
                    plan.segments.size(), isRead);
      return;
    }
    MORI_IO_WARN("FABRIC: SDMA copy not started ({}), using the copy kernel", sdmaError);
  }

  hipStream_t stream = streamPool->GetNextStream(localDevice);
  hipEvent_t event = eventPool->GetEvent(localDevice);
  if (stream == nullptr || event == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, "FABRIC: Failed to get stream or event from pool");
    if (event != nullptr) eventPool->PutEvent(event, localDevice);
    return;
  }
  auto* hooks = fabric::copyTestHooks;
  unsigned launches = 0;
  bool submitted = false;
  auto fail = [&](const char* operation, hipError_t original) {
    std::string message =
        std::string("FABRIC: ") + operation + " failed: " + hipGetErrorString(original);
    if (submitted) {
      if (hooks) {
        ++hooks->drainCalls;
        if (hooks->onDrain) hooks->onDrain(false, stream);
      }
      hipError_t drain = hipStreamSynchronize(stream);
      if (hooks) {
        if (hooks->drainError != hipSuccess) drain = hooks->drainError;
      }
      if (drain != hipSuccess) {
        message += std::string("; hipStreamSynchronize drain failed: ") + hipGetErrorString(drain);
        WaitForHipStreamDrain(stream, localDevice, "FABRIC failed submission");
      }
      if (hooks && hooks->onDrain) hooks->onDrain(true, stream);
    }
    // Publish only after the drain, preserving the original submission error.
    status->Update(StatusCode::ERR_GPU_OP, message);
    eventPool->PutEvent(event, localDevice);
  };
  auto submit = [&](auto&& launch) {
    ++launches;
    hipError_t result = hooks && hooks->failLaunch == launches ? hooks->launchError : launch();
    if (result == hipSuccess) {
      submitted = true;
      if (hooks) ++hooks->successfulLaunches;
    }
    return result;
  };
  if (funcs) {
    for (auto& dispatch : plan.dispatches) {
      err = submit([&]() {
        return std::visit(
            [&](auto& args) {
              using Args = std::decay_t<decltype(args)>;
              hipFunction_t fn;
              if constexpr (std::is_same_v<Args, fabric::FabricCopyArgs<fabric::kSingleK>>)
                fn = funcs.single;
              else if constexpr (std::is_same_v<Args, fabric::FabricCopyArgs<fabric::kSmallK>>)
                fn = funcs.small;
              else
                fn = funcs.large;
              void* params[] = {&args};
              return hipModuleLaunchKernel(fn, dispatch.grid, 1, 1, 256, 1, 1, 0, stream, params,
                                           nullptr);
            },
            dispatch.args);
      });
      if (err != hipSuccess) {
        fail("copy launch", err);
        return;
      }
    }
  } else {
    for (const auto& seg : plan.segments) {
      err = submit([&]() {
        return hipMemcpyAsync(reinterpret_cast<void*>(seg.dst),
                              reinterpret_cast<const void*>(seg.src), seg.size, hipMemcpyDefault,
                              stream);
      });
      if (err != hipSuccess) {
        fail("hipMemcpyAsync", err);
        return;
      }
    }
  }
  err = hooks && hooks->failEventRecord ? hooks->eventError : hipEventRecord(event, stream);
  if (err != hipSuccess) {
    fail("hipEventRecord", err);
    return;
  }

  status->SetCode(StatusCode::IN_PROGRESS);
  ArmTransferCompletion(status, event, stream, localDevice, eventPool);
  MORI_IO_TRACE("FABRIC: Transfer issued, id={}, segments={}, isRead={}", id, plan.segments.size(),
                isRead);
}

bool FabricBackendSession::Alive() const { return true; }

/* ---------------------------------------------------------------------------------------------- */
/*                                         FabricBackend                                          */
/* ---------------------------------------------------------------------------------------------- */
FabricBackend::FabricBackend(EngineKey k, const IOEngineConfig& /*engConfig*/,
                             const FabricBackendConfig& beConfig)
    : myEngKey(k),
      config(beConfig),
      myPid(static_cast<int>(getpid())),
      fabricCopyMaxBlocks_(ReadFabricCopyMaxBlocks()),
      fabricCopySdma_(fabric::EnvAsks("MORI_IO_FABRIC_COPY_SDMA")) {
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  myHostname = std::string(hostname);
  myNodeId = mori::ResolveNodeId(myHostname);

  streamPool = std::make_unique<StreamPool>(config.numStreams);
  eventPool = std::make_unique<EventPool>(config.numEvents);

  MORI_IO_INFO("FABRIC: effective MORI_IO_FABRIC_COPY_MAX_BLOCKS={}", fabricCopyMaxBlocks_);
  if (fabricCopySdma_) {
    MORI_IO_INFO(
        "FABRIC: MORI_IO_FABRIC_COPY_SDMA: copies go to the SDMA engines, and to the "
        "copy kernel when those do not start one");
  }
  Initialize();

  std::stringstream ss;
  ss << config;
  MORI_IO_INFO("FabricBackend created with config: {} node_id: {} hostname: {} numDevices: {}",
               ss.str().c_str(), myNodeId.c_str(), myHostname.c_str(), numDevices);
}

FabricBackend::~FabricBackend() {
  {
    std::unique_lock<std::shared_mutex> lock(importMutex);
    for (auto& entry : importedRegions) {
      ImportedRegion& region = entry.second;
      if (region.mappedAddr != nullptr) {
        (void)hipMemUnmap(region.mappedAddr, region.size);
        (void)hipMemRelease(region.handle);
        (void)hipMemAddressFree(region.mappedAddr, region.size);
      }
    }
    importedRegions.clear();
  }

  std::lock_guard<std::mutex> lock(moduleMu_);
  ScopedHipDeviceGuard deviceGuard;
  for (const auto& loaded : fabricCopyModules_) {
    if (hipSetDevice(loaded.device) == hipSuccess) (void)hipModuleUnload(loaded.module);
  }
  fabricCopyModules_.clear();
  fabricCopyFuncs_.clear();
}

void FabricBackend::Initialize() {
  hipError_t err = hipGetDeviceCount(&numDevices);
  if (err != hipSuccess || numDevices <= 0) {
    MORI_IO_WARN("FABRIC: Failed to get device count or no devices found");
    numDevices = 0;
    return;
  }

  deviceSupportsFabric.assign(numDevices, 0);
  deviceVpodKeys.assign(numDevices, fabric::VpodKey{});

  for (int i = 0; i < numDevices; ++i) {
    char busId[32] = {0};
    if (hipDeviceGetPCIBusId(busId, sizeof(busId), i) == hipSuccess) {
      localDeviceByBusId[NormalizeBusId(std::string(busId))] = i;
    }
    deviceSupportsFabric[i] = fabric::DeviceSupportsFabric(i) ? 1 : 0;
    deviceVpodKeys[i] = fabric::ReadVpodKey(i);
    if (deviceSupportsFabric[i]) {
      const auto& key = deviceVpodKeys[i];
      MORI_IO_INFO("FABRIC: device {} supports fabric (vpod valid={} ppod_id={} vpod_id={}{})", i,
                   key.valid, key.ppodId, key.vpodId,
                   key.valid ? "" : " reason=" + key.invalidReason);
    }
  }
}

std::optional<int> FabricBackend::LookupVisibleDevice(const std::string& busId) const {
  auto it = localDeviceByBusId.find(NormalizeBusId(busId));
  if (it == localDeviceByBusId.end()) return std::nullopt;
  return it->second;
}

void FabricBackend::LoadFabricCopyModule(const std::string& hsacoPath) {
  std::lock_guard<std::mutex> lock(moduleMu_);
  // Old kernels may still be queued/running, and callers can hold copied function
  // handles outside moduleMu_. Keep every loaded generation until destruction.
  fabricCopyHsacoPath_ = hsacoPath;
  fabricCopyFuncs_.assign(numDevices, CopyFunctions{});
  MORI_IO_INFO("FABRIC: copy kernels registered from {}", hsacoPath);
}

FabricBackend::CopyFunctions FabricBackend::GetFabricCopyFunctions(int deviceId) {
  std::lock_guard<std::mutex> lock(moduleMu_);
  if (fabricCopyHsacoPath_.empty() || deviceId < 0 || deviceId >= numDevices) return {};
  if (fabricCopyFuncs_[deviceId]) return fabricCopyFuncs_[deviceId];

  ScopedHipDeviceGuard deviceGuard;
  if (hipSetDevice(deviceId) != hipSuccess) return {};
  hipModule_t module = nullptr;
  CopyFunctions funcs;
  hipError_t err = hipModuleLoad(&module, fabricCopyHsacoPath_.c_str());
  if (err == hipSuccess)
    err = hipModuleGetFunction(&funcs.single, module, "fabricCopyKernelSingle");
  if (err == hipSuccess) err = hipModuleGetFunction(&funcs.small, module, "fabricCopyKernelSmall");
  if (err == hipSuccess) err = hipModuleGetFunction(&funcs.large, module, "fabricCopyKernelLarge");
  if (err != hipSuccess) {
    MORI_IO_WARN("FABRIC: Failed to load copy kernels on device {}: {}", deviceId,
                 hipGetErrorString(err));
    if (module) (void)hipModuleUnload(module);
    return {};
  }
  fabricCopyModules_.push_back({deviceId, module});
  fabricCopyFuncs_[deviceId] = funcs;
  MORI_IO_INFO("FABRIC: Loaded single, small and large copy kernels on device {}", deviceId);
  return funcs;
}

void FabricBackend::RegisterRemoteEngine(const EngineDesc& desc) {
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  remoteEngines[desc.key] = desc;
  MORI_IO_TRACE("FABRIC: Registered remote engine {} hostname {}", desc.key, desc.hostname);
}

void FabricBackend::DeregisterRemoteEngine(const EngineDesc& desc) {
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  remoteEngines.erase(desc.key);
  MORI_IO_TRACE("FABRIC: Deregistered remote engine {}", desc.key);
}

void FabricBackend::RegisterMemory(MemoryDesc& desc) {
  if (desc.loc != MemoryLocationType::GPU) {
    MORI_IO_TRACE("FABRIC: Skipping non-GPU memory registration for id={}", desc.id);
    return;
  }

  auto reject = [&](std::string reason) {
    desc.fabricReason = std::move(reason);
    if (!IsFabricHandleEmpty(desc.fabricHandle))
      throw std::invalid_argument("FABRIC: cannot adopt exported memory: " + desc.fabricReason);
    bool first;
    {
      std::lock_guard<std::mutex> lock(registrationReasonsMu);
      first = registrationReasons.insert(desc.fabricReason).second;
    }
    if (first) {
      MORI_IO_WARN("FABRIC: memory id={} device={} size={}: {}", desc.id, desc.deviceId, desc.size,
                   desc.fabricReason);
    } else {
      MORI_IO_DEBUG("FABRIC: memory id={} device={} size={}: {}", desc.id, desc.deviceId, desc.size,
                    desc.fabricReason);
    }
  };
  int dev = desc.deviceId;
  if (dev < 0 || dev >= numDevices || !deviceSupportsFabric[dev]) {
    reject("device " + std::to_string(dev) + " does not support fabric handles");
    return;
  }
  const auto& key = deviceVpodKeys[dev];
  if (!key.valid) {
    reject("device " + std::to_string(dev) +
           " is not on a ready UALink fabric: " + key.invalidReason);
    return;
  }
  if (!IsFabricHandleEmpty(desc.fabricHandle)) {
    // An imported allocation cannot necessarily be exported again. Preserve
    // the original owner's token and bounds after validating its local domain.
    if (desc.vpodId != key.vpodId || desc.vpodPpodId != key.ppodId)
      throw std::invalid_argument("FABRIC: exported memory domain does not match the local GPU");
    if (desc.fabricAllocSize == 0 || desc.size == 0 || desc.fabricOffset > desc.fabricAllocSize ||
        desc.size > desc.fabricAllocSize - desc.fabricOffset)
      throw std::invalid_argument("FABRIC: exported memory range leaves its allocation");
    desc.fabricReason.clear();
    exportedMemory_.store(true, std::memory_order_release);
    return;
  }
  desc.vpodId = key.vpodId;
  desc.vpodPpodId = key.ppodId;

  // Export a fabric shareable handle by retaining the allocation backing the
  // registered pointer. This only succeeds for VMM allocations created with the
  // fabric handle type (e.g. via FabricMalloc); plain hipMalloc memory fails
  // here, leaving fabricHandle empty so CanHandle falls back to RDMA.
  ScopedHipDeviceGuard deviceGuard;
  if (dev >= 0) (void)hipSetDevice(dev);

  hipMemGenericAllocationHandle_t handle{};
  hipError_t err = hipMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(desc.data));
  if (err != hipSuccess) {
    (void)hipGetLastError();
    reject(std::string("not a fabric VMM allocation (") + hipGetErrorString(err) +
           "); allocate it with FabricMalloc or under fabric_mem_pool()");
    return;
  }

  hipMemFabricHandle_compat_t fh;
  err = hipMemExportToShareableHandle(&fh, handle, hipMemHandleTypeFabricCompat, 0);
  (void)hipMemRelease(handle);  // drop the extra ref taken by Retain
  if (err != hipSuccess) {
    (void)hipGetLastError();
    reject(std::string("hipMemExportToShareableHandle failed: ") + hipGetErrorString(err));
    return;
  }

  desc.fabricReason.clear();
  static_assert(sizeof(fh) == kFabricHandleSize, "fabric handle size mismatch");
  std::memcpy(desc.fabricHandle.data(), &fh, sizeof(fh));
  exportedMemory_.store(true, std::memory_order_release);

  // The registered pointer may be a sub-allocation inside a larger fabric VMM
  // allocation (e.g. a torch tensor carved out of a MemPool segment). Record its
  // offset + the full allocation size so the peer maps the whole allocation and
  // offsets to the right address.
  void* base = nullptr;
  size_t rangeSize = 0;
  hipError_t rangeErr =
      hipMemGetAddressRange(&base, &rangeSize, reinterpret_cast<hipDeviceptr_t>(desc.data));
  if (rangeErr == hipSuccess && base != nullptr && rangeSize > 0) {
    desc.fabricOffset = desc.data - reinterpret_cast<uintptr_t>(base);
    desc.fabricAllocSize = rangeSize;
  } else {
    (void)hipGetLastError();
    desc.fabricOffset = 0;
    desc.fabricAllocSize = desc.size;
  }

  MORI_IO_TRACE(
      "FABRIC: Registered memory id={}, addr={}, size={}, fabricOffset={}, allocSize={} "
      "(fabric-exportable)",
      desc.id, desc.data, desc.size, desc.fabricOffset, desc.fabricAllocSize);
}

void FabricBackend::DeregisterMemory(const MemoryDesc& desc) {
  {
    std::unique_lock<std::shared_mutex> lock(importMutex);
    for (auto it = importedRegions.begin(); it != importedRegions.end();) {
      if (it->first.memId == desc.id && it->first.engineKey == desc.engineKey) {
        if (it->second.mappedAddr != nullptr) {
          (void)hipMemUnmap(it->second.mappedAddr, it->second.size);
          (void)hipMemRelease(it->second.handle);
          (void)hipMemAddressFree(it->second.mappedAddr, it->second.size);
        }
        it = importedRegions.erase(it);
      } else {
        ++it;
      }
    }
  }
  InvalidateSessionsForMemory(desc.id);
  MORI_IO_TRACE("FABRIC: Deregistered memory id={}", desc.id);
}

void* FabricBackend::GetImportedAddress(const MemoryDesc& desc, int localDeviceId,
                                        std::string* error) {
  auto fail = [&](const std::string& message) {
    if (error) *error = message;
    MORI_IO_WARN("FABRIC: {}", message);
  };
  auto hipFailure = [&](const char* call, hipError_t err) {
    fail(std::string(call) + " failed for remote memory id=" + std::to_string(desc.id) +
         " (engine " + desc.engineKey + ", " + std::to_string(desc.size) + " bytes) on device " +
         std::to_string(localDeviceId) + ": " + hipGetErrorName(err) + " (" +
         hipGetErrorString(err) + ")");
  };
  if (desc.engineKey == myEngKey) {
    if (desc.data == 0) fail("remote memory has null address");
    return reinterpret_cast<void*>(desc.data);
  }
  if (IsFabricHandleEmpty(desc.fabricHandle)) {
    fail("remote memory has no fabric handle");
    return nullptr;
  }

  ImportCacheKey cacheKey{desc.engineKey, desc.id, localDeviceId};
  {
    std::shared_lock<std::shared_mutex> rlock(importMutex);
    auto it = importedRegions.find(cacheKey);
    if (it != importedRegions.end() && it->second.mappedAddr != nullptr) {
      return static_cast<char*>(it->second.mappedAddr) + desc.fabricOffset;
    }
  }

  hipMemFabricHandle_compat_t fh;
  static_assert(sizeof(fh) == kFabricHandleSize, "fabric handle size mismatch");
  std::memcpy(&fh, desc.fabricHandle.data(), sizeof(fh));

  ScopedHipDeviceGuard deviceGuard;
  hipError_t err = hipSetDevice(localDeviceId);
  if (err != hipSuccess) {
    hipFailure("hipSetDevice", err);
    return nullptr;
  }

  hipMemGenericAllocationHandle_t handle{};
  err = hipMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(&fh),
                                        hipMemHandleTypeFabricCompat);
  if (err != hipSuccess) {
    (void)hipGetLastError();
    hipFailure("hipMemImportFromShareableHandle", err);
    return nullptr;
  }

  // Map the whole exported allocation, then offset to `data` within it.
  size_t allocBytes = desc.fabricAllocSize != 0 ? desc.fabricAllocSize : desc.size;
  size_t mapSize = AlignToFabricGranularity(localDeviceId, allocBytes);
  void* va = nullptr;
  err = hipMemAddressReserve(&va, mapSize, 0, 0, 0);
  if (err != hipSuccess) {
    hipFailure("hipMemAddressReserve", err);
    (void)hipMemRelease(handle);
    return nullptr;
  }
  err = hipMemMap(va, mapSize, 0, handle, 0);
  if (err != hipSuccess) {
    hipFailure("hipMemMap", err);
    (void)hipMemAddressFree(va, mapSize);
    (void)hipMemRelease(handle);
    return nullptr;
  }
  hipMemAccessDesc access = {};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = localDeviceId;
  access.flags = hipMemAccessFlagsProtReadWrite;
  err = hipMemSetAccess(va, mapSize, &access, 1);
  if (err != hipSuccess) {
    hipFailure("hipMemSetAccess", err);
    (void)hipMemUnmap(va, mapSize);
    (void)hipMemAddressFree(va, mapSize);
    (void)hipMemRelease(handle);
    return nullptr;
  }

  std::unique_lock<std::shared_mutex> wlock(importMutex);
  // Another thread may have imported concurrently; keep the first winner.
  auto existing = importedRegions.find(cacheKey);
  if (existing != importedRegions.end() && existing->second.mappedAddr != nullptr) {
    void* winner = existing->second.mappedAddr;
    wlock.unlock();
    (void)hipMemUnmap(va, mapSize);
    (void)hipMemAddressFree(va, mapSize);
    (void)hipMemRelease(handle);
    return static_cast<char*>(winner) + desc.fabricOffset;
  }
  importedRegions[cacheKey] = {handle, va, mapSize};
  MORI_IO_TRACE("FABRIC: Imported fabric handle for id={} on device {}, mapped={} offset={}",
                desc.id, localDeviceId, va, desc.fabricOffset);
  return static_cast<char*>(va) + desc.fabricOffset;
}

void FabricBackend::ReadWrite(const MemoryDesc& localDest, size_t localOffset,
                              const MemoryDesc& remoteSrc, size_t remoteOffset, size_t size,
                              TransferStatus* status, TransferUniqueId id, bool isRead) {
  std::string error;
  FabricBackendSession* sess = GetOrCreateSessionCached(localDest, remoteSrc, &error);
  if (sess == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, "FABRIC: import of remote memory failed: " + error);
    return;
  }
  sess->ReadWrite(localOffset, remoteOffset, size, status, id, isRead);
}

void FabricBackend::BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                   const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                   const SizeVec& sizes, TransferStatus* status,
                                   TransferUniqueId id, bool isRead) {
  std::string error;
  FabricBackendSession* sess = GetOrCreateSessionCached(localDest, remoteSrc, &error);
  if (sess == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, "FABRIC: import of remote memory failed: " + error);
    return;
  }
  sess->BatchReadWrite(localOffsets, remoteOffsets, sizes, status, id, isRead);
}

BackendSession* FabricBackend::CreateSession(const MemoryDesc& local, const MemoryDesc& remote) {
  int localDevice = local.deviceId;
  void* localAddr = reinterpret_cast<void*>(local.data);
  void* remoteAddr = GetImportedAddress(remote, localDevice, nullptr);
  if (localAddr == nullptr || remoteAddr == nullptr) return nullptr;
  return new FabricBackendSession(config, localAddr, remoteAddr, localDevice, this,
                                  streamPool.get(), eventPool.get());
}

FabricBackendSession* FabricBackend::GetOrCreateSessionCached(const MemoryDesc& local,
                                                              const MemoryDesc& remote,
                                                              std::string* error) {
  SessionCacheKey key{remote.engineKey, local.id, remote.id};

  std::lock_guard<std::mutex> lock(sessionCacheMu);
  auto it = sessionCache.find(key);
  if (it != sessionCache.end()) {
    return it->second.get();
  }

  int localDevice = local.deviceId;
  void* localAddr = reinterpret_cast<void*>(local.data);
  void* remoteAddr = GetImportedAddress(remote, localDevice, error);
  if (remoteAddr == nullptr) return nullptr;

  auto sess = std::make_unique<FabricBackendSession>(config, localAddr, remoteAddr, localDevice,
                                                     this, streamPool.get(), eventPool.get());
  FabricBackendSession* rawPtr = sess.get();
  sessionCache[key] = std::move(sess);
  MORI_IO_TRACE("FABRIC: Created session for local.id={}, remote.id={}", local.id, remote.id);
  return rawPtr;
}

void FabricBackend::InvalidateSessionsForMemory(MemoryUniqueId id) {
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  for (auto it = sessionCache.begin(); it != sessionCache.end();) {
    if (it->first.localMemId == id || it->first.remoteMemId == id) {
      it = sessionCache.erase(it);
    } else {
      ++it;
    }
  }
}

bool FabricBackend::PopInboundTransferStatus(EngineKey /*remote*/, TransferUniqueId /*id*/,
                                             TransferStatus* /*status*/) {
  return false;
}

FenceResult FabricBackend::FenceRemoteEngine(const EngineKey& remote) {
  // Until a fabric handle is exported, no peer can reach our memory this way. After that any
  // peer may hold an import, registered with this engine or not: the handle travels in the
  // MemoryDesc, and deregistering the peer or the memory revokes neither.
  if (remote == myEngKey || !exportedMemory_.load(std::memory_order_acquire)) {
    return FenceResult{};
  }
  return UncutPath(remote, "fabric", "its import of our fabric handle cannot be revoked");
}

bool FabricBackend::CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const {
  return RejectReason(local, remote).empty();
}

std::string FabricBackend::RejectReason(const MemoryDesc& local, const MemoryDesc& remote) const {
  if (local.loc != MemoryLocationType::GPU) return "local memory is not GPU memory";
  if (remote.loc != MemoryLocationType::GPU) return "remote memory is not GPU memory";
  if (local.deviceId < 0 || local.deviceId >= numDevices || !deviceSupportsFabric[local.deviceId]) {
    return "local device " + std::to_string(local.deviceId) +
           " does not support fabric handles (needs VMM and fabric handle support, ROCm >= 7.14)";
  }
  const auto& key = deviceVpodKeys[local.deviceId];
  if (!key.valid) {
    return "local device " + std::to_string(local.deviceId) +
           " is not on a ready UALink fabric: " + key.invalidReason;
  }
  if (IsFabricHandleEmpty(remote.fabricHandle)) {
    return remote.fabricReason.empty()
               ? "remote memory has no fabric handle (the owner has no FABRIC backend, registered "
                 "this memory before creating it, or runs an older mori)"
               : "remote memory has no fabric handle: " + remote.fabricReason;
  }
  if (remote.vpodId < 0 && remote.vpodPpodId.empty()) {
    return "remote device has no UALink vPOD identity";
  }
  if (key.vpodId != remote.vpodId || key.ppodId != remote.vpodPpodId) {
    std::string reason =
        "different vPOD: local ppod_id=" + key.ppodId + " vpod_id=" + std::to_string(key.vpodId) +
        ", remote ppod_id=" + remote.vpodPpodId + " vpod_id=" + std::to_string(remote.vpodId);
    if (key.ppodId.empty() != remote.vpodPpodId.empty()) {
      reason += " (one side uses MORI_IO_FABRIC_VPOD_ID, the other reads sysfs)";
    }
    return reason;
  }
  return {};
}

}  // namespace io
}  // namespace mori
