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
#include "src/io/xgmi/backend_impl.hpp"

#include <errno.h>
#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "mori/io/env.hpp"
#include "mori/io/logging.hpp"
#include "mori/utils/hip_drain.hpp"
#include "mori/utils/host_utils.hpp"
#include "src/io/fabric/sdma_completion.hpp"

namespace mori {
namespace io {
namespace {

int getScatterGatherKernelThreshold() {
  static const int threshold = []() {
    const char* env = std::getenv("MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD");
    if (env != nullptr && env[0] != '\0') {
      errno = 0;
      char* end = nullptr;
      long val = std::strtol(env, &end, 10);
      if (errno == 0 && end != env && *end == '\0' && val >= 0 && val <= INT_MAX) {
        MORI_IO_WARN(
            "XGMI: Experimental scatter/gather batch-copy optimization enabled via "
            "MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD={}.",
            val);
        return static_cast<int>(val);
      }
      MORI_IO_WARN(
          "XGMI: Ignoring invalid MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD='{}'. "
          "Scatter/gather remains disabled.",
          env);
    }
    return INT_MAX;
  }();
  return threshold;
}

std::optional<XgmiSdmaCopy> ParseSdmaCopy(const char* raw) {
  const std::string value(raw);
  if (value == "0" || value == "off") return XgmiSdmaCopy::OFF;
  if (value == "1" || value == "prefer") return XgmiSdmaCopy::PREFER;
  if (value == "require") return XgmiSdmaCopy::REQUIRE;
  return std::nullopt;
}

std::optional<bool> ParseSwitch(const char* raw) {
  const std::string value(raw);
  if (value == "0" || value == "off") return false;
  if (value == "1" || value == "on") return true;
  return std::nullopt;
}

// How long closing a peer's mappings waits for SDMA copies that use them.
constexpr double kSdmaDrainSeconds = 60;

// Lowercase a PCI bus ID for consistent comparison across HIP APIs and sysfs.
// hipDeviceGetPCIBusId may return uppercase hex (e.g. "0000:C1:00.0") while
// sysfs directory names are lowercase ("0000:c1:00.0").
std::string NormalizeBusId(const std::string& busId) {
  std::string result = busId;
  for (auto& c : result) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return result;
}

bool IsIpcHandleEmpty(const std::array<char, kIpcHandleSize>& handle) {
  return std::all_of(handle.begin(), handle.end(), [](char c) { return c == 0; });
}

// Keep caller-visible HIP current device unchanged across MORI internals.
class ScopedHipDeviceGuard {
 public:
  ScopedHipDeviceGuard() {
    hipError_t err = hipGetDevice(&originalDevice_);
    if (err != hipSuccess) {
      valid_ = false;
      MORI_IO_WARN("XGMI: Failed to query current device for guard: {}", hipGetErrorString(err));
    }
  }

  ~ScopedHipDeviceGuard() {
    if (!valid_) return;
    hipError_t err = hipSetDevice(originalDevice_);
    if (err != hipSuccess) {
      MORI_IO_WARN("XGMI: Failed to restore current device {}: {}", originalDevice_,
                   hipGetErrorString(err));
    }
  }

 private:
  int originalDevice_{0};
  bool valid_{true};
};

struct TransferCompletion {
  TransferStatus* status{nullptr};
  hipEvent_t event{nullptr};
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
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("XGMI: hipEventSynchronize failed: ") + hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
    });
  }

  void FinalizeNonBlocking() {
    std::lock_guard<std::mutex> lock(eventMu);
    if (completed.load(std::memory_order_acquire)) {
      return;
    }

    hipError_t err = hipEventQuery(event);
    if (err == hipErrorNotReady) {
      (void)hipGetLastError();
      return;
    }

    std::call_once(completionOnce, [this, err]() {
      if (err == hipSuccess) {
        status->SetCode(StatusCode::SUCCESS);
      } else {
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("XGMI: hipEventQuery failed: ") + hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
    });
  }
};

void ArmTransferCompletion(TransferStatus* status, hipEvent_t event, int eventDevice,
                           EventPool* eventPool, std::function<void()> cleanup = {}) {
  auto completion = std::make_shared<TransferCompletion>();
  completion->status = status;
  completion->event = event;
  completion->eventDevice = eventDevice;
  completion->eventPool = eventPool;
  completion->cleanup = std::move(cleanup);
  status->SetWaitCallback([completion]() { completion->FinalizeBlocking(); });
  status->SetProgressCallback([completion]() { completion->FinalizeNonBlocking(); });
}

// The status's share of a copy the peer's SdmaInFlight owns too.
struct SharedSdmaCopy {
  using State = xgmi::SdmaCopy::State;
  std::shared_ptr<xgmi::SdmaCopy> copy;
  State Poll() { return copy->Poll(); }
  State Wait() { return copy->Wait(); }
  std::string error() const { return copy->error(); }
};

void ArmSdmaTransferCompletion(TransferStatus* status, std::shared_ptr<xgmi::SdmaCopy> copy) {
  auto completion = std::make_shared<fabric::SdmaCompletion<SharedSdmaCopy>>(
      std::make_unique<SharedSdmaCopy>(SharedSdmaCopy{std::move(copy)}), /*mapping=*/nullptr,
      [status](bool ok, const std::string& error) {
        if (ok) {
          status->SetCode(StatusCode::SUCCESS);
        } else {
          status->Update(StatusCode::ERR_GPU_OP, "XGMI: SDMA copy failed: " + error);
        }
      });
  status->SetWaitCallback([completion]() { completion->FinalizeBlocking(); });
  status->SetProgressCallback([completion]() { completion->FinalizeNonBlocking(); });
}

// The segments of a batch as offsets, in remote order, contiguous ones merged, empty ones left out.
std::vector<MergedSeg> MergeSegments(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                     const SizeVec& sizes) {
  const size_t batchSize = sizes.size();
  // Sort indices by remote offset to maximize contiguous-run merging
  std::vector<size_t> indices(batchSize);
  std::iota(indices.begin(), indices.end(), 0);
  if (!std::is_sorted(remoteOffsets.begin(), remoteOffsets.end())) {
    std::sort(indices.begin(), indices.end(),
              [&](size_t a, size_t b) { return remoteOffsets[a] < remoteOffsets[b]; });
  }

  std::vector<MergedSeg> segments;
  segments.reserve(batchSize);
  for (size_t idx : indices) {
    if (sizes[idx] == 0) continue;
    if (!segments.empty()) {
      MergedSeg& last = segments.back();
      bool localContig = (last.localOff + last.sz) == localOffsets[idx];
      bool remoteContig = (last.remoteOff + last.sz) == remoteOffsets[idx];
      if (localContig && remoteContig) {
        last.sz += sizes[idx];
        continue;
      }
    }
    segments.push_back({localOffsets[idx], remoteOffsets[idx], sizes[idx]});
  }
  return segments;
}

using Rect = XgmiBackendSession::Rect;

// MORI_IO_XGMI_SDMA_RECT=0 copies strided entries row by row, as for any other entries.
bool RectCopiesEnabled() {
  static const bool enabled = []() {
    const char* v = mori::env::Get("MORI_IO_XGMI_SDMA_RECT");
    const bool on = v == nullptr || v[0] == '\0' || mori::env::detail::ParseBool(v).value_or(true);
    if (!on) MORI_IO_INFO("XGMI: MORI_IO_XGMI_SDMA_RECT=0; strided entries are copied row by row");
    return on;
  }();
  return enabled;
}

// A batch of 2D copies between GPUs goes to ROCr's batch copy from HIP 7.18. ROCr runs it on the
// SDMA engine of the peer link from ROCm 10.3 (ROCm/rocm-systems@90ddc8a); before that it runs it
// on one host-facing engine shared by every peer. HIP 7.17 and older run each entry as a blit
// kernel on the compute units. All of them copy correctly; only the speed differs.

// Issues rects as 2D copies on stream. Between GPUs they go as one batch, which ROCr runs on
// the link's SDMA engine; within one GPU HIP's copy kernels are faster than SDMA. Returns
// false, with nothing left in flight, if HIP rejects one; the caller then copies them row by row.
bool IssueRectCopies(const std::vector<Rect>& rects, bool isRead, bool sameGpu, char* localBase,
                     char* remoteBase, hipStream_t stream) {
  if (!RectCopiesEnabled()) return false;
  if (sameGpu) {
    for (const Rect& rc : rects) {
      char* local = localBase + rc.localOff;
      char* remote = remoteBase + rc.remoteOff;
      hipError_t err = isRead ? hipMemcpy2DAsync(local, rc.localPitch, remote, rc.remotePitch,
                                                 rc.sz, rc.rows, hipMemcpyDeviceToDevice, stream)
                              : hipMemcpy2DAsync(remote, rc.remotePitch, local, rc.localPitch,
                                                 rc.sz, rc.rows, hipMemcpyDeviceToDevice, stream);
      if (err != hipSuccess) {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(stream);
        return false;
      }
    }
    return true;
  }
#if HIP_VERSION >= 70100000
  std::vector<hipMemcpy3DBatchOp> ops(rects.size());
  for (size_t i = 0; i < rects.size(); ++i) {
    const Rect& rc = rects[i];
    auto operand = [&](char* base, size_t off, size_t pitch) {
      hipMemcpy3DOperand o{};
      o.type = hipMemcpyOperandTypePointer;
      o.op.ptr.ptr = base + off;
      o.op.ptr.rowLength = pitch;
      o.op.ptr.layerHeight = rc.rows;
      return o;
    };
    hipMemcpy3DOperand local = operand(localBase, rc.localOff, rc.localPitch);
    hipMemcpy3DOperand remote = operand(remoteBase, rc.remoteOff, rc.remotePitch);
    ops[i].src = isRead ? remote : local;
    ops[i].dst = isRead ? local : remote;
    ops[i].extent = make_hipExtent(rc.sz, rc.rows, 1);
    ops[i].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  }
  // ROCm 7.2 dereferences failIdx unchecked.
  size_t failIdx = 0;
  if (hipMemcpy3DBatchAsync(ops.size(), ops.data(), &failIdx, 0, stream) != hipSuccess) {
    (void)hipGetLastError();
    (void)hipStreamSynchronize(stream);
    return false;
  }
  return true;
#else
  return false;
#endif
}

}  // namespace

/* ---------------------------------------------------------------------------------------------- */
/*                                        XgmiBackendSession                                      */
/* ---------------------------------------------------------------------------------------------- */

XgmiBackendSession::XgmiBackendSession(const XgmiBackendConfig& config, void* localAddr,
                                       void* remoteAddr, int localDevice, int remoteDevice,
                                       bool isIpcSession, XgmiBackend* backend,
                                       StreamPool* streamPool, EventPool* eventPool,
                                       std::shared_ptr<XgmiPeerState> peer, XgmiSdmaPaths sdma)
    : config(config),
      localAddr(localAddr),
      remoteAddr(remoteAddr),
      localDevice(localDevice),
      remoteDevice(remoteDevice),
      isIpcSession(isIpcSession),
      backend(backend),
      streamPool(streamPool),
      eventPool(eventPool),
      peer(std::move(peer)),
      sdma(std::move(sdma)) {}

namespace {

constexpr const char* kDeregisteredText =
    "XGMI: the remote engine was deregistered; create a new session after registering it again";

// Held while a transfer is issued, so a deregistration of the engine waits for it before
// closing the mapping it copies to or from.
std::shared_lock<std::shared_mutex> LockPeer(const std::shared_ptr<XgmiPeerState>& peer) {
  return peer ? std::shared_lock<std::shared_mutex>(peer->mu)
              : std::shared_lock<std::shared_mutex>();
}

}  // namespace

xgmi::CopySegment XgmiBackendSession::Addresses(const MergedSeg& segment, bool isRead) const {
  const uint64_t local = reinterpret_cast<uintptr_t>(localAddr) + segment.localOff;
  const uint64_t remote = reinterpret_cast<uintptr_t>(remoteAddr) + segment.remoteOff;
  return {isRead ? remote : local, isRead ? local : remote, segment.sz};
}

bool XgmiBackendSession::IssueSdma(const std::vector<xgmi::RoutedCopy>& copies, size_t relayed,
                                   TransferStatus* status, TransferUniqueId id, bool isRead,
                                   std::string* error) {
  auto copy = xgmi::SdmaCopy::Submit(copies, error);
  if (!copy) return false;
  (peer ? peer->sdmaInFlight : backend->OwnSdmaInFlight()).Add(copy);
  status->SetCode(StatusCode::IN_PROGRESS);
  ArmSdmaTransferCompletion(status, std::move(copy));
  MORI_IO_TRACE("XGMI: Transfer issued on SDMA, id={}, copies={}, relayed={}, isRead={}", id,
                copies.size(), relayed, isRead);
  return true;
}

bool XgmiBackendSession::TrySdma(const std::vector<MergedSeg>& segments, TransferStatus* status,
                                 TransferUniqueId id, bool isRead) {
  if (config.sdmaCopy == XgmiSdmaCopy::OFF) return false;
  std::string error = sdma.error;
  if (sdma.direct) {
    std::vector<xgmi::RoutedCopy> copies;
    copies.reserve(segments.size());
    for (const MergedSeg& segment : segments) {
      copies.push_back({sdma.direct.get(), Addresses(segment, isRead)});
    }
    if (IssueSdma(copies, 0, status, id, isRead, &error)) return true;
  }
  if (config.sdmaCopy == XgmiSdmaCopy::REQUIRE) {
    status->Update(StatusCode::ERR_GPU_OP, "XGMI: SDMA copy not started: " + error);
    return true;
  }
  backend->WarnSdmaFallback(error);
  return false;
}

void XgmiBackendSession::ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                                   TransferStatus* status, TransferUniqueId id, bool isRead) {
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) {
    status->Update(StatusCode::ERR_BAD_STATE, kDeregisteredText);
    return;
  }
  if (size > 0 && TrySdma({{localOffset, remoteOffset, size}}, status, id, isRead)) return;
  ScopedHipDeviceGuard deviceGuard;
  const int srcDevice = isRead ? remoteDevice : localDevice;
  const int dstDevice = isRead ? localDevice : remoteDevice;

  hipError_t err = hipSetDevice(dstDevice);
  if (err != hipSuccess) {
    status->Update(StatusCode::ERR_GPU_OP,
                   std::string("XGMI: Failed to set device: ") + hipGetErrorString(err));
    return;
  }

  hipStream_t stream = streamPool->GetNextStream(dstDevice);
  hipEvent_t event = eventPool->GetEvent(dstDevice);
  if (stream == nullptr || event == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, "XGMI: Failed to get stream or event from pool");
    if (event != nullptr) {
      eventPool->PutEvent(event, dstDevice);
    }
    return;
  }

  void* src = isRead ? static_cast<char*>(remoteAddr) + remoteOffset
                     : static_cast<char*>(localAddr) + localOffset;
  void* dst = isRead ? static_cast<char*>(localAddr) + localOffset
                     : static_cast<char*>(remoteAddr) + remoteOffset;

  if (srcDevice == dstDevice) {
    err = hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
      status->Update(StatusCode::ERR_GPU_OP,
                     std::string("XGMI: hipMemcpyAsync failed: ") + hipGetErrorString(err));
      eventPool->PutEvent(event, dstDevice);
      return;
    }
  } else {
    err = hipMemcpyPeerAsync(dst, dstDevice, src, srcDevice, size, stream);
    if (err != hipSuccess) {
      status->Update(StatusCode::ERR_GPU_OP,
                     std::string("XGMI: hipMemcpyPeerAsync failed: ") + hipGetErrorString(err));
      eventPool->PutEvent(event, dstDevice);
      return;
    }
  }

  err = hipEventRecord(event, stream);
  if (err != hipSuccess) {
    status->Update(StatusCode::ERR_GPU_OP,
                   std::string("XGMI: hipEventRecord failed: ") + hipGetErrorString(err));
    eventPool->PutEvent(event, dstDevice);
    return;
  }

  status->SetCode(StatusCode::IN_PROGRESS);
  ArmTransferCompletion(status, event, dstDevice, eventPool);
  MORI_IO_TRACE("XGMI: Transfer issued, id={}, size={}, isRead={}", id, size, isRead);
}

void XgmiBackendSession::BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                        const SizeVec& sizes, TransferStatus* status,
                                        TransferUniqueId id, bool isRead) {
  IssueBatch(localOffsets, remoteOffsets, sizes, {}, status, id, isRead);
}

void XgmiBackendSession::BatchReadWriteStrided(const SizeVec& localOffsets,
                                               const SizeVec& remoteOffsets, const SizeVec& sizes,
                                               const SizeVec& rows, const SizeVec& localPitches,
                                               const SizeVec& remotePitches, TransferStatus* status,
                                               TransferUniqueId id, bool isRead) {
  SizeVec lo, ro, sz;
  std::vector<Rect> rects;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 0 || rows[i] == 0) continue;
    if (rows[i] == 1 || (localPitches[i] == sizes[i] && remotePitches[i] == sizes[i])) {
      lo.push_back(localOffsets[i]);
      ro.push_back(remoteOffsets[i]);
      sz.push_back(sizes[i] * rows[i]);
    } else {
      rects.push_back({localOffsets[i], remoteOffsets[i], sizes[i], rows[i], localPitches[i],
                       remotePitches[i]});
    }
  }
  IssueBatch(lo, ro, sz, std::move(rects), status, id, isRead);
}

void XgmiBackendSession::IssueBatch(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                    const SizeVec& sizes, std::vector<Rect> rects,
                                    TransferStatus* status, TransferUniqueId id, bool isRead) {
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) {
    status->Update(StatusCode::ERR_BAD_STATE, kDeregisteredText);
    return;
  }
  ScopedHipDeviceGuard deviceGuard;
  size_t batchSize = sizes.size();
  assert(batchSize == localOffsets.size());
  assert(batchSize == remoteOffsets.size());

  if (batchSize == 0 && rects.empty()) {
    status->SetCode(StatusCode::SUCCESS);
    return;
  }

  std::vector<MergedSeg> segments = MergeSegments(localOffsets, remoteOffsets, sizes);
  if (segments.empty() && rects.empty()) {
    status->SetCode(StatusCode::SUCCESS);
    return;
  }
  auto addRows = [&rects](std::vector<MergedSeg>& to) {
    for (const Rect& rc : rects)
      for (size_t r = 0; r < rc.rows; ++r)
        to.push_back({rc.localOff + r * rc.localPitch, rc.remoteOff + r * rc.remotePitch, rc.sz});
  };
  if (config.sdmaCopy != XgmiSdmaCopy::OFF) {
    // Row by row: HIP's 2D copies launch kernels before HIP 7.18.
    std::vector<MergedSeg> all = segments;
    addRows(all);
    if (TrySdma(all, status, id, isRead)) return;
  }

  const int srcDevice = isRead ? remoteDevice : localDevice;
  const int dstDevice = isRead ? localDevice : remoteDevice;

  // For IPC writes the scatter/gather kernel must run on localDevice because
  // remoteAddr was IPC-opened in localDevice's context.  The hipMemcpyPeerAsync
  // fallback handles cross-device routing internally so it stays on dstDevice.
  const bool kernelOnLocal = isIpcSession && !isRead;
  const int kernelDevice = kernelOnLocal ? localDevice : dstDevice;

  hipError_t err = hipSetDevice(kernelDevice);
  if (err != hipSuccess) {
    status->Update(StatusCode::ERR_GPU_OP,
                   std::string("XGMI: Failed to set device: ") + hipGetErrorString(err));
    return;
  }

  hipStream_t stream = streamPool->GetNextStream(kernelDevice);
  hipEvent_t event = eventPool->GetEvent(kernelDevice);
  if (stream == nullptr || event == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, "XGMI: Failed to get stream or event from pool");
    if (event != nullptr) {
      eventPool->PutEvent(event, kernelDevice);
    }
    return;
  }

  // Strided entries go first, on the same stream; if HIP rejects them, their rows join the rest.
  const bool rectsIssued =
      !rects.empty() &&
      IssueRectCopies(rects, isRead, srcDevice == dstDevice && !hiddenRemote,
                      static_cast<char*>(localAddr), static_cast<char*>(remoteAddr), stream);
  if (!rects.empty() && !rectsIssued) addRows(segments);

  // Copies of a strided batch may be in flight when a later step fails. Wait for them before
  // reporting the failure: the caller may then free or reuse the buffers.
  const bool strided = !rects.empty();
  auto drainStrided = [&]() {
    if (strided) WaitForHipStreamDrain(stream, -1, "XGMI failed strided transfer");
  };

  if (segments.empty()) {
    if (!rectsIssued) {
      status->SetCode(StatusCode::SUCCESS);
      eventPool->PutEvent(event, kernelDevice);
      return;
    }
    err = hipEventRecord(event, stream);
    if (err != hipSuccess) {
      drainStrided();
      status->Update(StatusCode::ERR_GPU_OP,
                     std::string("XGMI: hipEventRecord failed: ") + hipGetErrorString(err));
      eventPool->PutEvent(event, kernelDevice);
      return;
    }
    status->SetCode(StatusCode::IN_PROGRESS);
    ArmTransferCompletion(status, event, kernelDevice, eventPool);
    MORI_IO_TRACE("XGMI: Batch transfer via 2D copies, id={}, rects={}, isRead={}", id,
                  rects.size(), isRead);
    return;
  }

  void* srcBase = isRead ? remoteAddr : localAddr;
  void* dstBase = isRead ? localAddr : remoteAddr;

  hipFunction_t sgFunc = backend != nullptr ? backend->GetScatterGatherFunc(kernelDevice) : nullptr;
  bool useKernel =
      sgFunc != nullptr && static_cast<int>(segments.size()) > getScatterGatherKernelThreshold();

  if (useKernel) {
    size_t numSegs = segments.size();
    size_t metaBytes = numSegs * sizeof(size_t) * 3;

    // Keep the upload and its kernel together on this stream, so that stream order
    // protects the device buffer. Other streams can submit independently. Only an
    // oversized batch, or a stream without a buffer, allocates device memory.
    XgmiBackend::ScatterGatherBuffer* buffer = nullptr;
    std::unique_lock<std::mutex> submit;
    if (numSegs <= XgmiBackend::ScatterGatherBuffer::kMaxSegments) {
      auto& slot = backend->GetScatterGatherBuffer(stream);
      submit = std::unique_lock<std::mutex>(slot.mu);
      if (slot.Init()) {
        buffer = &slot;
      } else {
        submit.unlock();
      }
    }

    // While the previous upload still reads the pinned area, upload from pageable
    // memory instead: hipMemcpyAsync has read it when it returns.
    size_t* pinned = buffer ? buffer->AcquireHost() : nullptr;
    std::vector<size_t> hostMeta(pinned ? 0 : numSegs * 3);
    size_t* hSrcOff = pinned ? pinned : hostMeta.data();
    size_t* hDstOff = hSrcOff + numSegs;
    size_t* hSizes = hDstOff + numSegs;
    for (size_t i = 0; i < numSegs; ++i) {
      hSrcOff[i] = isRead ? segments[i].remoteOff : segments[i].localOff;
      hDstOff[i] = isRead ? segments[i].localOff : segments[i].remoteOff;
      hSizes[i] = segments[i].sz;
    }

    size_t* dMeta = buffer ? buffer->device : nullptr;
    if (!buffer && hipMalloc(&dMeta, metaBytes) != hipSuccess) {
      MORI_IO_WARN("XGMI: scatter/gather metadata alloc failed, falling back to hipMemcpy");
      useKernel = false;
    }

    if (useKernel) {
      err = hipMemcpyAsync(dMeta, hSrcOff, metaBytes, hipMemcpyHostToDevice, stream);
      if (err != hipSuccess) {
        if (!buffer) (void)hipFree(dMeta);
        MORI_IO_WARN("XGMI: scatter/gather metadata upload failed, falling back to hipMemcpy");
        useKernel = false;
      } else if (pinned && hipEventRecord(buffer->uploaded, stream) != hipSuccess) {
        // The upload was submitted but we cannot tell when the pinned area is reusable.
        buffer->hostUsable = false;
        MORI_IO_WARN("XGMI: cannot track metadata upload, no longer using pinned staging");
      }
    }

    if (useKernel) {
      size_t* dSrcOff = dMeta;
      size_t* dDstOff = dMeta + numSegs;
      size_t* dSizes = dMeta + numSegs * 2;

      int threadsPerBlock = 256;
      int numBlocks = std::min(static_cast<int>(numSegs), 1024);

      const char* srcPtr = reinterpret_cast<const char*>(srcBase);
      char* dstPtr = reinterpret_cast<char*>(dstBase);
      int numSegsInt = static_cast<int>(numSegs);
      void* kernelArgs[] = {&srcPtr, &dstPtr, &dSrcOff, &dDstOff, &dSizes, &numSegsInt};
      err = hipModuleLaunchKernel(sgFunc, numBlocks, 1, 1, threadsPerBlock, 1, 1, 0, stream,
                                  kernelArgs, nullptr);
      if (err != hipSuccess) {
        drainStrided();
        status->Update(
            StatusCode::ERR_GPU_OP,
            std::string("XGMI: scatter/gather kernel launch failed: ") + hipGetErrorString(err));
        if (!buffer) (void)hipFree(dMeta);
        eventPool->PutEvent(event, kernelDevice);
        return;
      }

      err = hipEventRecord(event, stream);
      if (err != hipSuccess) {
        // The kernel was submitted. Drain its accesses before reporting failure.
        drainStrided();
        if (buffer && !strided) (void)hipStreamSynchronize(stream);
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("XGMI: hipEventRecord failed: ") + hipGetErrorString(err));
        if (!buffer) (void)hipFree(dMeta);
        eventPool->PutEvent(event, kernelDevice);
        return;
      }

      status->SetCode(StatusCode::IN_PROGRESS);
      if (buffer) {
        ArmTransferCompletion(status, event, kernelDevice, eventPool);
      } else {
        ArmTransferCompletion(status, event, kernelDevice, eventPool,
                              [dMeta]() { (void)hipFree(dMeta); });
      }
      MORI_IO_TRACE("XGMI: Batch transfer via scatter/gather kernel, id={}, segments={}, isRead={}",
                    id, numSegs, isRead);
      return;
    }
  }

  // Fallback: individual hipMemcpy per merged segment — always uses dstDevice
  // because hipMemcpyPeerAsync handles cross-device routing internally.
  int eventDevice = kernelDevice;
  if (kernelOnLocal && !rectsIssued) {
    (void)hipSetDevice(dstDevice);
    hipStream_t memcpyStream = streamPool->GetNextStream(dstDevice);
    hipEvent_t memcpyEvent = eventPool->GetEvent(dstDevice);
    if (memcpyStream != nullptr && memcpyEvent != nullptr) {
      eventPool->PutEvent(event, kernelDevice);
      stream = memcpyStream;
      event = memcpyEvent;
      eventDevice = dstDevice;
    } else {
      // Cannot obtain dstDevice resources; stay on kernelDevice.
      (void)hipSetDevice(kernelDevice);
    }
  }

  for (auto& seg : segments) {
    void* src = isRead ? static_cast<char*>(remoteAddr) + seg.remoteOff
                       : static_cast<char*>(localAddr) + seg.localOff;
    void* dst = isRead ? static_cast<char*>(localAddr) + seg.localOff
                       : static_cast<char*>(remoteAddr) + seg.remoteOff;

    if (srcDevice == dstDevice) {
      err = hipMemcpyAsync(dst, src, seg.sz, hipMemcpyDeviceToDevice, stream);
    } else {
      err = hipMemcpyPeerAsync(dst, dstDevice, src, srcDevice, seg.sz, stream);
    }
    if (err != hipSuccess) {
      drainStrided();
      status->Update(StatusCode::ERR_GPU_OP,
                     std::string("XGMI: memcpy failed: ") + hipGetErrorString(err));
      eventPool->PutEvent(event, eventDevice);
      return;
    }
  }

  err = hipEventRecord(event, stream);
  if (err != hipSuccess) {
    drainStrided();
    status->Update(StatusCode::ERR_GPU_OP,
                   std::string("XGMI: hipEventRecord failed: ") + hipGetErrorString(err));
    eventPool->PutEvent(event, eventDevice);
    return;
  }

  status->SetCode(StatusCode::IN_PROGRESS);
  ArmTransferCompletion(status, event, eventDevice, eventPool);
  MORI_IO_TRACE("XGMI: Batch transfer via hipMemcpy, id={}, segments={}, isRead={}", id,
                segments.size(), isRead);
}

bool XgmiBackendSession::Alive() const {
  auto peerLock = LockPeer(peer);
  return !peer || !peer->deregistered;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           XgmiBackend                                          */
/* ---------------------------------------------------------------------------------------------- */

XgmiBackend::XgmiBackend(EngineKey k, const IOEngineConfig& engConfig,
                         const XgmiBackendConfig& beConfig)
    : myEngKey(k), config(beConfig), myPid(static_cast<int>(getpid())) {
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  myHostname = std::string(hostname);
  myNodeId = mori::ResolveNodeId(myHostname);

  env::Override("MORI_IO_XGMI_COPY_SDMA", config.sdmaCopy, ParseSdmaCopy);
  env::Override("MORI_IO_XGMI_SDMA_RELAY", config.sdmaRelay, ParseSwitch);
  if (config.sdmaRelay && config.sdmaCopy == XgmiSdmaCopy::OFF) {
    MORI_IO_WARN("XGMI: relays need SDMA copies, which are off: no relays");
    config.sdmaRelay = false;
  }

  streamPool = std::make_unique<StreamPool>(config.numStreams);
  eventPool = std::make_unique<EventPool>(config.numEvents);

  InitializeP2PAccess();

  std::stringstream ss;
  ss << config;
  MORI_IO_INFO("XgmiBackend created with config: {} node_id: {} hostname: {}", ss.str().c_str(),
               myNodeId.c_str(), myHostname.c_str());
}

XgmiBackend::~XgmiBackend() {
  const auto start = std::chrono::steady_clock::now();
  auto left = [&] {  // for all of them together
    const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - start;
    return std::max(0.0, kSdmaDrainSeconds - spent.count());
  };
  bool drained = ownSdmaInFlight_.Drain(left());
  for (auto& [key, state] : peerStates_) {
    if (state && !state->sdmaInFlight.Drain(left())) drained = false;
  }
  if (!drained) {
    MORI_IO_ERROR("XGMI: an SDMA copy is still in flight, leaving the IPC mappings open");
    remoteIpcHandles.clear();
  }
  if (!scatterGatherBuffers_.empty()) {
    streamPool->SynchronizeAll();
    scatterGatherBuffers_.clear();
  }
  std::unique_lock<std::shared_mutex> lock(ipcMutex);
  for (auto& entry : remoteIpcHandles) {
    if (entry.second.remappedAddr != nullptr) {
      hipError_t closeErr = hipIpcCloseMemHandle(entry.second.remappedAddr);
      if (closeErr != hipSuccess) {
        MORI_IO_WARN("XGMI: Failed to close IPC mem handle: {}", hipGetErrorString(closeErr));
      }
    }
  }
  remoteIpcHandles.clear();
  localIpcHandles.clear();

  for (auto& mod : scatterGatherModules_) {
    if (mod != nullptr) {
      (void)hipModuleUnload(mod);
    }
  }
  scatterGatherModules_.clear();
  scatterGatherFuncs_.clear();
}

bool XgmiBackend::FirstTime(const std::string& reason) {
  std::lock_guard<std::mutex> lock(loggedReasonsMu_);
  return loggedReasons_.insert(reason).second;
}

void XgmiBackend::WarnSdmaFallback(const std::string& reason) {
  if (!FirstTime("SDMA: " + reason)) return;
  MORI_IO_WARN("XGMI: SDMA copy not started ({}), using hipMemcpy", reason);
}

XgmiSdmaPaths XgmiBackend::SdmaPathsFor(const MemoryDesc& local, void* localAddr,
                                        const MemoryDesc& remote, void* remoteAddr) {
  XgmiSdmaPaths paths;
  if (config.sdmaCopy == XgmiSdmaCopy::OFF) return paths;
  const std::string& here = local.deviceBusId;
  const std::string& there = remote.deviceBusId;
  auto direct = xgmi::FindSdmaRoute(here, there, /*spareOnly=*/false, &paths.error);
  if (!direct) return paths;

  // A GPU that copies from or to memory it does not map faults, which ends the process.
  const std::vector<uint64_t> mapLocal = xgmi::GpusMapping(localAddr, local.size);
  const std::vector<uint64_t> mapRemote = xgmi::GpusMapping(remoteAddr, remote.size);
  auto mapsBoth = [&](uint64_t gpu) {
    auto in = [&](const std::vector<uint64_t>& gpus) {
      return std::find(gpus.begin(), gpus.end(), gpu) != gpus.end();
    };
    return in(mapLocal) && in(mapRemote);
  };
  if (!mapsBoth(direct->gpu)) {
    paths.error = "GPU " + here + " does not map both ends";
    return paths;
  }
  paths.direct = std::move(direct);
  if (!config.sdmaRelay) return paths;

  bool relay = false;
  for (const auto& [busId, device] : localDeviceByBusId) {
    if (busId == NormalizeBusId(here) || !mapsBoth(xgmi::GpuHandle(busId))) continue;
    paths.helpers.push_back(device);
    relay = relay || busId != NormalizeBusId(there);
  }
  if (!relay && FirstTime("no relays")) {
    MORI_IO_WARN(
        "XGMI: no other GPU maps both ends of a transfer (memory ids {} and {}), so it goes "
        "without relays",
        local.id, remote.id);
  }
  return paths;
}

void XgmiBackend::BatchReadWriteTogether(const std::vector<BatchTransfer>& transfers, bool isRead) {
  struct Item {
    const BatchTransfer* transfer;
    std::shared_ptr<XgmiBackendSession> session;
    std::vector<MergedSeg> segments;
    std::vector<xgmi::RoutedCopy> copies{};
    size_t relayed{0};
  };
  std::vector<Item> items;
  std::vector<const BatchTransfer*> alone;  // made one by one, after the others
  std::vector<int> devices;                 // the GPUs at the other ends of this GPU's links
  int localDevice = -1;
  for (const BatchTransfer& t : transfers) {
    auto session = GetOrCreateSessionCached(*t.local, *t.remote);
    if (session == nullptr || !session->sdma.direct || session->sdma.helpers.empty() ||
        (localDevice >= 0 && session->localDevice != localDevice)) {
      alone.push_back(&t);
      continue;
    }
    localDevice = session->localDevice;
    items.push_back(
        {&t, std::move(session), MergeSegments(*t.localOffsets, *t.remoteOffsets, *t.sizes)});
  }

  {
    // As in the session's own calls, for the peers of all items: a deregistration waits.
    // Owned here, longer than the locks: a deregistered peer's session can be its last owner.
    std::vector<std::shared_ptr<XgmiPeerState>> peers;
    for (const Item& item : items) {
      if (item.session->peer) peers.push_back(item.session->peer);
    }
    std::sort(peers.begin(), peers.end());
    peers.erase(std::unique(peers.begin(), peers.end()), peers.end());
    std::vector<std::shared_lock<std::shared_mutex>> locks;
    for (const auto& peer : peers) locks.emplace_back(peer->mu);
    // Those that are settled without a copy.
    items.erase(std::remove_if(items.begin(), items.end(),
                               [&](const Item& item) {
                                 const auto& peer = item.session->peer;
                                 if (peer && peer->deregistered) {
                                   item.transfer->status->Update(StatusCode::ERR_BAD_STATE,
                                                                 kDeregisteredText);
                                   return true;
                                 }
                                 if (item.segments.empty())
                                   item.transfer->status->SetCode(StatusCode::SUCCESS);
                                 return item.segments.empty();
                               }),
                items.end());

    for (int device = 0; device < numDevices; ++device) {
      if (device != localDevice && IsP2PAccessible(localDevice, device)) devices.push_back(device);
    }
    auto indexOf = [&](int device) {
      return static_cast<size_t>(std::find(devices.begin(), devices.end(), device) -
                                 devices.begin());
    };
    std::vector<uint64_t> bytes(devices.size(), 0);
    for (const Item& item : items) {
      const size_t peer = indexOf(item.session->remoteDevice);
      for (const MergedSeg& segment : item.segments) {
        if (peer < bytes.size() && !xgmi::CopiesInBatch(segment.sz)) bytes[peer] += segment.sz;
      }
    }
    auto helps = [](const Item& item, int device) {
      const auto& helpers = item.session->sdma.helpers;
      return std::find(helpers.begin(), helpers.end(), device) != helpers.end();
    };
    // From the relay to where the data goes. Looked up only when a plan needs it: a route takes a
    // hardware queue of its engine, and there are few.
    std::map<std::pair<size_t, size_t>, std::shared_ptr<const xgmi::SdmaRoute>> ways;
    auto wayOf = [&](size_t peer, size_t relay) {
      auto [it, isNew] = ways.try_emplace({peer, relay});
      if (isNew && std::all_of(items.begin(), items.end(), [&](const Item& item) {
            return item.session->remoteDevice != devices[peer] || helps(item, devices[relay]);
          })) {
        std::string unused;
        it->second = xgmi::FindSdmaRoute(busIdOfDevice[devices[relay]],
                                         busIdOfDevice[isRead ? localDevice : devices[peer]],
                                         /*spareOnly=*/true, &unused);
      }
      return it->second.get();
    };
    const auto plan = xgmi::PlanRelays(
        bytes, [&](size_t peer, size_t relay) { return wayOf(peer, relay) != nullptr; });

    // Each share comes off what goes to its peer, from the largest segments: every copy costs a
    // few microseconds besides its bytes.
    std::map<size_t, std::vector<std::pair<MergedSeg*, Item*>>> bySize;  // by peer
    auto smallerFirst = [](const auto& a, const auto& b) { return a.first->sz < b.first->sz; };
    for (const xgmi::RelayShare& share : plan) {
      auto [it, isNew] = bySize.try_emplace(share.peer);
      auto& pieces = it->second;
      if (isNew) {
        for (Item& item : items) {
          if (item.session->remoteDevice != devices[share.peer]) continue;
          for (MergedSeg& segment : item.segments) {
            if (!xgmi::CopiesInBatch(segment.sz)) pieces.push_back({&segment, &item});
          }
        }
        std::sort(pieces.begin(), pieces.end(), smallerFirst);
      }
      for (uint64_t left = share.bytes; left >= xgmi::kMinRelayBytes && !pieces.empty();) {
        auto [last, item] = pieces.back();
        // A rest smaller than a share is not worth a copy of its own: take the segment whole.
        const size_t take = last->sz < left + xgmi::kMinRelayBytes ? last->sz : left;
        last->sz -= take;
        const MergedSeg piece{last->localOff + last->sz, last->remoteOff + last->sz, take};
        item->copies.push_back(
            {wayOf(share.peer, share.relay), item->session->Addresses(piece, isRead)});
        ++item->relayed;
        left -= std::min<uint64_t>(left, take);
        const auto cut = pieces.end() - 1;
        if (last->sz == 0) {
          pieces.pop_back();
        } else {
          std::rotate(std::upper_bound(pieces.begin(), cut, *cut, smallerFirst), cut, pieces.end());
        }
      }
    }
    for (Item& item : items) {
      XgmiBackendSession& session = *item.session;
      std::shared_ptr<const xgmi::SdmaRoute> route = session.sdma.direct;
      std::string error;
      // Data crosses a link faster when the GPU that has it sends it. Batches stay on this GPU's.
      const bool oneByOne =
          std::any_of(item.segments.begin(), item.segments.end(), [](const MergedSeg& segment) {
            return segment.sz > 0 && !xgmi::CopiesInBatch(segment.sz);
          });
      if (isRead && oneByOne && helps(item, session.remoteDevice)) {
        if (auto theirs =
                xgmi::FindSdmaRoute(busIdOfDevice[session.remoteDevice], busIdOfDevice[localDevice],
                                    /*spareOnly=*/false, &error)) {
          route = std::move(theirs);
        }
      }
      for (const MergedSeg& segment : item.segments) {
        if (segment.sz == 0) continue;
        const auto& way = xgmi::CopiesInBatch(segment.sz) ? session.sdma.direct : route;
        item.copies.push_back({way.get(), session.Addresses(segment, isRead)});
      }
      if (!session.IssueSdma(item.copies, item.relayed, item.transfer->status, item.transfer->id,
                             isRead, &error)) {
        alone.push_back(item.transfer);
      }
    }
  }
  for (const BatchTransfer* t : alone) {
    BatchReadWrite(*t->local, *t->localOffsets, *t->remote, *t->remoteOffsets, *t->sizes, t->status,
                   t->id, isRead);
  }
}

XgmiBackend::ScatterGatherBuffer::~ScatterGatherBuffer() {
  if (uploaded) (void)hipEventDestroy(uploaded);
  if (device) (void)hipFree(device);
  if (host) (void)hipHostFree(host);
}

bool XgmiBackend::ScatterGatherBuffer::Init() {
  if (initialized) return device != nullptr;
  initialized = true;

  constexpr size_t bytes = kMaxSegments * 3 * sizeof(size_t);
  if (hipMalloc(&device, bytes) != hipSuccess) {
    device = nullptr;
    MORI_IO_WARN("XGMI: cannot cache scatter/gather metadata, using temporary storage");
    return false;
  }
  if (hipEventCreateWithFlags(&uploaded, hipEventDisableTiming) != hipSuccess) {
    uploaded = nullptr;
  } else if (hipHostMalloc(reinterpret_cast<void**>(&host), bytes, hipHostMallocDefault) !=
             hipSuccess) {
    host = nullptr;
  }
  hostUsable = host != nullptr;
  if (!hostUsable) {
    MORI_IO_WARN("XGMI: no pinned staging for scatter/gather metadata, using pageable memory");
  }
  return true;
}

size_t* XgmiBackend::ScatterGatherBuffer::AcquireHost() {
  if (!hostUsable) return nullptr;
  // Success as well when nothing was uploaded yet.
  hipError_t err = hipEventQuery(uploaded);
  if (err == hipSuccess) return host;
  if (err == hipErrorNotReady) {
    (void)hipGetLastError();
  } else {
    hostUsable = false;
    MORI_IO_WARN("XGMI: metadata upload query failed: {}", hipGetErrorString(err));
  }
  return nullptr;
}

XgmiBackend::ScatterGatherBuffer& XgmiBackend::GetScatterGatherBuffer(hipStream_t stream) {
  std::lock_guard<std::mutex> lock(scatterGatherMu_);
  return scatterGatherBuffers_[stream];
}

void XgmiBackend::LoadScatterGatherModule(const std::string& hsacoPath) {
  std::lock_guard<std::mutex> lock(scatterGatherMu_);
  scatterGatherHsacoPath_ = hsacoPath;
  scatterGatherModules_.resize(numDevices, nullptr);
  scatterGatherFuncs_.resize(numDevices, nullptr);
  MORI_IO_INFO("XGMI: Scatter/gather kernel registered from {}", hsacoPath);
}

hipFunction_t XgmiBackend::GetScatterGatherFunc(int deviceId) {
  std::lock_guard<std::mutex> lock(scatterGatherMu_);
  if (scatterGatherHsacoPath_.empty() || deviceId < 0 || deviceId >= numDevices) {
    return nullptr;
  }
  if (scatterGatherFuncs_[deviceId] != nullptr) {
    return scatterGatherFuncs_[deviceId];
  }
  ScopedHipDeviceGuard deviceGuard;
  hipError_t err = hipSetDevice(deviceId);
  if (err != hipSuccess) {
    return nullptr;
  }
  err = hipModuleLoad(&scatterGatherModules_[deviceId], scatterGatherHsacoPath_.c_str());
  if (err != hipSuccess) {
    MORI_IO_WARN("XGMI: Failed to load scatter/gather module on device {}: {}", deviceId,
                 hipGetErrorString(err));
    return nullptr;
  }
  err = hipModuleGetFunction(&scatterGatherFuncs_[deviceId], scatterGatherModules_[deviceId],
                             "scatterGatherCopyKernel");
  if (err != hipSuccess) {
    MORI_IO_WARN("XGMI: Failed to get scatterGatherCopyKernel on device {}: {}", deviceId,
                 hipGetErrorString(err));
    (void)hipModuleUnload(scatterGatherModules_[deviceId]);
    scatterGatherModules_[deviceId] = nullptr;
    return nullptr;
  }
  MORI_IO_INFO("XGMI: Loaded scatter/gather kernel on device {}", deviceId);
  return scatterGatherFuncs_[deviceId];
}

void XgmiBackend::InitializeP2PAccess() {
  hipError_t err = hipGetDeviceCount(&numDevices);
  if (err != hipSuccess || numDevices <= 0) {
    MORI_IO_WARN("XGMI: Failed to get device count or no devices found");
    numDevices = 0;
    return;
  }

  p2pMatrix.resize(numDevices, std::vector<bool>(numDevices, false));
  busIdOfDevice.resize(numDevices);
  ScopedHipDeviceGuard deviceGuard;

  for (int i = 0; i < numDevices; ++i) {
    err = hipSetDevice(i);
    if (err != hipSuccess) {
      MORI_IO_WARN("XGMI: Failed to set device {}", i);
      continue;
    }

    char busId[32] = {0};
    err = hipDeviceGetPCIBusId(busId, sizeof(busId), i);
    if (err == hipSuccess) {
      localDeviceByBusId[NormalizeBusId(std::string(busId))] = i;
      busIdOfDevice[i] = NormalizeBusId(std::string(busId));
    } else {
      MORI_IO_WARN("XGMI: Failed to query PCI bus id for device {}: {}", i, hipGetErrorString(err));
    }

    for (int j = 0; j < numDevices; ++j) {
      if (i == j) {
        p2pMatrix[i][j] = true;
        continue;
      }

      int canAccess = 0;
      err = hipDeviceCanAccessPeer(&canAccess, i, j);
      if (err != hipSuccess) {
        MORI_IO_WARN("XGMI: Failed to query P2P access from device {} to {}", i, j);
        continue;
      }

      if (canAccess) {
        hipError_t enableErr = hipDeviceEnablePeerAccess(j, 0);
        if (enableErr == hipErrorPeerAccessAlreadyEnabled) {
          hipError_t clearErr = hipGetLastError();
          if (clearErr != hipSuccess) {
            MORI_IO_WARN("XGMI: Failed to clear peer access error: {}",
                         hipGetErrorString(clearErr));
          }
          p2pMatrix[i][j] = true;
          MORI_IO_TRACE("XGMI: P2P access already enabled from device {} to {}", i, j);
        } else if (enableErr != hipSuccess) {
          MORI_IO_WARN("XGMI: Failed to enable P2P access from device {} to {}: {}", i, j,
                       hipGetErrorString(enableErr));
        } else {
          p2pMatrix[i][j] = true;
          MORI_IO_TRACE("XGMI: Enabled P2P access from device {} to {}", i, j);
        }
      } else {
        MORI_IO_TRACE("XGMI: P2P access not available from device {} to {}", i, j);
      }
    }
  }

  BuildTopologyMap();
}

bool XgmiBackend::IsP2PAccessible(int srcDevice, int dstDevice) const {
  if (srcDevice < 0 || srcDevice >= numDevices || dstDevice < 0 || dstDevice >= numDevices) {
    return false;
  }
  return p2pMatrix[srcDevice][dstDevice];
}

void XgmiBackend::BuildTopologyMap() {
  namespace fs = std::filesystem;

  // Primary: parse KFD topology to get hive_id per GPU.
  // KFD provides hive_id (shared across all GPUs in the same XGMI mesh) and
  // location_id + domain (which encode the PCI BDF address).
  const fs::path kfdNodes("/sys/class/kfd/kfd/topology/nodes");
  std::error_code ec;
  if (fs::is_directory(kfdNodes, ec)) {
    std::unordered_map<std::string, std::string> busIdByKfdNode;
    for (const auto& nodeEntry : fs::directory_iterator(kfdNodes, ec)) {
      if (ec) break;
      fs::path propsFile = nodeEntry.path() / "properties";
      std::ifstream f(propsFile);
      if (!f.is_open()) continue;

      uint64_t hiveId = 0;
      uint64_t locationId = 0;
      uint64_t domain = 0;
      std::string key;
      uint64_t val;
      while (f >> key >> val) {
        if (key == "hive_id")
          hiveId = val;
        else if (key == "location_id")
          locationId = val;
        else if (key == "domain")
          domain = val;
      }

      // location_id == 0 means CPU node
      if (locationId == 0) continue;

      // Decode PCI BDF from location_id: bus[15:8] device[7:3] function[2:0]
      unsigned bus = (locationId >> 8) & 0xff;
      unsigned device = (locationId >> 3) & 0x1f;
      unsigned function = locationId & 0x7;
      char bdf[24];
      std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", static_cast<unsigned>(domain), bus,
                    device, function);
      std::string busId = NormalizeBusId(std::string(bdf));
      busIdByKfdNode[nodeEntry.path().filename().string()] = busId;
      // hive_id == 0 means a GPU outside any XGMI mesh, e.g. a PCIe-only card
      if (hiveId != 0) gpuTopoByBusId[busId] = hiveId;
    }

    // GPUs outside an XGMI hive can still reach each other over PCIe. KFD lists
    // every GPU it allows P2P DMA to under io_links/p2p_links, which is the
    // topology the ROCm runtime reports peer access from.
    constexpr uint64_t kIoLinkEnabled = 1u << 0;
    constexpr uint64_t kIoLinkNoPeerToPeerDma = 1u << 4;
    for (const auto& [node, busId] : busIdByKfdNode) {
      for (const char* linkDir : {"io_links", "p2p_links"}) {
        fs::path links = kfdNodes / node / linkDir;
        if (!fs::is_directory(links, ec)) continue;
        for (const auto& linkEntry : fs::directory_iterator(links, ec)) {
          if (ec) break;
          std::ifstream f(linkEntry.path() / "properties");
          if (!f.is_open()) continue;

          std::string nodeTo;
          uint64_t flags = 0;
          std::string key;
          uint64_t val;
          while (f >> key >> val) {
            if (key == "node_to")
              nodeTo = std::to_string(val);
            else if (key == "flags")
              flags = val;
          }
          if (!(flags & kIoLinkEnabled) || (flags & kIoLinkNoPeerToPeerDma)) continue;

          auto peer = busIdByKfdNode.find(nodeTo);
          if (peer != busIdByKfdNode.end()) gpuPeersByBusId[busId].insert(peer->second);
        }
      }
    }
  }

  if (!gpuTopoByBusId.empty() || !gpuPeersByBusId.empty()) {
    MORI_IO_INFO(
        "XGMI: Topology map built from KFD with {} hive GPU entries, {} GPUs with P2P peers",
        gpuTopoByBusId.size(), gpuPeersByBusId.size());
    return;
  }

  // Fallback: if KFD is unavailable, use xgmi_physical_id existence as a
  // coarse hive indicator.  All devices that have xgmi_physical_id are treated
  // as belonging to the same hive (assigned a synthetic shared hive ID of 1).
  // This is correct for single-node MI300X where all GPUs are fully connected.
  const fs::path sysDevices("/sys/bus/pci/devices");
  if (!fs::is_directory(sysDevices, ec)) {
    MORI_IO_TRACE("XGMI: sysfs PCI device directory not available, hidden-device XGMI disabled");
    return;
  }

  for (const auto& entry : fs::directory_iterator(sysDevices, ec)) {
    if (ec) break;
    fs::path xgmiFile = entry.path() / "xgmi_physical_id";
    if (!fs::exists(xgmiFile, ec)) continue;

    std::ifstream f(xgmiFile);
    int physicalId;
    if (f.is_open() && (f >> physicalId)) {
      std::string busId = NormalizeBusId(entry.path().filename().string());
      gpuTopoByBusId[busId] = 1;  // synthetic shared hive ID
    }
  }

  if (!gpuTopoByBusId.empty()) {
    MORI_IO_INFO("XGMI: Topology map built from xgmi_physical_id fallback with {} GPU entries",
                 gpuTopoByBusId.size());
  }
}

std::optional<int> XgmiBackend::LookupVisibleDevice(const std::string& busId) const {
  auto it = localDeviceByBusId.find(NormalizeBusId(busId));
  if (it == localDeviceByBusId.end()) {
    return std::nullopt;
  }
  return it->second;
}

bool XgmiBackend::IsTopologyEligible(int localDeviceId, const std::string& remoteBusId) const {
  if (gpuTopoByBusId.empty() && gpuPeersByBusId.empty()) {
    return false;
  }

  // Find local device's bus ID by reverse lookup
  std::string localBusId;
  for (const auto& [busId, devId] : localDeviceByBusId) {
    if (devId == localDeviceId) {
      localBusId = busId;
      break;
    }
  }
  if (localBusId.empty()) {
    return false;
  }

  std::string normalizedRemote = NormalizeBusId(remoteBusId);
  auto localIt = gpuTopoByBusId.find(localBusId);
  auto remoteIt = gpuTopoByBusId.find(normalizedRemote);
  if (localIt != gpuTopoByBusId.end() && remoteIt != gpuTopoByBusId.end() &&
      localIt->second == remoteIt->second) {
    return true;
  }

  auto peersIt = gpuPeersByBusId.find(localBusId);
  return peersIt != gpuPeersByBusId.end() && peersIt->second.count(normalizedRemote) > 0;
}

std::optional<int> XgmiBackend::ResolveVisibleDeviceId(const MemoryDesc& desc) const {
  if (desc.loc != MemoryLocationType::GPU) {
    return std::nullopt;
  }

  if (desc.engineKey == myEngKey) {
    return desc.deviceId;
  }

  if (desc.deviceBusId.empty()) {
    return std::nullopt;
  }

  auto it = localDeviceByBusId.find(NormalizeBusId(desc.deviceBusId));
  if (it == localDeviceByBusId.end()) {
    return std::nullopt;
  }
  return it->second;
}

bool XgmiBackend::IsSameProcessEngine(const EngineKey& engineKey) const {
  if (engineKey == myEngKey) {
    return true;
  }

  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  auto it = remoteEngines.find(engineKey);
  return it != remoteEngines.end() && it->second.pid == myPid;
}

bool XgmiBackend::IsSameNodeEngine(const EngineKey& engineKey) const {
  if (engineKey == myEngKey) {
    return true;
  }

  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  auto it = remoteEngines.find(engineKey);
  if (it == remoteEngines.end()) {
    return false;
  }
  const EngineDesc& remoteEngine = it->second;
  if (!myNodeId.empty() && !remoteEngine.nodeId.empty()) {
    return remoteEngine.nodeId == myNodeId;
  }
  return remoteEngine.hostname == myHostname;
}

FenceResult XgmiBackend::FenceRemoteEngine(const EngineKey& remote) {
  // Nothing reaches our memory over XGMI unless we exported some, and a peer known to sit on
  // another node cannot. Any other peer is assumed to be on this node, including one we have
  // no record of: it may have our memory descriptor from elsewhere, and deregistering it does
  // not revoke a mapping it holds.
  if (remote == myEngKey || !exportedMemory_.load(std::memory_order_acquire)) return FenceResult{};
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    auto it = peerOnThisNodeSeen_.find(remote);
    if (it != peerOnThisNodeSeen_.end() && !it->second) return FenceResult{};
  }
  return UncutPath(remote, "XGMI", "the IPC mapping of our memory it holds cannot be revoked");
}

void XgmiBackend::RegisterRemoteEngine(const EngineDesc& desc) {
  // Not while the key is being deregistered: its old mappings are closed first.
  std::lock_guard<std::mutex> lifecycle(peerLifecycleMu_);
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  remoteEngines[desc.key] = desc;
  // Once seen on this node, always: re-registering the key from another node does not
  // revoke a mapping the earlier incarnation may still hold.
  bool& onThisNode = peerOnThisNodeSeen_[desc.key];
  onThisNode =
      onThisNode || (!myNodeId.empty() && !desc.nodeId.empty() ? desc.nodeId == myNodeId
                                                               : desc.hostname == myHostname);
  MORI_IO_TRACE("XGMI: Registered remote engine {} hostname {}", desc.key, desc.hostname);
}

std::shared_ptr<XgmiPeerState> XgmiBackend::PeerStateFor(const EngineKey& engineKey) {
  if (engineKey == myEngKey) return nullptr;
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  // Not registered, e.g. deregistered and not registered again: a transfer that chose this
  // backend before the deregistration gets a dead state, not a new one that would map the
  // old engine's memory. CanHandle offers this backend only for registered engines.
  if (remoteEngines.count(engineKey) == 0) {
    auto dead = std::make_shared<XgmiPeerState>();
    dead->deregistered = true;
    return dead;
  }
  auto& state = peerStates_[engineKey];
  if (!state) state = std::make_shared<XgmiPeerState>();
  return state;
}

bool XgmiBackend::IsDeregistered(const EngineKey& engineKey) const {
  if (engineKey == myEngKey) return false;
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  return remoteEngines.count(engineKey) == 0;
}

void XgmiBackend::DeregisterRemoteEngine(const EngineDesc& desc) {
  const EngineKey& ekey = desc.key;
  std::lock_guard<std::mutex> lifecycle(peerLifecycleMu_);
  std::shared_ptr<XgmiPeerState> state;
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    remoteEngines.erase(ekey);
    auto it = peerStates_.find(ekey);
    if (it != peerStates_.end()) {
      state = std::move(it->second);
      peerStates_.erase(it);
    }
  }
  MORI_IO_TRACE("XGMI: Deregistered remote engine {}", ekey);
  // No session was ever made to it, so no mapping of its memory is open.
  if (!state) return;

  // Its sessions refuse transfers from here on. Taking the lock waits out those being issued
  // or created. If the engine restarted under the same key, its memory ids repeat, and a
  // session or mapping kept here would send the next transfer to the dead process's memory.
  {
    std::unique_lock<std::shared_mutex> lock(state->mu);
    state->deregistered = true;
  }
  {
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    for (auto it = sessionCache.begin(); it != sessionCache.end();) {
      it = it->first.remoteEngineKey == ekey ? sessionCache.erase(it) : std::next(it);
    }
  }
  // Transfers already issued run to their end before the mappings they use are closed.
  streamPool->SynchronizeAll();
  const bool drained = state->sdmaInFlight.Drain(kSdmaDrainSeconds);
  if (!drained) {
    MORI_IO_ERROR(
        "XGMI: an SDMA copy to engine {} is still in flight, leaving its IPC mappings open", ekey);
  }
  int closed = 0;
  std::unique_lock<std::shared_mutex> lock(ipcMutex);
  for (auto it = remoteIpcHandles.begin(); it != remoteIpcHandles.end();) {
    if (it->first.engineKey != ekey) {
      ++it;
      continue;
    }
    if (drained && it->second.remappedAddr != nullptr) {
      hipError_t closeErr = hipIpcCloseMemHandle(it->second.remappedAddr);
      if (closeErr != hipSuccess) {
        (void)hipGetLastError();
        MORI_IO_WARN("XGMI: Failed to close IPC mem handle of engine {}: {}", ekey,
                     hipGetErrorString(closeErr));
      }
      ++closed;
    }
    it = remoteIpcHandles.erase(it);
  }
  if (closed > 0) {
    MORI_IO_DEBUG("XGMI: Closed {} IPC mapping(s) of deregistered engine {}", closed, ekey);
  }
}

void XgmiBackend::RegisterMemory(MemoryDesc& desc) {
  if (desc.loc != MemoryLocationType::GPU) {
    MORI_IO_TRACE("XGMI: Skipping non-GPU memory registration for id={}", desc.id);
    return;
  }
  // Reachable even if the IPC export below fails: a peer in this process falls back to the
  // direct P2P pointer (GetRemappedAddress).
  exportedMemory_.store(true, std::memory_order_release);

  // HIP has no IPC handle for a HIP GEM allocator buffer (imported memory); it is
  // reachable through RDMA only.
  if (application::HipGemLookup(reinterpret_cast<void*>(desc.data), nullptr, false)) {
    static std::once_flag logged;
    std::call_once(logged, [&] {
      MORI_IO_INFO("XGMI: HIP GEM buffers have no IPC handle, leaving memory id={} to RDMA",
                   desc.id);
    });
    return;
  }

  // hipIpcGetMemHandle is keyed to the *base* of the underlying allocation, not
  // to an interior pointer. When `data` is a sub-region (e.g. a per-layer view
  // of one paged KV-cache allocation), resolve the allocation base and record
  // the offset so the importing side can reconstruct the exact remote address.
  void* allocBase = reinterpret_cast<void*>(desc.data);
  size_t allocSize = 0;
  hipError_t rangeErr =
      hipMemGetAddressRange(reinterpret_cast<hipDeviceptr_t*>(&allocBase), &allocSize,
                            reinterpret_cast<hipDeviceptr_t>(desc.data));
  if (rangeErr == hipSuccess && allocBase != nullptr) {
    desc.ipcOffset = desc.data - reinterpret_cast<uintptr_t>(allocBase);
  } else {
    (void)hipGetLastError();
    allocBase = reinterpret_cast<void*>(desc.data);
    desc.ipcOffset = 0;
  }

  // HIP records the *current* device ordinal in the handle (owners_device_id),
  // and hipIpcOpenMemHandle rejects a handle whose ordinal is >= the importer's
  // visible device count. That ordinal is local to this process, so a peer with
  // a different HIP_VISIBLE_DEVICES (e.g. prefill on 1 GPU, decode TP2 on two
  // other GPUs) cannot open handles exported while device >= 1 is current.
  // Export with device 0 current: ordinal 0 exists in every importer, and the
  // handle still identifies the allocation, which may live on any device.
  hipIpcMemHandle_t handle;
  hipError_t err;
  {
    ScopedHipDeviceGuard deviceGuard;
    err = hipSetDevice(0);
    if (err == hipSuccess) {
      err = hipIpcGetMemHandle(&handle, allocBase);
    }
  }
  if (err != hipSuccess) {
    (void)hipGetLastError();
    // Memory used only as the local side of transfers needs no handle, so say it once.
    const std::string reason = std::string("no IPC handle: ") + hipGetErrorString(err);
    if (FirstTime(reason)) {
      MORI_IO_WARN("XGMI: {} for memory id={}; peers cannot reach such memory over XGMI", reason,
                   desc.id);
    } else {
      MORI_IO_DEBUG("XGMI: {} for memory id={}", reason, desc.id);
    }
    return;
  }

  static_assert(sizeof(handle) == kIpcHandleSize, "IPC handle size mismatch");
  std::memcpy(desc.ipcHandle.data(), &handle, sizeof(handle));

  std::unique_lock<std::shared_mutex> lock(ipcMutex);
  localIpcHandles[desc.id] = handle;
  MORI_IO_TRACE("XGMI: Registered memory id={}, addr={}, size={}, ipcOffset={}", desc.id, desc.data,
                desc.size, desc.ipcOffset);
}

void XgmiBackend::DeregisterMemory(const MemoryDesc& desc) {
  {
    std::unique_lock<std::shared_mutex> lock(ipcMutex);
    localIpcHandles.erase(desc.id);
  }
  InvalidateSessionsForMemory(desc.id);
  MORI_IO_TRACE("XGMI: Deregistered memory id={}", desc.id);
}

void* XgmiBackend::GetRemappedAddress(const MemoryDesc& desc, int localDeviceId) {
  if (desc.engineKey == myEngKey) {
    // Same process: desc.data is already a valid local VA (offset baked in).
    return reinterpret_cast<void*>(desc.data);
  }

  // hipIpcOpenMemHandle remaps the *allocation base*; reconstruct the exact
  // remote address by adding the registered sub-region's offset within that
  // allocation (desc.ipcOffset, 0 for whole-allocation registrations).
  IpcCacheKey cacheKey{desc.engineKey, desc.id, localDeviceId};
  // The mapped address, nullptr on a stale handle; nullopt when not mapped yet.
  auto lookup = [&]() -> std::optional<void*> {
    auto it = remoteIpcHandles.find(cacheKey);
    if (it == remoteIpcHandles.end() || it->second.remappedAddr == nullptr) return std::nullopt;
    if (std::memcmp(&it->second.handle, desc.ipcHandle.data(), kIpcHandleSize) != 0) {
      MORI_IO_WARN(
          "XGMI: memory id={} of engine {} has another IPC handle than the one mapped: the "
          "engine was restarted without being deregistered",
          desc.id, desc.engineKey);
      return nullptr;
    }
    return static_cast<char*>(it->second.remappedAddr) + desc.ipcOffset;
  };
  {
    std::shared_lock<std::shared_mutex> rlock(ipcMutex);
    if (auto addr = lookup()) return *addr;
  }
  // Held through the open: each open takes a reference, and DeregisterRemoteEngine drops one.
  std::unique_lock<std::shared_mutex> wlock(ipcMutex);
  if (auto addr = lookup()) return *addr;

  hipIpcMemHandle_t handle;
  static_assert(sizeof(handle) == kIpcHandleSize, "IPC handle size mismatch");
  std::memcpy(&handle, desc.ipcHandle.data(), sizeof(handle));

  ScopedHipDeviceGuard deviceGuard;
  hipError_t err = hipSetDevice(localDeviceId);
  if (err != hipSuccess) {
    MORI_IO_WARN("XGMI: Failed to set device {} for IPC open: {}", localDeviceId,
                 hipGetErrorString(err));
    return nullptr;
  }

  void* remappedBase = nullptr;
  err = hipIpcOpenMemHandle(&remappedBase, handle, hipIpcMemLazyEnablePeerAccess);
  if (err != hipSuccess) {
    hipError_t clearErr = hipGetLastError();
    if (clearErr != hipSuccess) {
      MORI_IO_WARN("XGMI: Failed to clear IPC open error: {}", hipGetErrorString(clearErr));
    }
    auto visibleRemoteDevice = ResolveVisibleDeviceId(desc);
    if (visibleRemoteDevice.has_value() && IsSameProcessEngine(desc.engineKey) &&
        IsP2PAccessible(localDeviceId, visibleRemoteDevice.value())) {
      MORI_IO_TRACE("XGMI: IPC failed, using direct P2P pointer for id={}", desc.id);
      return reinterpret_cast<void*>(desc.data);
    }
    MORI_IO_WARN("XGMI: Failed to open IPC handle for id={} on device {}: {}", desc.id,
                 localDeviceId, hipGetErrorString(err));
    return nullptr;
  }

  remoteIpcHandles[cacheKey] = {handle, remappedBase, desc.size};
  MORI_IO_TRACE("XGMI: Opened IPC handle for id={} on device {}, base={}, ipcOffset={}", desc.id,
                localDeviceId, reinterpret_cast<uintptr_t>(remappedBase), desc.ipcOffset);
  return static_cast<char*>(remappedBase) + desc.ipcOffset;
}

void XgmiBackend::ReadWrite(const MemoryDesc& localDest, size_t localOffset,
                            const MemoryDesc& remoteSrc, size_t remoteOffset, size_t size,
                            TransferStatus* status, TransferUniqueId id, bool isRead) {
  std::shared_ptr<XgmiBackendSession> sess = GetOrCreateSessionCached(localDest, remoteSrc);
  if (sess == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, IsDeregistered(remoteSrc.engineKey)
                                                  ? kDeregisteredText
                                                  : "XGMI: Failed to create session");
    return;
  }

  sess->ReadWrite(localOffset, remoteOffset, size, status, id, isRead);
}

void XgmiBackend::BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                 const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                 const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                                 bool isRead) {
  std::shared_ptr<XgmiBackendSession> sess = GetOrCreateSessionCached(localDest, remoteSrc);
  if (sess == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, IsDeregistered(remoteSrc.engineKey)
                                                  ? kDeregisteredText
                                                  : "XGMI: Failed to create session");
    return;
  }

  sess->BatchReadWrite(localOffsets, remoteOffsets, sizes, status, id, isRead);
}

void XgmiBackend::BatchReadWriteStrided(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                        const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                        const SizeVec& sizes, const SizeVec& rows,
                                        const SizeVec& localPitches, const SizeVec& remotePitches,
                                        TransferStatus* status, TransferUniqueId id, bool isRead) {
  std::shared_ptr<XgmiBackendSession> sess = GetOrCreateSessionCached(localDest, remoteSrc);
  if (sess == nullptr) {
    status->Update(StatusCode::ERR_BAD_STATE, IsDeregistered(remoteSrc.engineKey)
                                                  ? kDeregisteredText
                                                  : "XGMI: Failed to create session");
    return;
  }

  sess->BatchReadWriteStrided(localOffsets, remoteOffsets, sizes, rows, localPitches, remotePitches,
                              status, id, isRead);
}

BackendSession* XgmiBackend::CreateSession(const MemoryDesc& local, const MemoryDesc& remote) {
  // Held to the end: a deregistration of the engine waits, then closes the mapping opened here.
  std::shared_ptr<XgmiPeerState> peer = PeerStateFor(remote.engineKey);
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) {
    MORI_IO_WARN("XGMI: Engine {} was deregistered while a session to it was created",
                 remote.engineKey);
    return nullptr;
  }
  int localDevice = local.deviceId;
  void* localAddr = GetRemappedAddress(local, localDevice);

  auto visibleRemote = LookupVisibleDevice(remote.deviceBusId);
  if (visibleRemote.has_value()) {
    // Visible path: remote GPU is in HIP_VISIBLE_DEVICES
    int remoteDevice = visibleRemote.value();
    void* remoteAddr = GetRemappedAddress(remote, localDevice);
    if (localAddr == nullptr || remoteAddr == nullptr) {
      MORI_IO_WARN("XGMI: Failed to remap memory (local id={}, remote id={})", local.id, remote.id);
      return nullptr;
    }
    bool ipcSession = (remote.engineKey != myEngKey);

    if (!IsP2PAccessible(localDevice, remoteDevice)) {
      MORI_IO_WARN("XGMI: P2P access not available between devices {} and {}", localDevice,
                   remoteDevice);
    }

    return new XgmiBackendSession(config, localAddr, remoteAddr, localDevice, remoteDevice,
                                  ipcSession, this, streamPool.get(), eventPool.get(), peer,
                                  SdmaPathsFor(local, localAddr, remote, remoteAddr));
  }

  // Hidden-device path: remote GPU is not visible, use IPC on localDevice
  void* remoteAddr = GetRemappedAddress(remote, localDevice);
  if (localAddr == nullptr || remoteAddr == nullptr) {
    MORI_IO_WARN("XGMI: Failed to remap hidden-device memory (local id={}, remote id={})", local.id,
                 remote.id);
    return nullptr;
  }

  MORI_IO_INFO("XGMI: Created hidden-device IPC session (local id={}, remote id={}, device={})",
               local.id, remote.id, localDevice);
  auto* hidden = new XgmiBackendSession(config, localAddr, remoteAddr, localDevice, localDevice,
                                        true, this, streamPool.get(), eventPool.get(), peer,
                                        SdmaPathsFor(local, localAddr, remote, remoteAddr));
  hidden->hiddenRemote = true;
  return hidden;
}

std::shared_ptr<XgmiBackendSession> XgmiBackend::GetOrCreateSessionCached(
    const MemoryDesc& local, const MemoryDesc& remote) {
  SessionCacheKey key{remote.engineKey, local.id, remote.id};

  std::shared_ptr<XgmiPeerState> peer = PeerStateFor(remote.engineKey);

  {
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    auto it = sessionCache.find(key);
    if (it != sessionCache.end()) {
      if (it->second.remoteIpcHandle != remote.ipcHandle) {
        MORI_IO_WARN(
            "XGMI: memory id={} of engine {} has another IPC handle than its session's: the engine "
            "was restarted without being deregistered",
            remote.id, remote.engineKey);
        return nullptr;
      }
      return it->second.session;
    }
  }
  // Made without the cache's lock, which every transfer takes: mapping memory and trying SDMA
  // engines take long. As in CreateSession, and a session of a deregistered engine is not cached:
  // the deregistration waits for this lock, then clears the cache.
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) return nullptr;

  void* localAddr = reinterpret_cast<void*>(local.data);
  int localDevice = local.deviceId;

  int remoteDevice;
  bool ipcSession;
  auto visibleRemote = LookupVisibleDevice(remote.deviceBusId);
  if (visibleRemote.has_value()) {
    remoteDevice = visibleRemote.value();
    ipcSession = (remote.engineKey != myEngKey);
    if (!IsP2PAccessible(localDevice, remoteDevice)) {
      MORI_IO_WARN("XGMI: P2P access not available between devices {} and {}", localDevice,
                   remoteDevice);
    }
  } else {
    // Hidden-device path
    remoteDevice = localDevice;
    ipcSession = true;
  }

  void* remoteAddr = GetRemappedAddress(remote, localDevice);
  if (remoteAddr == nullptr) {
    MORI_IO_WARN(
        "XGMI: Failed to remap remote memory for session creation (local.id={}, remote.id={}, "
        "localDevice={}, remoteDevice={})",
        local.id, remote.id, localDevice, remoteDevice);
    return nullptr;
  }

  auto sess = std::make_shared<XgmiBackendSession>(
      config, localAddr, remoteAddr, localDevice, remoteDevice, ipcSession, this, streamPool.get(),
      eventPool.get(), peer, SdmaPathsFor(local, localAddr, remote, remoteAddr));
  sess->hiddenRemote = !visibleRemote.has_value();
  MORI_IO_TRACE("XGMI: Created session for local.id={}, remote.id={}", local.id, remote.id);
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  // Another thread may have been first.
  return sessionCache.try_emplace(key, CachedSession{sess, remote.ipcHandle}).first->second.session;
}

void XgmiBackend::InvalidateSessionsForMemory(MemoryUniqueId id) {
  std::lock_guard<std::mutex> lock(sessionCacheMu);
  for (auto it = sessionCache.begin(); it != sessionCache.end();) {
    if (it->first.localMemId == id || it->first.remoteMemId == id) {
      it = sessionCache.erase(it);
    } else {
      ++it;
    }
  }
}

bool XgmiBackend::PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                           TransferStatus* status) {
  return false;
}

bool XgmiBackend::CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const {
  if (local.loc != MemoryLocationType::GPU || remote.loc != MemoryLocationType::GPU) {
    return false;
  }

  if (!IsSameNodeEngine(remote.engineKey)) {
    return false;
  }

  if (remote.deviceBusId.empty()) {
    return false;
  }

  // Visible fast path: remote GPU is in this process's HIP_VISIBLE_DEVICES
  auto visibleRemote = LookupVisibleDevice(remote.deviceBusId);
  if (visibleRemote.has_value()) {
    return IsP2PAccessible(local.deviceId, visibleRemote.value());
  }

  // Hidden-device path: remote GPU is not visible but may be on the same XGMI hive
  if (IsIpcHandleEmpty(remote.ipcHandle)) {
    return false;
  }
  return IsTopologyEligible(local.deviceId, remote.deviceBusId);
}

}  // namespace io
}  // namespace mori
