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
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "mori/io/env.hpp"
#include "mori/io/logging.hpp"
#include "mori/utils/hip_drain.hpp"
#include "mori/utils/host_utils.hpp"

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
  std::shared_ptr<XgmiAdmission> admission;  // null for a transfer within this engine
  XgmiInFlightMonitor* monitor{nullptr};     // null as well then
  XgmiInFlightMonitor::Ticket ticket;
  std::once_flag completionOnce;
  std::atomic<bool> completed{false};
  std::mutex eventMu;

  void FinalizeBlocking() {
    std::lock_guard<std::mutex> lock(eventMu);
    std::call_once(completionOnce, [this]() {
      hipError_t err = hipEventSynchronize(event);
      if (err == hipSuccess) {
        if (admission) admission->Finished();
        status->SetCode(StatusCode::SUCCESS);
      } else {
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("XGMI: hipEventSynchronize failed: ") + hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
      if (monitor) monitor->Remove(&ticket);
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
        if (admission) admission->Finished();
        status->SetCode(StatusCode::SUCCESS);
      } else {
        status->Update(StatusCode::ERR_GPU_OP,
                       std::string("XGMI: hipEventQuery failed: ") + hipGetErrorString(err));
      }
      if (cleanup) cleanup();
      eventPool->PutEvent(event, eventDevice);
      completed.store(true, std::memory_order_release);
      if (monitor) monitor->Remove(&ticket);
    });
  }

  // For the monitor: counts the transfer out if the GPU has finished it. Leaves the status
  // alone, which the application may have dropped. False when nothing will ever count it out:
  // it completed with an error that leaves open whether the GPU finished it.
  bool PollAdmission() {
    // Taken by FinalizeBlocking for as long as it waits; that counts the transfer out.
    std::unique_lock<std::mutex> lock(eventMu, std::try_to_lock);
    if (!lock.owns_lock()) return true;
    if (completed.load(std::memory_order_acquire)) return admission->IsFinished();
    if (hipEventQuery(event) == hipSuccess) {
      admission->Finished();
    } else {
      (void)hipGetLastError();
    }
    return true;
  }
};

// Counts out a transfer that ends before its completion is armed. One that already gave the
// GPU something, such as the first segments of a batch whose next one failed, is waited for.
class AdmissionGuard {
 public:
  explicit AdmissionGuard(std::shared_ptr<XgmiAdmission> admission)
      : admission_(std::move(admission)) {}
  ~AdmissionGuard() {
    if (!admission_) return;
    if (stream_ != nullptr && hipStreamSynchronize(stream_) != hipSuccess) {
      (void)hipGetLastError();
      MORI_IO_WARN(
          "XGMI: a failed transfer may still be running; a fence of this engine by its peer "
          "cannot succeed before this process exits");
      return;
    }
    admission_->Finished();
  }
  AdmissionGuard(const AdmissionGuard&) = delete;
  AdmissionGuard& operator=(const AdmissionGuard&) = delete;

  // From here on `stream` may hold work of the transfer.
  void Submitting(hipStream_t stream) { stream_ = stream; }
  const std::shared_ptr<XgmiAdmission>& Get() const { return admission_; }
  void Release() { admission_.reset(); }

 private:
  std::shared_ptr<XgmiAdmission> admission_;
  hipStream_t stream_{nullptr};
};

void ArmTransferCompletion(TransferStatus* status, hipEvent_t event, int eventDevice,
                           EventPool* eventPool, XgmiBackend* backend, AdmissionGuard* guard,
                           std::function<void()> cleanup = {}) {
  auto completion = std::make_shared<TransferCompletion>();
  completion->status = status;
  completion->event = event;
  completion->eventDevice = eventDevice;
  completion->eventPool = eventPool;
  completion->cleanup = std::move(cleanup);
  completion->admission = guard->Get();
  if (completion->admission) {
    completion->monitor = &backend->InFlight();
    completion->monitor->Add(
        completion->admission, [completion]() { return completion->PollAdmission(); },
        &completion->ticket);
    guard->Release();  // only now: if that throws, the guard still has to see it through
  }
  status->SetWaitCallback([completion]() { completion->FinalizeBlocking(); });
  status->SetProgressCallback([completion]() { completion->FinalizeNonBlocking(); });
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
                                       std::shared_ptr<XgmiPeerState> peer)
    : config(config),
      localAddr(localAddr),
      remoteAddr(remoteAddr),
      localDevice(localDevice),
      remoteDevice(remoteDevice),
      isIpcSession(isIpcSession),
      backend(backend),
      streamPool(streamPool),
      eventPool(eventPool),
      peer(std::move(peer)) {}

namespace {

constexpr const char* kDeregisteredText =
    "XGMI: the remote engine was deregistered; create a new session after registering it again";
constexpr const char* kGateLostText =
    "XGMI: the remote engine did not hand out its transfer gate; register it again to use XGMI "
    "with it";

// Held while a transfer is issued, so a deregistration of the engine waits for it before
// closing the mapping it copies to or from.
std::shared_lock<std::shared_mutex> LockPeer(const std::shared_ptr<XgmiPeerState>& peer) {
  return peer ? std::shared_lock<std::shared_mutex>(peer->mu)
              : std::shared_lock<std::shared_mutex>();
}

constexpr const char* kFencedText =
    "XGMI: the remote engine is fenced, or has fenced this one; transfers are refused until the "
    "fence is lifted";

}  // namespace

std::shared_ptr<XgmiAdmission> XgmiAdmission::Enter(const std::shared_ptr<XgmiPeerState>& peer) {
  // Allocated first: a transfer counted in without one would never be counted out.
  std::shared_ptr<XgmiAdmission> admission(new XgmiAdmission(peer));
  if (!peer->ownGate.Enter()) return nullptr;
  if (!admission->peerGate_ || admission->peerGate_->Enter()) return admission;
  peer->ownGate.Leave();
  return nullptr;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                       XgmiInFlightMonitor                                      */
/* ---------------------------------------------------------------------------------------------- */

XgmiInFlightMonitor::~XgmiInFlightMonitor() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void XgmiInFlightMonitor::Add(std::shared_ptr<XgmiAdmission> admission, std::function<bool()> poll,
                              Ticket* ticket) {
  std::list<Entry> entry;  // allocated outside the lock
  entry.push_back({std::move(admission), std::move(poll), ticket});
  bool wake;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!thread_.joinable()) thread_ = std::thread([this] { Run(); });
    ticket->entry = entry.begin();
    ticket->listed = true;
    entries_.splice(entries_.end(), entry);
    wake = asleep_;
  }
  if (wake) cv_.notify_one();
}

void XgmiInFlightMonitor::Remove(Ticket* ticket) {
  std::list<Entry> over;  // destroyed after the lock is released
  std::lock_guard<std::mutex> lock(mu_);
  if (!ticket->listed) return;
  ticket->listed = false;
  over.splice(over.end(), entries_, ticket->entry);
}

bool XgmiInFlightMonitor::Poll(const XgmiPeerState* peer) {
  std::list<Entry> over;
  std::lock_guard<std::mutex> lock(mu_);
  const auto ofPeer = [&](const Entry& e) { return e.admission->Peer().get() == peer; };
  PollLocked(ofPeer, &over);
  return std::any_of(entries_.begin(), entries_.end(), ofPeer);
}

void XgmiInFlightMonitor::PollLocked(const std::function<bool(const Entry&)>& which,
                                     std::list<Entry>* over) {
  for (auto it = entries_.begin(); it != entries_.end();) {
    const auto entry = it++;
    if (entry->admission->IsFinished() ||
        (which(*entry) && (!entry->poll() || entry->admission->IsFinished()))) {
      entry->ticket->listed = false;
      over->splice(over->end(), entries_, entry);
    }
  }
}

void XgmiInFlightMonitor::Run() {
  constexpr auto kLook = std::chrono::milliseconds(1);
  // Transfers whose status the application dropped are counted out by this alone, at the second
  // sweep that meets them. The others are over by then, and are spared the query.
  constexpr auto kSweep = std::chrono::milliseconds(50);
  // Goes to sleep only after so many looks at nothing: a wake-up costs the submitting thread more
  // than all else here.
  constexpr int kLooksBeforeSleep = 100;
  auto lastSweep = std::chrono::steady_clock::now();
  int idleLooks = 0;
  std::unique_lock<std::mutex> lock(mu_);
  while (true) {
    if (idleLooks >= kLooksBeforeSleep) {
      asleep_ = true;
      cv_.wait(lock, [&] { return stop_ || !entries_.empty(); });
      asleep_ = false;
    }
    if (cv_.wait_for(lock, kLook, [&] { return stop_; })) return;
    idleLooks = entries_.empty() ? idleLooks + 1 : 0;
    const auto now = std::chrono::steady_clock::now();
    const bool sweep = now - lastSweep >= kSweep;
    if (sweep) lastSweep = now;
    std::list<Entry> over;
    PollLocked([&](const Entry& e) { return (sweep && e.swept) || e.admission->Fenced(); }, &over);
    if (sweep) {
      for (Entry& e : entries_) e.swept = true;
    }
    if (!over.empty()) {
      lock.unlock();
      over.clear();
      lock.lock();
    }
  }
}

void XgmiBackendSession::ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                                   TransferStatus* status, TransferUniqueId id, bool isRead) {
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) {
    status->Update(StatusCode::ERR_BAD_STATE, kDeregisteredText);
    return;
  }
  std::shared_ptr<XgmiAdmission> admission = peer ? XgmiAdmission::Enter(peer) : nullptr;
  if (peer && !admission) {
    status->Update(StatusCode::ERR_BAD_STATE, kFencedText);
    return;
  }
  AdmissionGuard guard(std::move(admission));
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

  guard.Submitting(stream);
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
  ArmTransferCompletion(status, event, dstDevice, eventPool, backend, &guard);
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

  std::shared_ptr<XgmiAdmission> admission = peer ? XgmiAdmission::Enter(peer) : nullptr;
  if (peer && !admission) {
    status->Update(StatusCode::ERR_BAD_STATE, kFencedText);
    return;
  }
  AdmissionGuard guard(std::move(admission));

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

  // Sort indices by remote offset to maximize contiguous-run merging
  std::vector<size_t> indices(batchSize);
  std::iota(indices.begin(), indices.end(), 0);
  if (!std::is_sorted(remoteOffsets.begin(), remoteOffsets.end())) {
    std::sort(indices.begin(), indices.end(),
              [&](size_t a, size_t b) { return remoteOffsets[a] < remoteOffsets[b]; });
  }

  struct MergedSeg {
    size_t localOff;
    size_t remoteOff;
    size_t sz;
  };
  std::vector<MergedSeg> segments;
  segments.reserve(batchSize);

  for (size_t i = 0; i < batchSize; ++i) {
    size_t idx = indices[i];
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

  // Strided entries go first, on the same stream; if HIP rejects them, their rows join the rest.
  const bool rectsIssued =
      !rects.empty() &&
      IssueRectCopies(rects, isRead, srcDevice == dstDevice && !hiddenRemote,
                      static_cast<char*>(localAddr), static_cast<char*>(remoteAddr), stream);
  if (!rects.empty() && !rectsIssued) {
    for (const Rect& rc : rects)
      for (size_t r = 0; r < rc.rows; ++r)
        segments.push_back(
            {rc.localOff + r * rc.localPitch, rc.remoteOff + r * rc.remotePitch, rc.sz});
  }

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
      guard.Submitting(stream);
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
        ArmTransferCompletion(status, event, kernelDevice, eventPool, backend, &guard);
      } else {
        ArmTransferCompletion(status, event, kernelDevice, eventPool, backend, &guard,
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

  guard.Submitting(stream);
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
  ArmTransferCompletion(status, event, eventDevice, eventPool, backend, &guard);
  MORI_IO_TRACE("XGMI: Batch transfer via hipMemcpy, id={}, segments={}, isRead={}", id,
                segments.size(), isRead);
}

bool XgmiBackendSession::Alive() const {
  auto peerLock = LockPeer(peer);
  return !peer || (!peer->deregistered && !peer->Fenced());
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           XgmiBackend                                          */
/* ---------------------------------------------------------------------------------------------- */

XgmiBackend::XgmiBackend(EngineKey k, const IOEngineConfig& engConfig,
                         const XgmiBackendConfig& beConfig, std::shared_ptr<XgmiFenceRecord> record)
    : myEngKey(k),
      config(beConfig),
      record_(record ? std::move(record) : std::make_shared<XgmiFenceRecord>()),
      remoteEnginesMu(record_->mu),
      myPid(static_cast<int>(getpid())) {
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  myHostname = std::string(hostname);
  myNodeId = mori::ResolveNodeId(myHostname);

  streamPool = std::make_unique<StreamPool>(config.numStreams);
  eventPool = std::make_unique<EventPool>(config.numEvents);

  if (!record_->gateServer.Running()) {
    MORI_IO_WARN("XGMI: cannot hand out transfer gates; fencing a peer on this node will fail");
  }

  InitializeP2PAccess();

  std::stringstream ss;
  ss << config;
  MORI_IO_INFO("XgmiBackend created with config: {} node_id: {} hostname: {}", ss.str().c_str(),
               myNodeId.c_str(), myHostname.c_str());
}

XgmiBackend::~XgmiBackend() {
  // Tell the peers this engine went through a gate of that it is done with their memory.
  for (auto& [key, state] : record_->peerStates) {
    std::unique_lock<std::shared_mutex> lock(state->mu);
    state->deregistered = true;
    if (!state->ownGate.Drained()) {
      streamPool->SynchronizeAll();
      (void)inFlight_.Poll(state.get());
    }
    if (state->peerGate && state->peerGate->Drained()) state->peerGate->detached.store(1);
    if (!state->ownGate.Drained()) record_->retiring[key].push_back(state);
  }
  record_->peerStates.clear();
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

XgmiFenceRecord::XgmiFenceRecord() {
  int timeoutMs = static_cast<int>(fenceTimeout.count());
  env::Override("MORI_IO_XGMI_FENCE_TIMEOUT_MS", timeoutMs, mori::env::detail::ParsePositiveInt);
  fenceTimeout = std::chrono::milliseconds(timeoutMs);
}

FenceResult XgmiFenceRecord::Fence(const EngineKey& remote) {
  const auto deadline = std::chrono::steady_clock::now() + fenceTimeout;
  // Of the current registration, and of earlier ones this engine's own transfers still run for.
  std::vector<std::shared_ptr<XgmiPeerState>> states;
  std::vector<std::optional<xgmi::GateId>> incarnations;
  // Whether the peer may have come at our memory without a gate. Not unless we exported some,
  // and not one known to sit on another node. Any other peer is assumed to be on this node,
  // including one we have no record of: it may have our memory descriptor from elsewhere, and
  // deregistering it does not revoke a mapping it holds.
  bool mayBypass = exportedMemory.load(std::memory_order_acquire);
  {
    std::lock_guard<std::mutex> lock(mu);
    if (gpuMemory.load(std::memory_order_acquire) && peersInThisProcess.count(remote) != 0) {
      mayBypass = true;
    }
    fencedPeers.insert(remote);
    auto stateIt = peerStates.find(remote);
    if (stateIt != peerStates.end()) states.push_back(stateIt->second);
    auto old = retiring.find(remote);
    if (old != retiring.end()) states.insert(states.end(), old->second.begin(), old->second.end());
    auto it = peerOnThisNodeSeen.find(remote);
    if (it != peerOnThisNodeSeen.end() && !it->second) mayBypass = false;
    auto seen = peerIncarnationsSeen.find(remote);
    if (mayBypass && seen != peerIncarnationsSeen.end()) {
      for (const Incarnation& incarnation : seen->second) incarnations.push_back(incarnation.id);
    }
    // Both, whatever is returned below; a gate handed out later starts closed. Under the lock,
    // as an unfence opens them.
    for (auto& state : states) state->ownGate.closed.store(1);
    gateServer.Close(remote);
  }
  // An earlier process of the key may have come to the gate, wherever the registered one is. One
  // that comes only now finds it closed.
  const bool viaGate = gateServer.HasAttached(remote);

  auto pause = std::chrono::microseconds(50);
  while (true) {
    const bool ownDrained = std::all_of(states.begin(), states.end(),
                                        [](const auto& state) { return state->ownGate.Drained(); });
    // XGMI has nothing to do with this peer.
    if (ownDrained && !mayBypass && !viaGate) return FenceResult{};
    xgmi::GateServer::Verdict verdict;
    if (mayBypass || viaGate) {
      verdict = gateServer.Check(remote, incarnations);
    } else {
      verdict.safe = true;
    }
    if (ownDrained && verdict.safe) {
      FenceResult result;
      result.supported = true;
      result.peerKnown = true;
      result.endpointsFenced = verdict.gatesClosed;
      return result;
    }
    if (!verdict.canChange || std::chrono::steady_clock::now() >= deadline) {
      FenceResult result =
          UncutPath(remote, "XGMI",
                    verdict.safe ? "this engine's own transfers with its memory are still in flight"
                                 : verdict.reason);
      result.endpointsFenced = verdict.gatesClosed;
      result.endpointsFailed = verdict.gatesFailed + (ownDrained ? 0 : 1);
      return result;
    }
    std::this_thread::sleep_for(pause);
    pause = std::min(pause * 2, std::chrono::microseconds(1000));
  }
}

bool XgmiFenceRecord::Unfence(const EngineKey& remote) {
  std::lock_guard<std::mutex> lock(mu);
  if (fencedPeers.erase(remote) == 0) return false;
  gateServer.Open(remote);
  auto it = peerStates.find(remote);
  if (it != peerStates.end()) it->second->ownGate.closed.store(0);
  return true;
}

bool XgmiFenceRecord::NotePeer(const EngineDesc& peer, const std::string& myNodeId,
                               const std::string& myHostname, int myPid) {
  std::lock_guard<std::mutex> lock(mu);
  const bool sameNode = !myNodeId.empty() && !peer.nodeId.empty() ? peer.nodeId == myNodeId
                                                                  : peer.hostname == myHostname;
  // Once seen on this node, always: re-registering the key from another node does not
  // revoke a mapping the earlier incarnation may still hold.
  bool& onThisNode = peerOnThisNodeSeen[peer.key];
  onThisNode = onThisNode || sameNode;
  if (!sameNode) return false;
  if (static_cast<int>(peer.pid) == myPid) peersInThisProcess.insert(peer.key);
  auto blob = peer.backendDescs.find(BackendType::XGMI);
  const auto id =
      blob == peer.backendDescs.end() ? std::nullopt : xgmi::DecodeGateBlob(blob->second);
  auto& seen = peerIncarnationsSeen[peer.key];
  for (Incarnation& known : seen) {
    if (known.number != peer.incarnation) continue;
    if (known.id == id) return true;
    if (peer.incarnation == 0) continue;
    // Described before and after it created its XGMI backend. The id tells more: it has to show
    // up at the gate, which it does only once no copy it made without one is left.
    if (!known.id) known.id = id;
    if (!id || known.id == id) return true;
  }
  seen.push_back({peer.incarnation, id});
  return true;
}

FenceResult XgmiBackend::FenceRemoteEngine(const EngineKey& remote) {
  return remote == myEngKey ? FenceResult{} : record_->Fence(remote);
}

bool XgmiBackend::UnfenceRemoteEngine(const EngineKey& remote) { return record_->Unfence(remote); }

DescBlob XgmiBackend::GetEngineDescBlob() const {
  return record_->gateServer.Running() ? xgmi::EncodeGateBlob(record_->gateServer.Id())
                                       : DescBlob{};
}

void XgmiBackend::RegisterRemoteEngine(const EngineDesc& desc) {
  // Not while the key is being deregistered: its old mappings are closed first.
  const auto lifecycle = LockLifecycle(desc.key);
  if (desc.key != myEngKey && record_->NotePeer(desc, myNodeId, myHostname, myPid)) {
    AttachToPeer(desc);
  }
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  remoteEngines[desc.key] = desc;
  MORI_IO_TRACE("XGMI: Registered remote engine {} hostname {}", desc.key, desc.hostname);
}

std::unique_lock<std::mutex> XgmiBackend::LockLifecycle(const EngineKey& key) {
  std::mutex* mu;
  {
    std::lock_guard<std::mutex> lock(peerLifecycleMapMu_);
    mu = &peerLifecycleMu_[key];  // stays where it is, and is never erased
  }
  return std::unique_lock<std::mutex>(*mu);
}

bool XgmiBackend::DrainUngated(const std::vector<std::shared_ptr<XgmiPeerState>>& states) {
  const auto deadline = std::chrono::steady_clock::now() + record_->fenceTimeout;
  while (true) {
    bool drained = true;
    bool mayDrain = true;
    for (const auto& state : states) {
      if (state->peerGate || state->ownGate.Drained()) continue;
      const bool listed = inFlight_.Poll(state.get());
      if (state->ownGate.Drained()) continue;
      drained = false;
      // One that is not listed any more has an outcome that will never be known.
      mayDrain = mayDrain && listed;
    }
    if (drained) return true;
    if (!mayDrain || std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

void XgmiBackend::AttachToPeer(const EngineDesc& desc) {
  auto blob = desc.backendDescs.find(BackendType::XGMI);
  const auto id =
      blob == desc.backendDescs.end() ? std::nullopt : xgmi::DecodeGateBlob(blob->second);

  std::shared_ptr<XgmiPeerState> state;
  // Without a gate the peer cannot tell that this engine copies into its memory. That is let
  // pass only where no gate can be had at all, and never for an engine whose gate this one has
  // used, as that engine relies on it.
  bool required = false;
  // Of earlier registrations of the key, with copies that are not known to have finished.
  std::vector<std::shared_ptr<XgmiPeerState>> earlier;
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    auto retiring = record_->retiring.find(desc.key);
    if (retiring != record_->retiring.end()) earlier = retiring->second;
  }
  // The application may have dropped their status, and the monitor not looked since.
  for (const auto& old : earlier) (void)inFlight_.Poll(old.get());
  earlier.clear();
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    SweepRetiring(desc.key);
    auto retiring = record_->retiring.find(desc.key);
    if (retiring != record_->retiring.end()) earlier = retiring->second;
    required = record_->gatedIncarnations.count(desc.incarnation) != 0;
    if (!id && !required) {
      gateLost_.erase(desc.key);
      return;
    }
    auto& slot = record_->peerStates[desc.key];
    if (!slot) {
      slot = std::make_shared<XgmiPeerState>();
      if (record_->fencedPeers.count(desc.key) != 0) slot->ownGate.closed.store(1);
    }
    state = slot;
  }
  {
    // Registered again without being deregistered.
    std::shared_lock<std::shared_mutex> lock(state->mu);
    if (state->peerGate && (!id || state->peerGateId == *id)) return;
    if (required && !state->peerGate) {
      // Nothing may pass without a gate in the meantime.
      std::lock_guard<std::mutex> enginesLock(remoteEnginesMu);
      gateLost_.insert(desc.key);
    }
  }
  std::string error;
  bool unreachable = false;
  std::shared_ptr<xgmi::GatePage> gate;
  // Takes seconds if the peer is stopped. So no transfer waits for it, nor any other peer.
  if (id) {
    gate = xgmi::AttachGate(*id, record_->gateServer.Id(), myEngKey, &error, &unreachable);
  } else {
    error = "its description names none";
  }
  bool ungatedLeft = false;
  {
    // Only this function sets peerGate, and not twice at a time for a key.
    std::unique_lock<std::shared_mutex> lock(state->mu);
    if (gate && !state->peerGate) {
      // Copies made without a gate, until now or under an earlier registration, are not counted
      // on it, so it could not vouch for them. No new ones start while the lock is held.
      earlier.push_back(state);
      ungatedLeft = !DrainUngated(earlier);
    }
    if (gate && !ungatedLeft) {
      // From here on the peer counts on the gate.
      gate->attached.store(1);
      state->peerGate = std::move(gate);
      state->peerGateId = *id;
      std::lock_guard<std::mutex> enginesLock(remoteEnginesMu);
      record_->gatesUsed.insert(*id);
      record_->gatedIncarnations.insert(desc.incarnation);
      gateLost_.erase(desc.key);
      return;
    }
    if (!ungatedLeft && state->peerGate) {
      MORI_IO_WARN("XGMI: no new transfer gate from engine {}: {}. Keeping the one it gave before",
                   desc.key, error);
      return;
    }
  }
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  if (ungatedLeft && !required) {
    MORI_IO_WARN(
        "XGMI: not using the transfer gate of engine {}: copies made without it are not known to "
        "have finished. Transfers work, but a fence of this engine by that one will fail until it "
        "is registered here again with those copies finished",
        desc.key);
    gateLost_.erase(desc.key);
    return;
  }
  if (unreachable && !required) {
    MORI_IO_WARN(
        "XGMI: engine {} hands out transfer gates, but not within reach: {}. Transfers work, but a "
        "fence of this engine by that one will fail",
        desc.key, error);
    gateLost_.erase(desc.key);
    return;
  }
  if (ungatedLeft) error = "copies made without one are not known to have finished";
  MORI_IO_WARN(
      "XGMI: no transfer gate from engine {}: {}. Not using XGMI with it until it is "
      "registered again",
      desc.key, error);
  gateLost_.insert(desc.key);
}

bool XgmiBackend::IsOwn(const MemoryDesc& local) const {
  if (local.engineKey == myEngKey) return true;
  MORI_IO_WARN("XGMI: local memory id={} belongs to engine {}, not to this one", local.id,
               local.engineKey);
  return false;
}

bool XgmiBackend::GateGuards(const std::shared_ptr<XgmiPeerState>& peer,
                             const MemoryDesc& remote) const {
  if (!peer) return true;
  auto blob = remote.backendDescs.find(BackendType::XGMI);
  if (blob == remote.backendDescs.end()) return true;
  const auto id = xgmi::DecodeGateBlob(blob->second);
  if (!id) return true;
  bool guards;
  if (peer->peerGate) {
    guards = peer->peerGateId == *id;
  } else {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    guards = record_->gatesUsed.count(*id) == 0;
  }
  if (!guards) {
    MORI_IO_WARN(
        "XGMI: memory id={} was registered by another engine than the one now registered as {}",
        remote.id, remote.engineKey);
  }
  return guards;
}

std::shared_ptr<XgmiPeerState> XgmiBackend::PeerStateFor(const EngineKey& engineKey) {
  if (engineKey == myEngKey) return nullptr;
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  // Not registered, e.g. deregistered and not registered again: a transfer that chose this
  // backend before the deregistration gets a dead state, not a new one that would map the
  // old engine's memory. CanHandle offers this backend only for registered engines.
  if (remoteEngines.count(engineKey) == 0 || gateLost_.count(engineKey) != 0) {
    auto dead = std::make_shared<XgmiPeerState>();
    dead->deregistered = true;
    return dead;
  }
  auto& state = record_->peerStates[engineKey];
  if (!state) {
    state = std::make_shared<XgmiPeerState>();
    if (record_->fencedPeers.count(engineKey) != 0) state->ownGate.closed.store(1);
  }
  state->used.store(true);
  return state;
}

const char* XgmiBackend::NoSessionText(const EngineKey& engineKey) const {
  constexpr const char* kFailedText = "XGMI: Failed to create session";
  if (engineKey == myEngKey) return kFailedText;
  std::lock_guard<std::mutex> lock(remoteEnginesMu);
  if (remoteEngines.count(engineKey) == 0) return kDeregisteredText;
  return gateLost_.count(engineKey) != 0 ? kGateLostText : kFailedText;
}

void XgmiBackend::DeregisterRemoteEngine(const EngineDesc& desc) {
  const EngineKey& ekey = desc.key;
  const auto lifecycle = LockLifecycle(ekey);
  std::shared_ptr<XgmiPeerState> state;
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    remoteEngines.erase(ekey);
    gateLost_.erase(ekey);
    SweepRetiring(ekey);
    auto it = record_->peerStates.find(ekey);
    if (it != record_->peerStates.end()) {
      state = std::move(it->second);
      record_->peerStates.erase(it);
      record_->retiring[ekey].push_back(state);
    }
  }
  MORI_IO_TRACE("XGMI: Deregistered remote engine {}", ekey);
  if (!state) return;

  // Its sessions refuse transfers from here on. Taking the lock waits out those being issued
  // or created. If the engine restarted under the same key, its memory ids repeat, and a
  // session or mapping kept here would send the next transfer to the dead process's memory.
  {
    std::unique_lock<std::shared_mutex> lock(state->mu);
    state->deregistered = true;
  }
  // No session was ever made to it, so no mapping of its memory is open.
  if (!state->used.load()) {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    SweepRetiring(ekey);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(sessionCacheMu);
    for (auto it = sessionCache.begin(); it != sessionCache.end();) {
      it = it->first.remoteEngineKey == ekey ? sessionCache.erase(it) : std::next(it);
    }
  }
  // Transfers already issued run to their end before the mappings they use are closed.
  streamPool->SynchronizeAll();
  int closed = 0;
  std::unique_lock<std::shared_mutex> lock(ipcMutex);
  for (auto it = remoteIpcHandles.begin(); it != remoteIpcHandles.end();) {
    if (it->first.engineKey != ekey) {
      ++it;
      continue;
    }
    if (it->second.remappedAddr != nullptr) {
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
  (void)inFlight_.Poll(state.get());
  std::lock_guard<std::mutex> enginesLock(remoteEnginesMu);
  SweepRetiring(ekey);
}

void XgmiBackend::SweepRetiring(const EngineKey& key) {
  auto it = record_->retiring.find(key);
  if (it == record_->retiring.end()) return;
  auto& states = it->second;
  states.erase(std::remove_if(states.begin(), states.end(),
                              [](const std::shared_ptr<XgmiPeerState>& state) {
                                if (!state->ownGate.Drained()) return false;
                                if (state->peerGate) state->peerGate->detached.store(1);
                                return true;
                              }),
               states.end());
  if (states.empty()) record_->retiring.erase(it);
}

void XgmiBackend::RegisterMemory(MemoryDesc& desc) {
  if (desc.loc != MemoryLocationType::GPU) {
    MORI_IO_TRACE("XGMI: Skipping non-GPU memory registration for id={}", desc.id);
    return;
  }
  // Reachable even if the IPC export below fails: a peer in this process falls back to the
  // direct P2P pointer (GetRemappedAddress).
  record_->exportedMemory.store(true, std::memory_order_release);
  // Tells peers which gate guards it; the engine key alone may pass to another engine.
  if (record_->gateServer.Running()) {
    desc.backendDescs[BackendType::XGMI] = xgmi::EncodeGateBlob(record_->gateServer.Id());
  }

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
    MORI_IO_WARN("XGMI: Failed to get IPC handle for memory id={}: {}", desc.id,
                 hipGetErrorString(err));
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
  // Not under ipcMutex: session creation takes sessionCacheMu, then ipcMutex.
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
    status->Update(StatusCode::ERR_BAD_STATE, NoSessionText(remoteSrc.engineKey));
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
    status->Update(StatusCode::ERR_BAD_STATE, NoSessionText(remoteSrc.engineKey));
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
  if (!IsOwn(local)) return nullptr;
  // Held to the end: a deregistration of the engine waits, then closes the mapping opened here.
  std::shared_ptr<XgmiPeerState> peer = PeerStateFor(remote.engineKey);
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) {
    MORI_IO_WARN("No session to engine {}. {}", remote.engineKey, NoSessionText(remote.engineKey));
    return nullptr;
  }
  if (!GateGuards(peer, remote)) return nullptr;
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
                                  ipcSession, this, streamPool.get(), eventPool.get(), peer);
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
                                        true, this, streamPool.get(), eventPool.get(), peer);
  hidden->hiddenRemote = true;
  return hidden;
}

std::shared_ptr<XgmiBackendSession> XgmiBackend::GetOrCreateSessionCached(
    const MemoryDesc& local, const MemoryDesc& remote) {
  if (!IsOwn(local)) return nullptr;
  SessionCacheKey key{remote.engineKey, local.id, remote.id};

  // As in CreateSession; a session of a deregistered engine is not cached. Before sessionCacheMu,
  // so that a peer whose lock is held for long does not hold up transfers with others.
  std::shared_ptr<XgmiPeerState> peer = PeerStateFor(remote.engineKey);
  auto peerLock = LockPeer(peer);
  if (peer && peer->deregistered) return nullptr;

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
  if (!GateGuards(peer, remote)) return nullptr;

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

  auto sess = std::make_shared<XgmiBackendSession>(config, localAddr, remoteAddr, localDevice,
                                                   remoteDevice, ipcSession, this, streamPool.get(),
                                                   eventPool.get(), peer);
  sess->hiddenRemote = !visibleRemote.has_value();
  sessionCache[key] = CachedSession{sess, remote.ipcHandle};

  MORI_IO_TRACE("XGMI: Created session for local.id={}, remote.id={}", local.id, remote.id);
  return sess;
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

  if (local.engineKey != myEngKey || !IsSameNodeEngine(remote.engineKey)) {
    return false;
  }

  if (remote.deviceBusId.empty()) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(remoteEnginesMu);
    if (gateLost_.count(remote.engineKey) != 0) return false;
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
