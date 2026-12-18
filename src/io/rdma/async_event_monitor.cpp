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
#include "src/io/rdma/async_event_monitor.hpp"

#include <fcntl.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <optional>
#include <unordered_set>

#include "src/io/rdma/verbs_ops.hpp"

namespace mori {
namespace io {

namespace {

// Each async fd is drained up to this many events per readiness before yielding
// back to epoll, so a single busy context can neither starve the others nor the
// shutdown wake fd. Level-triggered epoll re-reports any remainder.
constexpr int kFairnessCap = 32;
constexpr uint64_t kInjectedTag = uint64_t{1} << 63;

enum class Severity { kInfo, kWarn, kError };
enum class Category { kPort, kQp, kCq, kSrq, kDevice, kOther };

struct EventDescriptor {
  const char* name;  // nullptr for events not in the explicit table
  Severity severity;
  Category category;
  bool queryPort;
};

// Single source of truth for event name, severity, which union member is valid
// and whether a live ibv_query_port() is warranted. WQ_FATAL / speed-change and
// any newer enum fall through to the numeric default without touching the union.
EventDescriptor DescribeAsyncEvent(ibv_event_type type) {
  switch (type) {
    case IBV_EVENT_PORT_ERR:
      return {"IBV_EVENT_PORT_ERR", Severity::kError, Category::kPort, true};
    case IBV_EVENT_PORT_ACTIVE:
      return {"IBV_EVENT_PORT_ACTIVE", Severity::kError, Category::kPort, true};
    case IBV_EVENT_DEVICE_FATAL:
      return {"IBV_EVENT_DEVICE_FATAL", Severity::kError, Category::kDevice, false};
    case IBV_EVENT_CQ_ERR:
      return {"IBV_EVENT_CQ_ERR", Severity::kError, Category::kCq, false};
    case IBV_EVENT_QP_FATAL:
      return {"IBV_EVENT_QP_FATAL", Severity::kError, Category::kQp, false};
    case IBV_EVENT_QP_REQ_ERR:
      return {"IBV_EVENT_QP_REQ_ERR", Severity::kError, Category::kQp, false};
    case IBV_EVENT_QP_ACCESS_ERR:
      return {"IBV_EVENT_QP_ACCESS_ERR", Severity::kError, Category::kQp, false};
    case IBV_EVENT_SRQ_ERR:
      return {"IBV_EVENT_SRQ_ERR", Severity::kError, Category::kSrq, false};
    case IBV_EVENT_PATH_MIG_ERR:
      return {"IBV_EVENT_PATH_MIG_ERR", Severity::kWarn, Category::kQp, false};
    case IBV_EVENT_PATH_MIG:
      return {"IBV_EVENT_PATH_MIG", Severity::kInfo, Category::kQp, false};
    case IBV_EVENT_COMM_EST:
      return {"IBV_EVENT_COMM_EST", Severity::kInfo, Category::kQp, false};
    case IBV_EVENT_SQ_DRAINED:
      return {"IBV_EVENT_SQ_DRAINED", Severity::kInfo, Category::kQp, false};
    case IBV_EVENT_QP_LAST_WQE_REACHED:
      return {"IBV_EVENT_QP_LAST_WQE_REACHED", Severity::kInfo, Category::kQp, false};
    case IBV_EVENT_SRQ_LIMIT_REACHED:
      return {"IBV_EVENT_SRQ_LIMIT_REACHED", Severity::kInfo, Category::kSrq, false};
    case IBV_EVENT_LID_CHANGE:
      return {"IBV_EVENT_LID_CHANGE", Severity::kInfo, Category::kPort, false};
    case IBV_EVENT_PKEY_CHANGE:
      return {"IBV_EVENT_PKEY_CHANGE", Severity::kInfo, Category::kPort, false};
    case IBV_EVENT_SM_CHANGE:
      return {"IBV_EVENT_SM_CHANGE", Severity::kInfo, Category::kPort, false};
    case IBV_EVENT_GID_CHANGE:
      return {"IBV_EVENT_GID_CHANGE", Severity::kInfo, Category::kPort, false};
    case IBV_EVENT_CLIENT_REREGISTER:
      return {"IBV_EVENT_CLIENT_REREGISTER", Severity::kInfo, Category::kPort, false};
    default:
      return {nullptr, Severity::kWarn, Category::kOther, false};
  }
}

struct PeerFailureClass {
  PeerFailureReason reason;
  FailureScope scope;
};

// Maps an async event onto a failure reason and scope; nullopt if still usable.
std::optional<PeerFailureClass> ClassifyPeerFailure(ibv_event_type type) {
  switch (type) {
    case IBV_EVENT_QP_FATAL:
    case IBV_EVENT_QP_REQ_ERR:
    case IBV_EVENT_QP_ACCESS_ERR:
      return PeerFailureClass{PeerFailureReason::LOCAL_QP_ERROR, FailureScope::kQp};
    case IBV_EVENT_PORT_ERR:
      return PeerFailureClass{PeerFailureReason::LOCAL_PORT_DOWN, FailureScope::kPort};
    case IBV_EVENT_DEVICE_FATAL:
      return PeerFailureClass{PeerFailureReason::LOCAL_DEVICE_FATAL, FailureScope::kDevice};
    case IBV_EVENT_CQ_ERR:
      return PeerFailureClass{PeerFailureReason::LOCAL_CQ_ERROR, FailureScope::kCq};
    default:
      return std::nullopt;
  }
}

class AsyncEventAckGuard {
 public:
  explicit AsyncEventAckGuard(ibv_async_event* event) noexcept : event_(event) {}
  ~AsyncEventAckGuard() { Verbs().AckAsyncEvent(event_); }

  AsyncEventAckGuard(const AsyncEventAckGuard&) = delete;
  AsyncEventAckGuard& operator=(const AsyncEventAckGuard&) = delete;

 private:
  ibv_async_event* event_;
};

}  // namespace

std::unique_ptr<RdmaAsyncEventMonitor> RdmaAsyncEventMonitor::Create(
    const application::RdmaDeviceList& devices, std::shared_ptr<spdlog::logger> logger,
    QpErrorHandler errorHandler, PeerFailureCallback onPeerFailure) {
  // Thread creation and allocations can throw; a failed monitor must degrade to
  // "no observability", never abort RDMA backend construction. On any throw the
  // in-scope unique_ptr unwinds through Shutdown() and releases monitor fds.
  try {
    std::unique_ptr<RdmaAsyncEventMonitor> monitor(new RdmaAsyncEventMonitor(
        std::move(logger), std::move(errorHandler), std::move(onPeerFailure)));
    if (!monitor->Start(devices)) return nullptr;
    return monitor;
  } catch (...) {
    return nullptr;
  }
}

RdmaAsyncEventMonitor::RdmaAsyncEventMonitor(std::shared_ptr<spdlog::logger> logger,
                                             QpErrorHandler errorHandler,
                                             PeerFailureCallback onPeerFailure)
    : logger_(std::move(logger)),
      errorHandler_(std::move(errorHandler)),
      onPeerFailure_(std::move(onPeerFailure)) {}

RdmaAsyncEventMonitor::~RdmaAsyncEventMonitor() { Shutdown(); }

bool RdmaAsyncEventMonitor::Start(const application::RdmaDeviceList& devices) {
  std::unordered_set<ibv_context*> seen;
  for (application::RdmaDevice* device : devices) {
    ibv_context* context = device->GetIbvContext();
    if (context == nullptr || !seen.insert(context).second) continue;
    watches_.push_back(Watch{device->Name(), static_cast<uint32_t>(device->GetDevicePortNum()),
                             context, context->async_fd, 0, false, false});
  }
  if (watches_.empty()) return false;

  for (Watch& watch : watches_) {
    int flags = fcntl(watch.asyncFd, F_GETFL);
    if (flags < 0) {
      SafeLog(spdlog::level::err, "RDMA async monitor: F_GETFL failed on {}: {}", watch.deviceName,
              std::strerror(errno));
      return false;
    }
    watch.originalFdFlags = flags;
    if (!(flags & O_NONBLOCK) && fcntl(watch.asyncFd, F_SETFL, flags | O_NONBLOCK) < 0) {
      SafeLog(spdlog::level::err, "RDMA async monitor: F_SETFL O_NONBLOCK failed on {}: {}",
              watch.deviceName, std::strerror(errno));
      return false;
    }
    watch.changedFdFlags = !(flags & O_NONBLOCK);
  }

  epollFd_ = epoll_create1(EPOLL_CLOEXEC);
  if (epollFd_ < 0) {
    SafeLog(spdlog::level::err, "RDMA async monitor: epoll_create1 failed: {}",
            std::strerror(errno));
    return false;
  }

  wakeFd_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (wakeFd_ < 0) {
    SafeLog(spdlog::level::err, "RDMA async monitor: eventfd failed: {}", std::strerror(errno));
    return false;
  }

  epoll_event wake{};
  wake.events = EPOLLIN;
  wake.data.u64 = 0;
  if (epoll_ctl(epollFd_, EPOLL_CTL_ADD, wakeFd_, &wake) < 0) {
    SafeLog(spdlog::level::err, "RDMA async monitor: epoll_ctl(wake) failed: {}",
            std::strerror(errno));
    return false;
  }

  for (size_t i = 0; i < watches_.size(); ++i) {
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.u64 = i + 1;
    if (epoll_ctl(epollFd_, EPOLL_CTL_ADD, watches_[i].asyncFd, &ev) < 0) {
      SafeLog(spdlog::level::err, "RDMA async monitor: epoll_ctl({}) failed: {}",
              watches_[i].deviceName, std::strerror(errno));
      return false;
    }
    watches_[i].registered = true;
    watches_[i].injectedFd = Verbs().WatchAsyncContext(watches_[i].context);
    if (watches_[i].injectedFd >= 0) {
      ev.data.u64 |= kInjectedTag;
      if (epoll_ctl(epollFd_, EPOLL_CTL_ADD, watches_[i].injectedFd, &ev) < 0) {
        SafeLog(spdlog::level::err, "RDMA async monitor: epoll_ctl(injected) failed: {}",
                std::strerror(errno));
        return false;
      }
    }
  }

  thread_ = std::thread([this] { MainLoop(); });
  return true;
}

void RdmaAsyncEventMonitor::MainLoop() noexcept {
  constexpr int kMaxEvents = 16;
  epoll_event events[kMaxEvents];
  while (!stopRequested_.load(std::memory_order_acquire)) {
    int timeout = -1;
    if (HasDownPorts()) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            nextRecheck_ - std::chrono::steady_clock::now())
                            .count();
      timeout = static_cast<int>(std::max<int64_t>(0, left));
    }
    int n = epoll_wait(epollFd_, events, kMaxEvents, timeout);
    if (n < 0) {
      if (errno == EINTR) continue;
      SafeLog(spdlog::level::err, "RDMA async monitor: epoll_wait failed: {}; stopping",
              std::strerror(errno));
      return;
    }

    for (int i = 0; i < n; ++i) {
      uint64_t id = events[i].data.u64;
      if (id == 0) {
        DrainWake();
        continue;
      }

      Watch& watch = watches_[(id & ~kInjectedTag) - 1];
      if (!watch.registered) continue;

      bool terminal = (events[i].events & (EPOLLERR | EPOLLHUP)) != 0;
      bool drained = false;
      for (int c = 0; c < kFairnessCap; ++c) {
        GetResult result = ProcessOneEvent(watch);
        if (result == GetResult::kDrained) {
          drained = true;
          break;
        }
        if (result == GetResult::kError) {
          RemoveWatch(watch);
          break;
        }
      }
      if (terminal && watch.registered && drained) RemoveWatch(watch);
    }

    if (HasDownPorts() && std::chrono::steady_clock::now() >= nextRecheck_) RecheckPorts();

    bool anyRegistered = false;
    for (const Watch& watch : watches_) {
      if (watch.registered) {
        anyRegistered = true;
        break;
      }
    }
    if (!anyRegistered && !HasDownPorts()) {
      SafeLog(spdlog::level::err, "RDMA async monitor: all async fds removed; stopping");
      return;
    }
  }
}

#ifdef MORI_IO_FAULT_INJECTION
std::function<void()> RdmaAsyncEventMonitor::testEventAcked;
#endif

RdmaAsyncEventMonitor::GetResult RdmaAsyncEventMonitor::ProcessOneEvent(Watch& watch) noexcept {
  std::lock_guard<std::mutex> hold(eventMu_);
  ibv_async_event event{};
  if (Verbs().GetAsyncEvent(watch.context, &event) != 0) {
    if (errno == EINTR) return GetResult::kEvent;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return GetResult::kDrained;
    SafeLog(spdlog::level::err, "RDMA async monitor: ibv_get_async_event failed on {}: {}",
            watch.deviceName, std::strerror(errno));
    return GetResult::kError;
  }

  EventInfo info{event.event_type, nullptr, 0, 0, -1};
  {
    // Snapshot the union while the guard keeps the event alive, then ack before the
    // report, not after it. ibv_destroy_* waits for the ack, and our destroys run under
    // RdmaManager::mu, which the report takes: acknowledged late, the two would deadlock.
    // A destroy waits for the report on eventMu_ instead, taken before that lock. The
    // union members must not be touched once ack returns.
    AsyncEventAckGuard ack(&event);
    switch (DescribeAsyncEvent(event.event_type).category) {
      case Category::kCq:
        if (event.element.cq != nullptr) {
          info.objPtr = event.element.cq;
          info.cqDepth = event.element.cq->cqe;
        }
        break;
      case Category::kQp:
        if (event.element.qp != nullptr) {
          info.objPtr = event.element.qp;
          info.qpNum = event.element.qp->qp_num;
        }
        break;
      case Category::kSrq:
        info.objPtr = event.element.srq;
        break;
      case Category::kPort:
        info.portNum = event.element.port_num;
        break;
      default:
        break;
    }
  }
#ifdef MORI_IO_FAULT_INJECTION
  if (testEventAcked) testEventAcked();
#endif
  DescribeAndLog(watch, info);
  ReportUncompletableIfNeeded(watch, info);
  ReportTransportEvent(watch, info);
  return GetResult::kEvent;
}

void RdmaAsyncEventMonitor::ReportTransportEvent(Watch& watch, const EventInfo& info) noexcept {
  if (!onPeerFailure_) return;

  const bool portScoped = DescribeAsyncEvent(info.type).category == Category::kPort;
  const bool portKnown = portScoped && info.portNum >= 1 &&
                         static_cast<uint32_t>(info.portNum) <= watch.physicalPortCount;
  const uint32_t portNum = portKnown ? static_cast<uint32_t>(info.portNum) : 0;

  // The callback and the string building below allocate; this runs on the
  // monitor thread inside a noexcept boundary, so nothing may escape.
  try {
    // Counterpart of PORT_ERR: withdraws the failure a link flap raised.
    if (info.type == IBV_EVENT_PORT_ACTIVE) {
      if (!portKnown) return;
      PeerFailureReport report;
      report.recovery = true;
      report.scope = FailureScope::kPort;
      report.event.reason = PeerFailureReason::LOCAL_PORT_DOWN;
      report.event.deviceName = watch.deviceName;
      report.event.portNum = portNum;
      onPeerFailure_(report);
      auto& down = watch.downPorts;
      down.erase(std::remove(down.begin(), down.end(), portNum), down.end());
      return;
    }

    std::optional<PeerFailureClass> failure = ClassifyPeerFailure(info.type);
    if (!failure.has_value()) return;
    // Unplaceable, and widening to the device would condemn unrelated ports.
    if (failure->scope == FailureScope::kPort && !portKnown) {
      SafeLog(spdlog::level::warn,
              "RDMA async monitor: port event type {} on {} has no usable port number; not "
              "reported as a failure",
              static_cast<int>(info.type), watch.deviceName);
      return;
    }

    if (info.type == IBV_EVENT_PORT_ERR && std::find(watch.downPorts.begin(), watch.downPorts.end(),
                                                     portNum) == watch.downPorts.end()) {
      if (!HasDownPorts())
        nextRecheck_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      watch.downPorts.push_back(static_cast<uint8_t>(portNum));
    }
    EventDescriptor desc = DescribeAsyncEvent(info.type);
    PeerFailureReport report;
    report.scope = failure->scope;
    report.event.reason = failure->reason;
    report.event.deviceName = watch.deviceName;
    // Each field is filled only where ProcessOneEvent actually captured it.
    report.event.qpNum = desc.category == Category::kQp ? info.qpNum : 0;
    report.event.portNum = portNum;
    report.cqHandle = desc.category == Category::kCq ? info.objPtr : nullptr;
    // No CQ handle means no way to tell which QPs are affected; widen to the device.
    if (report.scope == FailureScope::kCq && report.cqHandle == nullptr) {
      report.scope = FailureScope::kDevice;
    }

    report.event.detail = std::string(desc.name != nullptr ? desc.name : "IBV_EVENT_UNKNOWN") +
                          " on device " + watch.deviceName;
    if (report.event.qpNum != 0) {
      report.event.detail += " qpn=" + std::to_string(report.event.qpNum);
    }
    if (report.event.portNum != 0) {
      report.event.detail += " port=" + std::to_string(report.event.portNum);
    }
    onPeerFailure_(report);
  } catch (...) {
    SafeLog(spdlog::level::err,
            "RDMA async monitor: failed to report transport event type {} on {}",
            static_cast<int>(info.type), watch.deviceName);
  }
}

void RdmaAsyncEventMonitor::ReportUncompletableIfNeeded(const Watch& watch,
                                                        const EventInfo& info) noexcept {
  if (!errorHandler_) return;

  QpErrorEvent event;
  event.context = watch.context;
  event.eventName = DescribeAsyncEvent(info.type).name;
  if (event.eventName == nullptr) event.eventName = "IBV_EVENT_UNKNOWN";

  switch (info.type) {
    case IBV_EVENT_QP_FATAL:
    case IBV_EVENT_QP_REQ_ERR:
    case IBV_EVENT_QP_ACCESS_ERR:
      // A null element.qp leaves no way to identify the endpoint; the flush
      // cascade still covers this case, so drop it rather than guess.
      if (info.objPtr == nullptr) return;
      event.scope = QpErrorEvent::Scope::kQueuePair;
      event.qpNum = info.qpNum;
      break;
    case IBV_EVENT_CQ_ERR:
      if (info.objPtr == nullptr) return;
      event.scope = QpErrorEvent::Scope::kCompletionQueue;
      event.cq = info.objPtr;
      break;
    case IBV_EVENT_DEVICE_FATAL:
      event.scope = QpErrorEvent::Scope::kDevice;
      break;
    default:
      // PORT_ERR and friends can recover (a PORT_ACTIVE usually follows) and the
      // QP survives, so failing transfers on them would be wrong.
      return;
  }

  try {
    errorHandler_(event);
  } catch (...) {
    SafeLog(spdlog::level::err, "RDMA async monitor: error handler threw on {}; ignoring",
            event.eventName);
  }
}

void RdmaAsyncEventMonitor::DescribeAndLog(const Watch& watch, const EventInfo& info) noexcept {
  EventDescriptor desc = DescribeAsyncEvent(info.type);
  const char* name = desc.name != nullptr ? desc.name : "IBV_EVENT_UNKNOWN";

  char detail[256] = "";
  switch (desc.category) {
    case Category::kPort: {
      if (info.portNum >= 1 && static_cast<uint32_t>(info.portNum) <= watch.physicalPortCount) {
        int off = std::snprintf(detail, sizeof(detail), " port=%d", info.portNum);
        if (desc.queryPort && off > 0) {
          ibv_port_attr attr{};
          int qret = Verbs().QueryPort(watch.context, static_cast<uint8_t>(info.portNum), &attr);
          if (qret == 0) {
            std::snprintf(detail + off, sizeof(detail) - off,
                          " state=%d phys_state=%d link_layer=%d lid=%u active_speed=%u"
                          " active_width=%u",
                          static_cast<int>(attr.state), static_cast<int>(attr.phys_state),
                          static_cast<int>(attr.link_layer), static_cast<unsigned>(attr.lid),
                          static_cast<unsigned>(attr.active_speed),
                          static_cast<unsigned>(attr.active_width));
          } else {
            std::snprintf(detail + off, sizeof(detail) - off, " query_port_failed ret=%d errno=%d",
                          qret, errno);
          }
        }
      } else {
        std::snprintf(detail, sizeof(detail), " port=invalid(%d)", info.portNum);
      }
      break;
    }
    case Category::kQp:
      std::snprintf(detail, sizeof(detail), " qp=%p qpn=%u", info.objPtr, info.qpNum);
      break;
    case Category::kCq:
      std::snprintf(detail, sizeof(detail), " cq=%p cqe=%d", info.objPtr, info.cqDepth);
      break;
    case Category::kSrq:
      std::snprintf(detail, sizeof(detail), " srq=%p", info.objPtr);
      break;
    default:
      break;
  }

  const char* recovery = info.type == IBV_EVENT_PORT_ACTIVE ? " (recovery)" : "";
  spdlog::level::level_enum level = desc.severity == Severity::kError  ? spdlog::level::err
                                    : desc.severity == Severity::kWarn ? spdlog::level::warn
                                                                       : spdlog::level::info;
  SafeLog(level, "RDMA async event {}{} (type={}) dev={} ctx={} async_fd={}{}", name, recovery,
          static_cast<int>(info.type), watch.deviceName, static_cast<const void*>(watch.context),
          watch.asyncFd, detail);
}

bool RdmaAsyncEventMonitor::HasDownPorts() const noexcept {
  for (const Watch& watch : watches_) {
    if (!watch.downPorts.empty()) return true;
  }
  return false;
}

void RdmaAsyncEventMonitor::RecheckPorts() noexcept {
  for (Watch& watch : watches_) {
    // A successful recovery erases this port in ReportTransportEvent.
    for (size_t i = 0; i < watch.downPorts.size();) {
      uint8_t port = watch.downPorts[i];
      ibv_port_attr attr{};
      if (Verbs().QueryPort(watch.context, port, &attr) == 0 && attr.state == IBV_PORT_ACTIVE) {
        SafeLog(
            spdlog::level::warn,
            "RDMA async monitor: PORT_ACTIVE not received; dev={} port={} found ACTIVE by recheck",
            watch.deviceName, port);
        const size_t before = watch.downPorts.size();
        ReportTransportEvent(watch, EventInfo{IBV_EVENT_PORT_ACTIVE, nullptr, 0, 0, port});
        if (watch.downPorts.size() < before) continue;
      }
      ++i;
    }
  }
  nextRecheck_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
}

void RdmaAsyncEventMonitor::RestoreWatchFd(Watch& watch) noexcept {
  if (!watch.changedFdFlags) return;
  int ret;
  do {
    ret = fcntl(watch.asyncFd, F_SETFL, watch.originalFdFlags);
  } while (ret < 0 && errno == EINTR);
  if (ret < 0) {
    SafeLog(spdlog::level::warn, "RDMA async monitor: failed to restore fd flags on {}: {}",
            watch.deviceName, std::strerror(errno));
    return;  // leave changedFdFlags set so a later restore attempt retries
  }
  watch.changedFdFlags = false;
}

void RdmaAsyncEventMonitor::RemoveWatch(Watch& watch) noexcept {
  if (!watch.registered) return;
  epoll_ctl(epollFd_, EPOLL_CTL_DEL, watch.asyncFd, nullptr);
  watch.registered = false;
  if (watch.injectedFd >= 0) {
    epoll_ctl(epollFd_, EPOLL_CTL_DEL, watch.injectedFd, nullptr);
    Verbs().UnwatchAsyncContext(watch.context);
    watch.injectedFd = -1;
  }
  RestoreWatchFd(watch);
}

void RdmaAsyncEventMonitor::DrainWake() noexcept {
  uint64_t value;
  while (read(wakeFd_, &value, sizeof(value)) == sizeof(value)) {
  }
}

void RdmaAsyncEventMonitor::RestoreFdFlags() noexcept {
  for (Watch& watch : watches_) RestoreWatchFd(watch);
}

void RdmaAsyncEventMonitor::Shutdown() noexcept {
  if (thread_.joinable()) {
    stopRequested_.store(true, std::memory_order_release);
    if (wakeFd_ >= 0) {
      uint64_t one = 1;
      while (write(wakeFd_, &one, sizeof(one)) < 0 && errno == EINTR) {
      }
    }
    thread_.join();
  }
  for (Watch& watch : watches_) {
    if (watch.injectedFd >= 0) {
      if (epollFd_ >= 0) epoll_ctl(epollFd_, EPOLL_CTL_DEL, watch.injectedFd, nullptr);
      Verbs().UnwatchAsyncContext(watch.context);
      watch.injectedFd = -1;
    }
  }
  RestoreFdFlags();
  if (epollFd_ >= 0) {
    close(epollFd_);
    epollFd_ = -1;
  }
  if (wakeFd_ >= 0) {
    close(wakeFd_);
    wakeFd_ = -1;
  }
}

}  // namespace io
}  // namespace mori
