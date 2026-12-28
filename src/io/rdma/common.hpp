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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/io/common.hpp"
#include "mori/io/enum.hpp"
#include "mori/io/msgpack_adaptor.hpp"
#include "src/io/call_diagnostics_internal.hpp"

namespace mori {
namespace io {

/* ---------------------------------------------------------------------------------------------- */
/*                                     Common Data Structures                                     */
/* ---------------------------------------------------------------------------------------------- */
struct TopoKey {
  int deviceId;
  MemoryLocationType loc;
  int numaNode{-1};

  bool operator==(const TopoKey& rhs) const noexcept {
    return (deviceId == rhs.deviceId) && (loc == rhs.loc) && (numaNode == rhs.numaNode);
  }

  MSGPACK_DEFINE(deviceId, loc, numaNode);
};

struct TopoKeyPair {
  TopoKey local;
  TopoKey remote;

  bool operator==(const TopoKeyPair& rhs) const noexcept {
    return (local == rhs.local) && (remote == rhs.remote);
  }

  MSGPACK_DEFINE(local, remote);
};

struct MemoryKey {
  int devId;
  MemoryUniqueId id;

  bool operator==(const MemoryKey& rhs) const noexcept {
    return (id == rhs.id) && (devId == rhs.devId);
  }
};

}  // namespace io
}  // namespace mori

namespace std {
template <>
struct hash<mori::io::TopoKey> {
  std::size_t operator()(const mori::io::TopoKey& k) const noexcept {
    std::size_t h1 = std::hash<uint32_t>{}(k.deviceId);
    std::size_t h2 = std::hash<uint32_t>{}(static_cast<uint32_t>(k.loc));
    std::size_t h3 = std::hash<int>{}(k.numaNode);
    std::size_t seed = h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    return seed ^ (h3 + 0x9e3779b9 + (seed << 6) + (seed >> 2));
  }
};

template <>
struct hash<mori::io::TopoKeyPair> {
  std::size_t operator()(const mori::io::TopoKeyPair& kp) const noexcept {
    std::size_t h1 = std::hash<mori::io::TopoKey>{}(kp.local);
    std::size_t h2 = std::hash<mori::io::TopoKey>{}(kp.remote);
    return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
  }
};

template <>
struct hash<mori::io::MemoryKey> {
  std::size_t operator()(const mori::io::MemoryKey& k) const noexcept {
    std::size_t h1 = std::hash<mori::io::MemoryUniqueId>{}(k.id);
    std::size_t h2 = std::hash<int>{}(k.devId);
    return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
  }
};

}  // namespace std

namespace mori {
namespace io {

struct NotifMessage {
  TransferUniqueId id{0};
  int qpIndex{-1};
  int totalNum{-1};
};

// wr_id namespace:
//   Zone A: notification RECV indices [0, notifPerQp)
//   Zone B: ledger record IDs [notifPerQp, 2^63)
//   Zone C: notification SEND IDs tagged with bit 63
static constexpr uint64_t kNotifSendWrIdTag = uint64_t{1} << 63;

inline bool IsNotifSendWrId(uint64_t wr_id) { return (wr_id & kNotifSendWrIdTag) != 0; }

inline TransferUniqueId ExtractTransferIdFromWrId(uint64_t wr_id) {
  return static_cast<TransferUniqueId>(wr_id & ~kNotifSendWrIdTag);
}

uint64_t MakeNotifSendWrId(TransferUniqueId id);

std::vector<std::pair<uint64_t, uint32_t>> PlanChunks(uint32_t total, size_t chunkBytes,
                                                      int maxChunks);

struct ChunkedSgeSegment {
  uint64_t remoteOffset{0};
  uint64_t localAddr{0};
  uint32_t length{0};
};

struct ChunkGeometry {
  uint64_t finalCount{0};
  uint64_t targetChunkBytes{0};
};

ChunkGeometry PlanChunkGeometry(uint64_t totalLength, size_t chunkBytes, int maxChunks,
                                uint64_t maxMessageSize);

uint64_t CountChunksForSize(uint64_t totalLength, size_t chunkBytes, int maxChunks,
                            uint64_t maxMessageSize);

void PlanSgeStreamChunks(std::vector<ChunkedSgeSegment>& plan, const std::vector<ibv_sge>& sges,
                         uint64_t totalLength, size_t chunkBytes, int maxChunks,
                         uint64_t maxMessageSize);

struct CqCallbackMeta {
  CqCallbackMeta(TransferStatus* s, TransferUniqueId id_, int n)
      : status(s), id(id_), totalBatchSize(n) {
    dataStatus.SetCode(StatusCode::IN_PROGRESS);
  }

  // Claimed with exchange(nullptr) by whoever completes the transfer first, so a
  // terminal update happens exactly once even though the CQ poller and the async
  // event monitor can both reach the same meta concurrently.
  std::atomic<TransferStatus*> status{nullptr};
  TransferUniqueId id{0};
  // Credits (merged requests, or WRs when chunking) the transfer spans, across all its QPs.
  int totalBatchSize{0};
  // Credits that can no longer touch memory: completed, flushed, retired with their dead
  // QP, or never posted. Only Account() adds to it.
  std::atomic<uint32_t> finishedBatchSize{0};
  internal::IoCallDiagnostics diagnostics{};

  // Accounts `credits` as finished with `code`. The status turns terminal only once every
  // credit is accounted, and then reports the first failure (a root cause in preference
  // to a flush), else success. So a failed status means no WR of the transfer can still
  // move data: a caller may free or reuse its buffers then, which it could not if a
  // failure on one QP were reported while the transfer's WRs on another were in flight.
  // True if this call turned the status terminal.
  bool Account(int credits, StatusCode code, const std::string& message, bool rootCause = true) {
    if (code > StatusCode::ERR_BEGIN) {
      std::lock_guard<std::mutex> lock(outcomeMu);
      if (!hasFailure.load(std::memory_order_relaxed) || (rootCause && !failureIsRootCause)) {
        failure = Outcome{code, message};
        failureIsRootCause = rootCause;
        hasFailure.store(true, std::memory_order_release);
      }
    }
    const uint32_t before =
        finishedBatchSize.fetch_add(static_cast<uint32_t>(credits), std::memory_order_acq_rel);
    if (static_cast<int64_t>(before) + credits < totalBatchSize) return false;
    TransferStatus* s = status.exchange(nullptr, std::memory_order_acq_rel);
    if (s == nullptr) return false;
    // The success path never takes the lock: no failure was recorded.
    if (!hasFailure.load(std::memory_order_acquire)) {
      ReportData(s, code, message);
      return true;
    }
    Outcome report;
    {
      std::lock_guard<std::mutex> lock(outcomeMu);
      report = failure;
    }
    ReportData(s, report.code, report.message);
    return true;
  }

  // Set before the data WRs are posted when a notification SEND follows them. The
  // data WRs and the notification post then finish independently, and whichever
  // finishes last reports the transfer: a notification that cannot be posted never
  // turns it terminal while its data WRs are still on the wire, and is never lost
  // behind a SUCCESS the data already reported.
  bool awaitsNotification{false};

  // Reports the data WRs' outcome through `s`, the status the caller claimed.
  void ReportData(TransferStatus* s, StatusCode code, const std::string& message) {
    if (!awaitsNotification) {
      s->Update(code, message);
      return;
    }
    dataStatus.Update(code, message);
    Finish(s, &dataOutcome, code, message);
  }

  // The data WRs' own outcome while the caller's status waits for the notification too;
  // a notification fault staged in test builds waits for it.
  TransferStatus dataStatus;

  // Reports the notification post's outcome; `s` is the posting thread's own status.
  void ReportNotification(TransferStatus* s, StatusCode code, const std::string& message) {
    Finish(s, &notificationOutcome, code, message);
  }

 private:
  struct Outcome {
    StatusCode code{StatusCode::SUCCESS};
    std::string message;
  };

  // A data failure wins over a notification failure; only both succeeding is SUCCESS.
  void Finish(TransferStatus* s, Outcome* part, StatusCode code, const std::string& message) {
    {
      std::lock_guard<std::mutex> lock(outcomeMu);
      *part = Outcome{code, message};
    }
    if (unfinishedParts.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    std::lock_guard<std::mutex> lock(outcomeMu);
    const Outcome& report = dataOutcome.code <= StatusCode::ERR_BEGIN &&
                                    notificationOutcome.code > StatusCode::ERR_BEGIN
                                ? notificationOutcome
                                : dataOutcome;
    s->Update(report.code, report.message);
  }

  std::atomic<int> unfinishedParts{2};
  std::mutex outcomeMu;  // guards the outcomes below
  Outcome dataOutcome;
  Outcome notificationOutcome;
  // The first data failure Account() saw, a root cause in preference to a flush.
  Outcome failure;
  bool failureIsRootCause{false};
  // Set once `failure` is; read without the lock so the success path never takes it.
  std::atomic<bool> hasFailure{false};
};

// SubmissionLedger: tracks per-EP WR submissions and enables precise sqDepth release.
enum class SubmissionState : uint8_t {
  Posting,   // admitted, but ibv_post_send has not returned yet
  Posted,    // submitted, awaiting CQE
  Orphaned,  // partial post without signaled tail; awaits recovery
};

struct SubmissionRecord {
  uint64_t recordId{0};
  int postedWr{0};
  bool hasSignaledTail{false};
  SubmissionState state{SubmissionState::Posted};
  std::shared_ptr<CqCallbackMeta> meta;
  int batchSize{0};
};

class SubmissionLedger {
 public:
  // Every unsignaled WR is posted with wr_id 0 (see PostSend), so 0 can never
  // name a record and is free to mean "refused".
  static constexpr uint64_t kInvalidRecordId = 0;

  // Record ids are allocated from wr_id Zone B, which starts at notifPerQp.
  // Zone A is empty when notifications are disabled (notifPerQp == 0), and
  // starting there would hand out 0 -- kInvalidRecordId -- for the first record,
  // making every first submission on this ledger look refused. Skip it; that id
  // is unused in that configuration anyway.
  explicit SubmissionLedger(uint32_t notifPerQp) : nextId_{std::max<uint64_t>(notifPerQp, 1)} {}

  // RAII handle for the window between admission and ibv_post_send. The record
  // exists in Posting state for as long as the guard is alive, which is what
  // holds FailAll() back (see InsertForPost). Destroying the guard commits the
  // outcome, so no exit path can leave a fatal event draining forever.
  class PostGuard {
   public:
    PostGuard() = default;
    PostGuard(SubmissionLedger* ledger, uint64_t recordId) : ledger_(ledger), recordId_(recordId) {}
    PostGuard(const PostGuard&) = delete;
    PostGuard& operator=(const PostGuard&) = delete;
    PostGuard(PostGuard&& other) noexcept { *this = std::move(other); }
    PostGuard& operator=(PostGuard&& other) noexcept {
      if (this != &other) {
        Commit();
        ledger_ = std::exchange(other.ledger_, nullptr);
        recordId_ = std::exchange(other.recordId_, kInvalidRecordId);
        posted_ = std::exchange(other.posted_, false);
      }
      return *this;
    }
    ~PostGuard() { Commit(); }

    // Call once ibv_post_send has actually placed the signaled tail on the wire.
    void MarkPosted() { posted_ = true; }

    // Settle the record now instead of at scope exit. Idempotent; the destructor
    // is the backstop for paths that do not reach an explicit call.
    void Commit() {
      if (ledger_) ledger_->CommitPost(recordId_, posted_);
      ledger_ = nullptr;
    }

    // kInvalidRecordId when admission was refused.
    uint64_t RecordId() const { return ledger_ ? recordId_ : kInvalidRecordId; }
    explicit operator bool() const { return ledger_ != nullptr; }

   private:
    SubmissionLedger* ledger_{nullptr};
    uint64_t recordId_{kInvalidRecordId};
    bool posted_{false};
  };

  // Admit a signaled record and hold it in Posting state until the returned
  // guard is destroyed. FailAll() cannot retire records while any guard is
  // outstanding, so the ledger either refuses admission outright (falsy guard,
  // caller must not post) or waits until the post outcome is known -- there is
  // no interleaving where a record is failed while its WR is still in flight.
  //
  // ibv_post_send deliberately runs outside the ledger mutex; only the short
  // admission and commit steps take it.
  PostGuard InsertForPost(int postedWr, std::shared_ptr<CqCallbackMeta> meta, int batchSize);

  // Allocate recordId, insert Posted record, return recordId. Returns
  // kInvalidRecordId once the ledger is closed; the caller must then not post the
  // WR, because nothing will ever reap a completion for it.
  //
  // Only safe where there is no post step to race -- production submitters go
  // through InsertForPost() instead.
  uint64_t Insert(int postedWr, bool hasSignaledTail, std::shared_ptr<CqCallbackMeta> meta,
                  int batchSize);

  // Insert an Orphaned record (partial post, no signaled tail). Returns false
  // when the ledger is already closed, which means the record was refused and
  // the caller still owns the sqDepth reservation for those WRs: FailAll() could
  // not have released them, because they were never in the ledger.
  [[nodiscard]] bool InsertOrphaned(int postedWr, std::shared_ptr<CqCallbackMeta> meta,
                                    int batchSize);

  // CQE path: find record by recordId, release sqDepth, return CqCallbackMeta.
  // Returns nullptr if record not found.
  std::shared_ptr<CqCallbackMeta> ReleaseByCqe(uint64_t recordId, std::atomic<int>* sqDepth,
                                               int* outBatchSize);

  // Recovery path, on an error completion from this QP: release only Orphaned records and
  // keep Posted records. The QP is in error, so the orphaned WRs either completed before
  // the failing one or are flushed without running; their credits are accounted as failed.
  int ReleaseOrphanedByRecovery(std::atomic<int>* sqDepth);

  bool HasOrphaned() const;

  // Terminal path: fail every record and erase them. Used when the QP or its CQ
  // has died, so no CQE can ever arrive for the records left behind, and none of
  // their WRs can run any more. Their credits are accounted as failed; a transfer
  // also spanning live QPs reports once its WRs there finish too. Returns the
  // number of transfers this call failed, i.e. whose status it turned terminal (a
  // transfer that still waits on another QP is counted by whoever finishes it).
  //
  // This also closes the ledger for good. Closing matters as much as failing: a
  // submitter that cleared the degraded check just before the event arrives is
  // still on its way to Insert(), and a record accepted after this point would
  // wait for a completion that can never come.
  //
  // Blocks until every outstanding PostGuard has committed, so a record is never
  // failed while its ibv_post_send is still running. The wait is bounded by that
  // one verbs call and only happens on the fatal-event path.
  int FailAll(StatusCode code, const std::string& message, std::atomic<int>* sqDepth);

  // True once FailAll() has run. A closed ledger never accepts another record, so
  // it also tells the CQE path that this endpoint's degraded flag is terminal.
  bool Closed() const;

 private:
  friend class PostGuard;

  // Resolve a Posting record: promote it to Posted, or drop it when the WR never
  // reached the wire. Tolerates a missing record, because the CQ poller may have
  // already reaped the completion through ReleaseByCqe().
  void CommitPost(uint64_t recordId, bool posted);

  mutable std::mutex mu_;
  std::condition_variable postingDrained_;
  uint64_t nextId_;
  std::unordered_map<uint64_t, SubmissionRecord> records_;
  // Outstanding PostGuards. FailAll() waits for this to reach 0.
  int posting_{0};
  bool closed_{false};
};

// A verbs async event that means outstanding work can never complete. Scope says
// which endpoints are affected: a single QP moved to Error state, or a CQ/device
// that died and took every endpoint sharing it with it.
struct QpErrorEvent {
  enum class Scope : uint8_t { kQueuePair, kCompletionQueue, kDevice };

  Scope scope{Scope::kQueuePair};
  uint32_t qpNum{0};
  // CQ handle for kCompletionQueue. Compared by value only: the verbs object may
  // already be acked and must never be dereferenced here.
  const void* cq{nullptr};
  ibv_context* context{nullptr};
  const char* eventName{""};
};

using QpErrorHandler = std::function<void(const QpErrorEvent&)>;

inline constexpr std::memory_order kSqAdmissionOrder = std::memory_order_seq_cst;

// Send-queue slots held back from normal admission for completion markers (see
// SettlePendingWrs), so a full send queue cannot stop a submission that gives up from
// making the WRs it already posted observable.
inline constexpr int kCompletionMarkerSlots = 4;

struct SqAdmissionEvent {
  alignas(4) std::atomic<uint32_t> epoch{0};
  std::atomic<uint32_t> waiters{0};
};

struct EpPair {
  int weight;
  int ldevId;
  int rdevId;
  EngineKey remoteEngineKey;
  application::RdmaEndpoint local;
  application::RdmaEndpointHandle remote;
  // Shared across EpPair copies that refer to the same QP.
  std::shared_ptr<std::atomic<int>> sqDepth;
  int maxSqDepth{0};
  // Degraded flag — set on partial post without signaled tail.
  std::shared_ptr<std::atomic<bool>> degraded;
  std::shared_ptr<SubmissionLedger> ledger;
  // Shared across EpPair copies that refer to the same QP.
  std::shared_ptr<SqAdmissionEvent> sqAdmission;
  // Send-queue slots above maxSqDepth that only completion markers may use: those the
  // queue really has beyond admission (kCompletionMarkerSlots, or 0 when it is too small
  // to spare them).
  int markerSlots{0};
};

// Which endpoints a fatal async event takes down with it. A QP event hits one
// endpoint; a CQ or device event hits everything sharing that CQ or context.
bool EndpointAffectedByAsyncEvent(const QpErrorEvent& event, const EpPair& ep);

using EndpointId = uint64_t;

struct EndpointRuntime {
  EndpointRuntime() = default;
  EndpointRuntime(EndpointId id_, const EpPair& ep_) : id(id_), ep(ep_) {}

  EndpointId id{0};
  EpPair ep;
  // Cached pointer to this endpoint's NotifManager::QpNotifContext, published once
  // at registration. Lets the hot CQ poller resolve the notif context without
  // locking NotifManager::mu on every poll. Type-erased (void*) to avoid a header
  // dependency on the NotifManager-private struct; nullptr until registered.
  std::atomic<void*> notifCtx{nullptr};
  // Polling its CQ failed and its QP was cut, which ends its use. For the CQ poller only.
  bool cqFailed{false};
};

using EpPairVec = std::vector<EpPair>;
using RouteTable = std::unordered_map<TopoKeyPair, EpPairVec>;
using MemoryTable = std::unordered_map<MemoryKey, application::RdmaMemoryRegion>;

// What the NICs refused to register.  A refusal can take one a third of a second, and no other
// session can be made meanwhile, so it is not asked for the same again for a while.  Nor, once it
// has refused one memory after the other, for anything as large: it has no room left, which it
// does not tell from memory that it cannot register at all.
class RefusedMemory {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kPause{30};
  static constexpr int kWithoutRoom = 3;  // refused, and nothing registered in between

  void Refused(const MemoryKey& key, size_t bytes, Clock::time_point now) {
    Nic& nic = nics_[key.devId];
    if (memory_.insert_or_assign(key, now + kPause).second) ++nic.refused;
    nic.bytes = std::min(nic.bytes, bytes);
    nic.until = now + kPause;
  }
  void Registered(const MemoryKey& key) { nics_.erase(key.devId); }
  void Deregistered(const MemoryKey& key) {
    memory_.erase(key);
    nics_.erase(key.devId);
  }
  bool Holds(const MemoryKey& key, size_t bytes, Clock::time_point now) const {
    if (const auto it = memory_.find(key); it != memory_.end() && now < it->second) return true;
    const auto it = nics_.find(key.devId);
    return it != nics_.end() && it->second.refused >= kWithoutRoom && now < it->second.until &&
           bytes >= it->second.bytes;
  }

 private:
  struct Nic {
    int refused = 0;
    size_t bytes = SIZE_MAX;  // the least of them
    Clock::time_point until{};
  };
  std::unordered_map<MemoryKey, Clock::time_point> memory_;
  std::unordered_map<int, Nic> nics_;
};

struct RemoteEngineMeta {
  EngineKey key;
  RouteTable rTable;
  MemoryTable mTable;
};

struct RdmaOpRet {
  StatusCode code{StatusCode::INIT};
  std::string message;
  // Credits this submission handed to the NIC or settled itself; a submission that gives
  // up partway accounts the rest of the transfer's credits as never sent.
  int postedCredits{0};
  // QPs this submission moved to Error to stop WRs it could not otherwise bound; the
  // caller marks them failed so the next transfer replaces them.
  std::vector<ibv_qp*> cutQps;

  bool Init() { return code == StatusCode::INIT; }
  bool InProgress() { return code == StatusCode::IN_PROGRESS; }
  bool Succeeded() { return code == StatusCode::SUCCESS; }
  bool Failed() { return code > StatusCode::ERR_BEGIN; }
};

void NotifySqStateChanged(const EpPair& ep);

// `dataStatus` holds the outcome of the transfer's data WRs (CqCallbackMeta::dataStatus).
RdmaOpRet RdmaNotifyTransfer(const EpPairVec& eps, TransferStatus* dataStatus, TransferUniqueId id);

namespace detail {

// Test hook for SQ admission without proceeding to ibv_post_send on a fake QP.
bool TryReserveSqDepthForTesting(const EpPair& ep, int wrCount, std::string* errMsg = nullptr);

}  // namespace detail

struct RdmaTransferControl {
  size_t chunkBytes{0};
  int maxChunks{1};
  bool creditByWrCount{false};
  bool ownsTotalBatchSize{true};
  bool disableMerge{false};
};

RdmaOpRet RdmaBatchReadWrite(const EpPairVec& eps,
                             const std::vector<application::RdmaMemoryRegion>& localMrPerEp,
                             const std::vector<application::RdmaMemoryRegion>& remoteMrPerEp,
                             const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                             const SizeVec& sizes, std::shared_ptr<CqCallbackMeta> callbackMeta,
                             TransferUniqueId id, bool isRead, int postBatchSize,
                             const RdmaTransferControl& control);

RdmaOpRet RdmaBatchReadWrite(const EpPairVec& eps,
                             const std::vector<application::RdmaMemoryRegion>& localMrPerEp,
                             const std::vector<application::RdmaMemoryRegion>& remoteMrPerEp,
                             const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                             const SizeVec& sizes, std::shared_ptr<CqCallbackMeta> callbackMeta,
                             TransferUniqueId id, bool isRead, int postBatchSize = -1,
                             size_t chunkBytes = 0, int maxChunks = 1,
                             bool creditByWrCount = false);

RdmaOpRet RdmaBatchReadWrite(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                             const SizeVec& localOffsets,
                             const application::RdmaMemoryRegion& remote,
                             const SizeVec& remoteOffsets, const SizeVec& sizes,
                             std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id,
                             bool isRead, int postBatchSize = -1);

inline RdmaOpRet RdmaBatchRead(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                               const SizeVec& localOffsets,
                               const application::RdmaMemoryRegion& remote,
                               const SizeVec& remoteOffsets, const SizeVec& sizes,
                               std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id,
                               int postBatchSize = -1) {
  return RdmaBatchReadWrite(eps, local, localOffsets, remote, remoteOffsets, sizes, callbackMeta,
                            id, true /*isRead */, postBatchSize);
}

inline RdmaOpRet RdmaBatchWrite(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                                const SizeVec& localOffsets,
                                const application::RdmaMemoryRegion& remote,
                                const SizeVec& remoteOffsets, const SizeVec& sizes,
                                std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id,
                                int postBatchSize = -1) {
  return RdmaBatchReadWrite(eps, local, localOffsets, remote, remoteOffsets, sizes, callbackMeta,
                            id, false /*isRead */, postBatchSize);
}

inline RdmaOpRet RdmaReadWrite(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                               size_t localOffset, const application::RdmaMemoryRegion& remote,
                               size_t remoteOffset, size_t size,
                               std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id,
                               bool isRead) {
  return RdmaBatchReadWrite(eps, local, {localOffset}, remote, {remoteOffset}, {size}, callbackMeta,
                            id, isRead, 1);
}

inline RdmaOpRet RdmaRead(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                          size_t localOffset, const application::RdmaMemoryRegion& remote,
                          size_t remoteOffset, size_t size,
                          std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id) {
  return RdmaReadWrite(eps, local, localOffset, remote, remoteOffset, size, callbackMeta, id, true);
}

inline RdmaOpRet RdmaWrite(const EpPairVec& eps, const application::RdmaMemoryRegion& local,
                           size_t localOffset, const application::RdmaMemoryRegion& remote,
                           size_t remoteOffset, size_t size,
                           std::shared_ptr<CqCallbackMeta> callbackMeta, TransferUniqueId id) {
  return RdmaReadWrite(eps, local, localOffset, remote, remoteOffset, size, callbackMeta, id,
                       false);
}
}  // namespace io
}  // namespace mori
