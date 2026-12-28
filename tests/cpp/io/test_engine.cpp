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
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mori/application/utils/check.hpp"
#include "mori/io/io.hpp"
#include "mori/utils/host_utils.hpp"
#include "src/io/rdma/backend_impl.hpp"
#include "src/io/rdma/common.hpp"
#include "src/io/xgmi/backend_impl.hpp"
#ifdef MORI_IO_FAULT_INJECTION
#include "src/io/rdma/async_event_monitor.hpp"
#include "src/io/rdma/fault_injector.hpp"
#endif

using namespace mori::io;

namespace {

constexpr const char* kNoRdmaDeviceFilter = "__mori_no_such_device_for_test__";

struct TestSkip : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct TestFailure : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

void Require(bool cond, const std::string& msg) {
  if (!cond) throw TestFailure(msg);
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : key_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      hadOld_ = true;
      oldValue_ = old;
    }
    setenv(name, value, 1);
  }
  ~ScopedEnvVar() {
    if (hadOld_) {
      setenv(key_.c_str(), oldValue_.c_str(), 1);
    } else {
      unsetenv(key_.c_str());
    }
  }

 private:
  std::string key_;
  bool hadOld_{false};
  std::string oldValue_;
};

struct RegisteredGpuMem {
  IOEngine* owner{nullptr};
  MemoryDesc desc{};
  void* ptr{nullptr};

  ~RegisteredGpuMem() {
    if (owner != nullptr) owner->DeregisterMemory(desc);
    if (ptr != nullptr) HIP_RUNTIME_CHECK(hipFree(ptr));
  }
};

struct ConnectedEnginePair {
  std::unique_ptr<IOEngine> initiator;
  std::unique_ptr<IOEngine> target;

  ConnectedEnginePair(std::unique_ptr<IOEngine>&& i, std::unique_ptr<IOEngine>&& t)
      : initiator(std::move(i)), target(std::move(t)) {}
};

int GetGpuCount() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) return 0;
  return count;
}

bool WaitTransferDone(TransferStatus* status, int timeoutMs, std::string* err) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!status->Init() && !status->InProgress()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (err) {
    *err = "transfer timeout, code=" + std::to_string(status->CodeUint32()) + ", msg='" +
           status->Message() + "'";
  }
  return false;
}

// For a transfer whose status and buffers the caller owns: one still running at the
// timeout keeps using them, so the run stops here instead of unwinding and freeing them
// under it.
void WaitOrAbort(TransferStatus* status, int timeoutMs, const std::string& what) {
  std::string err;
  if (WaitTransferDone(status, timeoutMs, &err)) return;
  std::fprintf(stderr, "FATAL: %s still running after %d ms (%s); aborting\n", what.c_str(),
               timeoutMs, err.c_str());
  std::abort();
}

bool WaitInboundStatusWithTimeout(IOEngine* engine, const EngineKey& remoteKey, TransferUniqueId id,
                                  int timeoutMs, TransferStatus* out, std::string* err) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
  while (std::chrono::steady_clock::now() < deadline) {
    if (engine->PopInboundTransferStatus(remoteKey, id, out)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (err) {
    *err = "inbound timeout for transfer_uid=" + std::to_string(id) +
           ", code=" + std::to_string(out->CodeUint32()) + ", msg='" + out->Message() + "'";
  }
  return false;
}

ConnectedEnginePair CreateConnectedRdmaPair(const std::string& prefix, bool enableNotification) {
  if (!RdmaBackend::HasActiveDevices()) {
    throw TestSkip("requires at least one active RDMA device");
  }

  // Port 0 lets each backend bind its own ephemeral port. A port probed up front
  // is only free until CreateBackend binds it, and two probes can return the same one.
  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  auto initiator = std::make_unique<IOEngine>(prefix + "_initiator", cfg);
  auto target = std::make_unique<IOEngine>(prefix + "_target", cfg);

  RdmaBackendConfig rdmaCfg{};
  rdmaCfg.enableNotification = enableNotification;
  initiator->CreateBackend(BackendType::RDMA, rdmaCfg);
  target->CreateBackend(BackendType::RDMA, rdmaCfg);

  EngineDesc initiatorDesc = initiator->GetEngineDesc();
  EngineDesc targetDesc = target->GetEngineDesc();
  initiator->RegisterRemoteEngine(targetDesc);
  target->RegisterRemoteEngine(initiatorDesc);

  return ConnectedEnginePair(std::move(initiator), std::move(target));
}

RegisteredGpuMem RegisterGpuMemory(IOEngine* engine, size_t sizeBytes, int deviceId) {
  HIP_RUNTIME_CHECK(hipSetDevice(deviceId));
  void* ptr = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&ptr, sizeBytes));
  HIP_RUNTIME_CHECK(hipMemset(ptr, 0, sizeBytes));

  RegisteredGpuMem m;
  m.owner = engine;
  m.ptr = ptr;
  m.desc = engine->RegisterMemory(ptr, sizeBytes, deviceId, MemoryLocationType::GPU);
  return m;
}

void CaseSubmissionLedgerBasic() {
  constexpr uint32_t kNotifPerQp = 16;
  SubmissionLedger ledger(kNotifPerQp);
  std::atomic<int> sqDepth{5};
  TransferStatus status;
  auto meta = std::make_shared<CqCallbackMeta>(&status, 101, 8);
  const uint64_t id = ledger.Insert(3, true, meta, 8);
  Require(id == kNotifPerQp, "first ledger record id should start at notifPerQp boundary");
  int batchSize = 0;
  auto releasedMeta = ledger.ReleaseByCqe(id, &sqDepth, &batchSize);
  Require(releasedMeta != nullptr, "ledger release meta should not be null");
  Require(releasedMeta->id == 101, "unexpected transfer id from ledger release");
  Require(batchSize == 8, "unexpected batch size from ledger release");
  Require(sqDepth.load(std::memory_order_relaxed) == 2, "unexpected sq depth after release");

  SubmissionLedger ledger2(kNotifPerQp);
  std::atomic<int> sqDepth2{12};
  auto meta2 = std::make_shared<CqCallbackMeta>(&status, 202, 16);
  uint64_t postedId = ledger2.Insert(4, true, meta2, 10);
  Require(postedId == kNotifPerQp, "posted record id should respect notifPerQp offset");
  Require(ledger2.InsertOrphaned(3, meta2, 6), "an open ledger must accept an orphaned record");
  Require(ledger2.HasOrphaned(), "expected orphaned record in ledger");
  int recovered = ledger2.ReleaseOrphanedByRecovery(&sqDepth2);
  // Only Orphaned record (3 WRs) should be released; Posted record (4 WRs) preserved.
  Require(recovered == 3, "unexpected recovered wr count (should only release orphaned)");
  Require(sqDepth2.load(std::memory_order_relaxed) == 9, "unexpected sq depth after recovery");
  Require(!ledger2.HasOrphaned(), "orphaned records should be drained");
  // The Posted record should still be present and retrievable via ReleaseByCqe.
  int postedBatch = 0;
  auto postedMeta = ledger2.ReleaseByCqe(postedId, &sqDepth2, &postedBatch);
  Require(postedMeta != nullptr, "posted record should survive recovery");
  Require(postedBatch == 10, "posted record batch size mismatch");
  Require(sqDepth2.load(std::memory_order_relaxed) == 5, "sq depth after posted CQE release");
}

void CaseSubmissionLedgerFailAll() {
  constexpr uint32_t kNotifPerQp = 16;
  SubmissionLedger ledger(kNotifPerQp);
  std::atomic<int> sqDepth{10};
  TransferStatus statusA;
  TransferStatus statusB;
  statusA.SetCode(StatusCode::IN_PROGRESS);
  statusB.SetCode(StatusCode::IN_PROGRESS);

  // Two records share metaA, mirroring one batch with several signaled sub-batches.
  auto metaA = std::make_shared<CqCallbackMeta>(&statusA, 301, 4);
  auto metaB = std::make_shared<CqCallbackMeta>(&statusB, 302, 2);
  const uint64_t idA1 = ledger.Insert(3, true, metaA, 2);
  ledger.Insert(2, true, metaA, 2);
  Require(ledger.InsertOrphaned(1, metaB, 2), "an open ledger must accept an orphaned record");

  const int failed = ledger.FailAll(StatusCode::ERR_RDMA_OP, "qp died", &sqDepth);
  Require(failed == 2, "FailAll should fail each distinct transfer exactly once");
  Require(statusA.Failed(), "shared-meta transfer should be failed");
  Require(statusB.Failed(), "orphaned record's transfer should be failed");
  Require(statusA.Message() == "qp died", "failure message should propagate");
  // All 6 posted WRs (3 + 2 + 1) released, including the orphaned record's.
  Require(sqDepth.load(std::memory_order_relaxed) == 4, "unexpected sq depth after FailAll");

  int batchSize = 0;
  Require(ledger.ReleaseByCqe(idA1, &sqDepth, &batchSize) == nullptr,
          "FailAll should leave the ledger empty");
  Require(!ledger.HasOrphaned(), "FailAll should drain orphaned records too");

  // A CQE landing after FailAll must not resurrect the transfer as successful.
  Require(metaA->status.load() == nullptr, "FailAll should claim the status pointer");
  Require(statusA.Code() == StatusCode::ERR_RDMA_OP, "status must stay failed");
}

// A transfer striped over two QPs: one QP dies while the other still has its WRs on the
// wire. The transfer must not report failed until the live QP's WRs finish, or a caller
// freeing its buffers on that failure would let them keep moving data.
void CaseTransferFailureWaitsForEveryQp() {
  constexpr uint32_t kNotifPerQp = 16;
  SubmissionLedger dead(kNotifPerQp);
  SubmissionLedger live(kNotifPerQp);
  std::atomic<int> sqDepthDead{2};
  std::atomic<int> sqDepthLive{2};
  TransferStatus status;
  status.SetCode(StatusCode::IN_PROGRESS);
  auto meta = std::make_shared<CqCallbackMeta>(&status, 701, 4);
  dead.Insert(2, true, meta, 2);
  const uint64_t liveId = live.Insert(2, true, meta, 2);

  // The transfer still waits on the live QP, so this FailAll does not fail it yet.
  Require(dead.FailAll(StatusCode::ERR_RDMA_OP, "qp died", &sqDepthDead) == 0,
          "FailAll should count only the transfers it turned terminal");
  Require(status.InProgress(), "a failure must wait for the transfer's WRs on the live QP");

  int credits = 0;
  auto released = live.ReleaseByCqe(liveId, &sqDepthLive, &credits);
  Require(released != nullptr, "the live QP's record should still be there");
  released->Account(credits, StatusCode::SUCCESS, "success");
  Require(status.Failed(), "once every WR is done, the transfer reports its failure");
  Require(status.Message() == "qp died", "the failure, not the later success, is reported");

  // A flush cascade is reported only when no root cause was seen.
  TransferStatus cascaded;
  cascaded.SetCode(StatusCode::IN_PROGRESS);
  auto meta2 = std::make_shared<CqCallbackMeta>(&cascaded, 702, 3);
  meta2->Account(1, StatusCode::ERR_RDMA_OP, "flushed", /*rootCause=*/false);
  meta2->Account(1, StatusCode::ERR_RDMA_OP, "retry exceeded");
  meta2->Account(1, StatusCode::ERR_RDMA_OP, "flushed", /*rootCause=*/false);
  Require(cascaded.Failed() && cascaded.Message() == "retry exceeded",
          "the root cause should win over flushes on either side of it");

  // A submission that gave up after posting part of the transfer: the unposted credits
  // are accounted at once, the posted ones only by their completion.
  TransferStatus partial;
  partial.SetCode(StatusCode::IN_PROGRESS);
  auto meta3 = std::make_shared<CqCallbackMeta>(&partial, 703, 5);
  const int posted = 3;  // RdmaOpRet::postedCredits of the submission that gave up
  meta3->Account(meta3->totalBatchSize - posted, StatusCode::ERR_RDMA_OP, "post failed");
  Require(partial.InProgress(), "posted WRs keep the transfer in progress");
  meta3->Account(3, StatusCode::SUCCESS, "success");
  Require(partial.Failed() && partial.Message() == "post failed",
          "the post failure is reported once the posted WRs complete");
}

void CaseSubmissionLedgerClosedAfterFailAll() {
  constexpr uint32_t kNotifPerQp = 16;
  SubmissionLedger ledger(kNotifPerQp);
  std::atomic<int> sqDepth{8};
  TransferStatus status;
  status.SetCode(StatusCode::IN_PROGRESS);
  auto meta = std::make_shared<CqCallbackMeta>(&status, 401, 1);
  ledger.Insert(2, true, meta, 1);

  Require(!ledger.Closed(), "a fresh ledger accepts records");
  ledger.FailAll(StatusCode::ERR_RDMA_OP, "cq died", &sqDepth);
  Require(ledger.Closed(), "FailAll should close the ledger");

  // A submitter that cleared the degraded check just before the async event
  // landed still reaches Insert(). Accepting it would post a signaled WR onto a
  // QP/CQ that can no longer produce the CQE that completes it.
  TransferStatus lateStatus;
  lateStatus.SetCode(StatusCode::IN_PROGRESS);
  auto lateMeta = std::make_shared<CqCallbackMeta>(&lateStatus, 402, 1);
  const uint64_t lateId = ledger.Insert(3, true, lateMeta, 1);
  Require(lateId == SubmissionLedger::kInvalidRecordId, "a closed ledger must refuse new records");
  // The refusal has to be visible to the caller: those WRs were reserved and
  // posted by the submitter and were never in this ledger, so FailAll() could not
  // have released them. Silently dropping the insert would strand the reservation.
  Require(!ledger.InsertOrphaned(3, lateMeta, 1),
          "a closed ledger must report orphaned records as refused");
  Require(!ledger.HasOrphaned(), "a closed ledger must refuse orphaned records too");
  Require(sqDepth.load(std::memory_order_relaxed) == 6, "a refused record must not touch sq depth");
  Require(lateStatus.Code() == StatusCode::IN_PROGRESS,
          "refusing a record leaves the status for the submitter to fail");
}

// Notifications disabled is a valid configuration (enableNotification=false), and
// it leaves notifPerQp free to be 0. Record ids start at the Zone B boundary, so
// a ledger built that way would hand out 0 for its first record -- which is also
// kInvalidRecordId, making every first submission look refused.
void CaseSubmissionLedgerNotifDisabled() {
  SubmissionLedger ledger(0);
  std::atomic<int> sqDepth{6};
  TransferStatus status;
  status.SetCode(StatusCode::IN_PROGRESS);
  auto meta = std::make_shared<CqCallbackMeta>(&status, 501, 1);

  const uint64_t id = ledger.Insert(2, true, meta, 1);
  Require(id != SubmissionLedger::kInvalidRecordId,
          "an open ledger with notifPerQp==0 must not return the invalid sentinel");
  Require(!ledger.Closed(), "the ledger is open; the refusal path must not have been taken");

  int batchSize = 0;
  auto releasedMeta = ledger.ReleaseByCqe(id, &sqDepth, &batchSize);
  Require(releasedMeta != nullptr, "the first record must be resolvable by its own id");
  Require(releasedMeta->id == 501, "unexpected transfer id from ledger release");
  Require(sqDepth.load(std::memory_order_relaxed) == 4, "unexpected sq depth after release");

  // wr_id 0 stays reserved for unsignaled WRs, so no record may ever claim it.
  SubmissionLedger fresh(0);
  auto guard = fresh.InsertForPost(1, meta, 1);
  Require(guard.RecordId() != 0, "record ids must skip wr_id 0 even when Zone A is empty");
}

// The window Copilot and maning00 both flagged: a fatal async event landing after
// Insert() but before ibv_post_send(). FailAll() must not be able to retire the
// record while the post is still in flight, or the reservation is released twice
// (once by FailAll, once by the submitter's reject path) or the WR goes out on a
// dead QP with nothing left to account for it.
void CaseSubmissionLedgerPostCommitRace() {
  constexpr uint32_t kNotifPerQp = 16;

  // Variant 1: the post lands. FailAll() must wait for the commit, then fail the
  // record exactly once and release its depth exactly once.
  {
    SubmissionLedger ledger(kNotifPerQp);
    std::atomic<int> sqDepth{10};
    TransferStatus status;
    status.SetCode(StatusCode::IN_PROGRESS);
    auto meta = std::make_shared<CqCallbackMeta>(&status, 601, 1);

    auto guard = ledger.InsertForPost(3, meta, 1);
    Require(static_cast<bool>(guard), "an open ledger must admit the record");

    std::atomic<bool> failAllReturned{false};
    std::atomic<int> failed{-1};
    std::thread failer([&]() {
      failed.store(ledger.FailAll(StatusCode::ERR_RDMA_OP, "qp died mid-post", &sqDepth));
      failAllReturned.store(true, std::memory_order_release);
    });

    // FailAll() closes the ledger immediately but must block in the drain. Give
    // it room to get there and confirm it has not resolved the record.
    for (int i = 0; i < 200 && !ledger.Closed(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Require(ledger.Closed(), "FailAll must close the ledger before draining");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Require(!failAllReturned.load(std::memory_order_acquire),
            "FailAll must block while a post is still outstanding");
    Require(!status.Failed(), "the transfer must not be failed while its WR may still post");
    Require(sqDepth.load(std::memory_order_relaxed) == 10,
            "sq depth must not move until the post outcome is known");

    guard.MarkPosted();
    guard.Commit();
    failer.join();

    Require(failed.load() == 1, "FailAll must fail the committed record exactly once");
    Require(status.Failed(), "a posted record on a dead QP must be failed");
    Require(sqDepth.load(std::memory_order_relaxed) == 7,
            "the posted record's depth must be released exactly once");
  }

  // Variant 2: the post never reaches the wire. The record must vanish without
  // FailAll() touching sqDepth -- the submitter still owns that reservation and
  // releases it on its own reject path.
  {
    SubmissionLedger ledger(kNotifPerQp);
    std::atomic<int> sqDepth{10};
    TransferStatus status;
    status.SetCode(StatusCode::IN_PROGRESS);
    auto meta = std::make_shared<CqCallbackMeta>(&status, 602, 1);

    auto guard = ledger.InsertForPost(3, meta, 1);
    std::thread failer(
        [&]() { ledger.FailAll(StatusCode::ERR_RDMA_OP, "qp died mid-post", &sqDepth); });
    for (int i = 0; i < 200 && !ledger.Closed(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    guard.Commit();  // not posted
    failer.join();

    Require(sqDepth.load(std::memory_order_relaxed) == 10,
            "an unposted record must leave sq depth to the submitter");
    Require(!ledger.HasOrphaned(), "an unposted record must not linger in the ledger");
  }

  // The destructor is the backstop: a submitter that returns early without an
  // explicit Commit() must still release FailAll() from its drain.
  {
    SubmissionLedger ledger(kNotifPerQp);
    std::atomic<int> sqDepth{4};
    TransferStatus status;
    status.SetCode(StatusCode::IN_PROGRESS);
    auto meta = std::make_shared<CqCallbackMeta>(&status, 603, 1);

    std::thread failer([&]() {
      // Let the guard go out of scope first in the common case; either order is
      // fine, the point is that FailAll() always returns.
      ledger.FailAll(StatusCode::ERR_RDMA_OP, "qp died", &sqDepth);
    });
    {
      auto guard = ledger.InsertForPost(2, meta, 1);
    }
    failer.join();
    Require(ledger.Closed(), "FailAll must complete once the guard is destroyed");
  }
}

EpPair MakeAsyncEventEp(ibv_qp* qp, ibv_cq* cq, uint32_t qpn) {
  EpPair ep{};
  ep.local.ibvHandle.qp = qp;
  ep.local.ibvHandle.cq = cq;
  ep.local.handle.qpn = qpn;
  return ep;
}

// Concurrency stress for the ledger-close race. Primarily a ThreadSanitizer
// target: build test_engine with -fsanitize=thread and run this to prove that
// closed_, records_, and sqDepth are synchronized across the three real actors —
// submitters calling Insert(), the CQ poller calling ReleaseByCqe(), and the
// async-event monitor calling FailAll(). The functional asserts below also hold
// without TSan, but the point is that TSan sees no unsynchronized access on any
// interleaving it observes.
void CaseSubmissionLedgerCloseRaceStress() {
  constexpr uint32_t kNotifPerQp = 16;
  constexpr int kIterations = 400;
  constexpr int kSubmitters = 4;
  constexpr int kRecordsPerSubmitter = 32;

  for (int iter = 0; iter < kIterations; ++iter) {
    SubmissionLedger ledger(kNotifPerQp);
    // Start with a large depth so releases never drive it negative; the exact
    // final value is not asserted (races decide how much each actor claims), only
    // that no torn/unsynchronized access occurs and the invariant below holds.
    std::atomic<int> sqDepth{1 << 20};

    // Each submitter keeps the ids it successfully inserted and the ids that were
    // refused, so we can assert the partition: every id is either accepted (and
    // therefore later failed/released) or refused with kInvalidRecordId — never a
    // torn in-between.
    std::vector<std::vector<uint64_t>> acceptedIds(kSubmitters);
    std::atomic<int> refusedCount{0};

    // A shared status per submitter; CqCallbackMeta is claimed exactly once via
    // the status.exchange() first-claimant rule, exercised by CQE vs FailAll.
    std::vector<TransferStatus> statuses(kSubmitters);
    for (auto& s : statuses) s.SetCode(StatusCode::IN_PROGRESS);

    std::atomic<bool> go{false};

    auto submitter = [&](int tid) {
      while (!go.load(std::memory_order_acquire)) { /* spin to align threads */
      }
      auto meta = std::make_shared<CqCallbackMeta>(&statuses[tid],
                                                   static_cast<TransferUniqueId>(1000 + tid), 1);
      for (int r = 0; r < kRecordsPerSubmitter; ++r) {
        // Mirror the real submitter: admit, "post", commit. The guard is what
        // FailAll() drains on, so this is the interleaving that matters.
        auto guard = ledger.InsertForPost(1, meta, 1);
        if (!guard) {
          refusedCount.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        acceptedIds[tid].push_back(guard.RecordId());
        // Alternate posted/unposted so both commit outcomes race FailAll().
        if ((r & 1) == 0) guard.MarkPosted();
        guard.Commit();
      }
    };

    // The CQ poller: races FailAll by releasing whatever ids it can see. It reads
    // from acceptedIds without a lock, so it only touches its own copies via the
    // ledger's synchronized ReleaseByCqe (the vector reads are ordered by the
    // join at the end, not during the race — the poller instead drains by id
    // range, which ReleaseByCqe safely resolves to "present or already gone").
    auto poller = [&]() {
      while (!go.load(std::memory_order_acquire)) { /* align */
      }
      int batchSize = 0;
      for (uint64_t id = kNotifPerQp;
           id < kNotifPerQp + static_cast<uint64_t>(kSubmitters) * kRecordsPerSubmitter; ++id) {
        // ReleaseByCqe is a no-op for ids not present (returns nullptr); safe to
        // call speculatively while submitters are still inserting.
        ledger.ReleaseByCqe(id, &sqDepth, &batchSize);
      }
    };

    auto failer = [&]() {
      while (!go.load(std::memory_order_acquire)) { /* align */
      }
      ledger.FailAll(StatusCode::ERR_RDMA_OP, "stress fatal", &sqDepth);
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < kSubmitters; ++t) threads.emplace_back(submitter, t);
    threads.emplace_back(poller);
    threads.emplace_back(failer);

    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();

    // Invariant: the ledger is closed once FailAll ran, and after all threads
    // join no record can be inserted anymore (a late submitter would have been
    // refused). Every accepted id was a real allocation; every refusal returned
    // the sentinel. The total accepted + refused equals the total attempted, with
    // no lost or duplicated outcome.
    Require(ledger.Closed(), "FailAll must leave the ledger closed after the race");
    int accepted = 0;
    for (const auto& v : acceptedIds) accepted += static_cast<int>(v.size());
    const int attempted = kSubmitters * kRecordsPerSubmitter;
    Require(accepted + refusedCount.load(std::memory_order_relaxed) == attempted,
            "every Insert must be accounted for as either accepted or refused");

    // A post-close insert must still be refused (the race is over, ledger closed).
    TransferStatus lateStatus;
    lateStatus.SetCode(StatusCode::IN_PROGRESS);
    auto lateMeta = std::make_shared<CqCallbackMeta>(&lateStatus, 9999, 1);
    Require(ledger.Insert(1, true, lateMeta, 1) == SubmissionLedger::kInvalidRecordId,
            "a closed ledger must keep refusing records after the race resolves");
    Require(!ledger.InsertForPost(1, lateMeta, 1),
            "a closed ledger must keep refusing post admissions after the race resolves");
    Require(sqDepth.load(std::memory_order_relaxed) >= 0,
            "sq depth must never be driven negative by the close race");
  }
}

void CaseAsyncEventScopeMatching() {
  // Two NICs that handed out the same qp_num, which is the normal case: qp_num is
  // only unique within one device.
  ibv_context ctxA{};
  ibv_context ctxB{};
  ibv_qp qpA{};
  ibv_qp qpB{};
  qpA.context = &ctxA;
  qpB.context = &ctxB;
  ibv_cq cqA{};
  ibv_cq cqB{};

  constexpr uint32_t kSharedQpn = 137;
  const EpPair epA = MakeAsyncEventEp(&qpA, &cqA, kSharedQpn);
  const EpPair epB = MakeAsyncEventEp(&qpB, &cqB, kSharedQpn);

  QpErrorEvent qpEvent;
  qpEvent.scope = QpErrorEvent::Scope::kQueuePair;
  qpEvent.qpNum = kSharedQpn;
  qpEvent.context = &ctxA;
  Require(EndpointAffectedByAsyncEvent(qpEvent, epA), "QP event must hit its own endpoint");
  Require(!EndpointAffectedByAsyncEvent(qpEvent, epB),
          "QP event must not hit a same-qpn endpoint on another device");

  QpErrorEvent cqEvent;
  cqEvent.scope = QpErrorEvent::Scope::kCompletionQueue;
  cqEvent.cq = &cqB;
  cqEvent.context = &ctxB;
  Require(EndpointAffectedByAsyncEvent(cqEvent, epB), "CQ event must hit the endpoint on that CQ");
  Require(!EndpointAffectedByAsyncEvent(cqEvent, epA), "CQ event must not hit another CQ");

  QpErrorEvent deviceEvent;
  deviceEvent.scope = QpErrorEvent::Scope::kDevice;
  deviceEvent.context = &ctxA;
  Require(EndpointAffectedByAsyncEvent(deviceEvent, epA),
          "device event must hit every endpoint on its context");
  Require(!EndpointAffectedByAsyncEvent(deviceEvent, epB),
          "device event must not cross into another context");

  const EpPair unbuilt = MakeAsyncEventEp(nullptr, nullptr, kSharedQpn);
  Require(!EndpointAffectedByAsyncEvent(qpEvent, unbuilt),
          "an endpoint with no verbs QP must never match");
}

EpPair MakeSqAdmissionEp(int maxSqDepth, int currentDepth, bool withAdmission = true) {
  EpPair ep{};
  ep.sqDepth = std::make_shared<std::atomic<int>>(currentDepth);
  ep.maxSqDepth = maxSqDepth;
  ep.degraded = std::make_shared<std::atomic<bool>>(false);
  if (withAdmission) ep.sqAdmission = std::make_shared<SqAdmissionEvent>();
  return ep;
}

bool WaitForSqAdmissionWaiter(const EpPair& ep) {
  Require(ep.sqAdmission != nullptr, "test EP must have sq admission state");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (std::chrono::steady_clock::now() < deadline) {
    if (ep.sqAdmission->waiters.load(kSqAdmissionOrder) > 0) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

void CaseSqAdmissionReleaseWakesWaiter() {
  EpPair ep = MakeSqAdmissionEp(1, 1);
  bool reserveOk = false;
  std::string err;

  std::thread worker([&]() { reserveOk = detail::TryReserveSqDepthForTesting(ep, 1, &err); });

  const bool sawWaiter = WaitForSqAdmissionWaiter(ep);
  const auto releaseAt = std::chrono::steady_clock::now();
  ep.sqDepth->fetch_sub(1, kSqAdmissionOrder);
  NotifySqStateChanged(ep);
  worker.join();

  Require(sawWaiter, "timed out waiting for SQ admission waiter in release wake");
  const auto wakeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - releaseAt)
                          .count();
  Require(reserveOk, "reserve should succeed after SQ depth release: " + err);
  Require(wakeMs < 1000, "reserve should wake promptly after SQ depth release");
  Require(ep.sqDepth->load(kSqAdmissionOrder) == 1, "release wake should reserve returned credit");
  Require(ep.sqAdmission->waiters.load(kSqAdmissionOrder) == 0,
          "waiter count should be cleared after release wake");
}

void CaseSqAdmissionDegradedWakesWaiter() {
  EpPair ep = MakeSqAdmissionEp(1, 1);
  bool reserveOk = true;
  std::string err;

  std::thread worker([&]() { reserveOk = detail::TryReserveSqDepthForTesting(ep, 1, &err); });

  const bool sawWaiter = WaitForSqAdmissionWaiter(ep);
  const auto notifyAt = std::chrono::steady_clock::now();
  ep.degraded->store(true, kSqAdmissionOrder);
  NotifySqStateChanged(ep);
  worker.join();

  Require(sawWaiter, "timed out waiting for SQ admission waiter in degraded wake");
  const auto wakeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - notifyAt)
                          .count();
  Require(!reserveOk, "reserve should fail after degraded notification");
  Require(err.find("degraded") != std::string::npos,
          "degraded wake should report degraded failure, got: " + err);
  Require(wakeMs < 1000, "reserve should wake promptly after degraded notification");
  Require(ep.sqAdmission->waiters.load(kSqAdmissionOrder) == 0,
          "waiter count should be cleared after degraded wake");
}

void CaseSqAdmissionNegativeDepthReserveRepairsCounter() {
  EpPair ep = MakeSqAdmissionEp(2, -1);
  std::string err;
  Require(detail::TryReserveSqDepthForTesting(ep, 1, &err),
          "reserve from negative sqDepth should succeed: " + err);
  Require(ep.sqDepth->load(kSqAdmissionOrder) == 1,
          "reserve from negative sqDepth should repair counter to requested credit");
}

void CaseSqAdmissionMissingEventFallsBack() {
  EpPair ep = MakeSqAdmissionEp(1, 0, false);
  std::string err;
  Require(detail::TryReserveSqDepthForTesting(ep, 1, &err),
          "reserve should work when sqAdmission is absent: " + err);
  Require(ep.sqDepth->load(kSqAdmissionOrder) == 1,
          "reserve without sqAdmission should still update sqDepth");
}

void CaseWrIdNamespaceHelpers() {
  const uint64_t taggedZero = MakeNotifSendWrId(0);
  Require(taggedZero == kNotifSendWrIdTag, "tagged zero should only set the reserved high bit");
  Require(IsNotifSendWrId(taggedZero), "tagged zero should be recognized as notification SEND");
  Require(ExtractTransferIdFromWrId(taggedZero) == 0,
          "extracting transfer id from tagged zero should yield zero");

  const TransferUniqueId plainId = 1023;
  const uint64_t taggedPlain = MakeNotifSendWrId(plainId);
  Require(IsNotifSendWrId(taggedPlain), "tagged plain id should be recognized");
  Require(ExtractTransferIdFromWrId(taggedPlain) == plainId,
          "extracting transfer id should preserve the original low bits");

  const TransferUniqueId externalTaggedId = kNotifSendWrIdTag | TransferUniqueId{42};
  const uint64_t taggedMasked = MakeNotifSendWrId(externalTaggedId);
  Require(IsNotifSendWrId(taggedMasked), "masked tagged id should still carry the SEND tag");
  Require(ExtractTransferIdFromWrId(taggedMasked) == 42,
          "high-bit caller ids should be masked before tagging");
  Require(!IsNotifSendWrId(4096), "ledger-range ids without bit 63 should not be SEND-tagged");
}

void CaseRdmaBackendConfigChunkingFields() {
  RdmaBackendConfig defaultCfg{};
  Require(defaultCfg.chunkBytes == 65536, "default chunkBytes should be 64KB");

  RdmaBackendConfig cfg{4, -1, 2, PollCqMode::POLLING, true, 2048, true, 65536, 32, 2};
  Require(cfg.qpPerTransfer == 4, "qpPerTransfer constructor field mismatch");
  Require(cfg.postBatchSize == -1, "postBatchSize constructor field mismatch");
  Require(cfg.numWorkerThreads == 2, "numWorkerThreads constructor field mismatch");
  Require(cfg.enableNotification, "enableNotification constructor field mismatch");
  Require(cfg.notifPerQp == 2048, "notifPerQp constructor field mismatch");
  Require(cfg.enableTransferChunking, "enableTransferChunking constructor field mismatch");
  Require(cfg.chunkBytes == 65536, "chunkBytes constructor field mismatch");
  Require(cfg.maxChunksPerTransfer == 32, "maxChunksPerTransfer constructor field mismatch");
  Require(cfg.numNicsPerTransfer == 2, "numNicsPerTransfer constructor field mismatch");
}

void CaseResolveRequestedNics() {
  RdmaBackendConfig cfg{};
  cfg.numNicsPerTransfer = 4;

  TopoKey cpu0{0, MemoryLocationType::CPU, 0};
  TopoKey cpu1{1, MemoryLocationType::CPU, 1};
  TopoKey gpu0{0, MemoryLocationType::GPU, -1};

  Require(ResolveRequestedNics(cfg, cpu0, cpu1) == 4,
          "host-host session should honor configured NIC count");
  Require(ResolveRequestedNics(cfg, gpu0, cpu0) == 1, "GPU-local session should force single-NIC");
  Require(ResolveRequestedNics(cfg, cpu0, gpu0) == 1, "GPU-remote session should force single-NIC");
}

void RequireChunkPlanCoverage(const std::vector<std::pair<uint64_t, uint32_t>>& plan,
                              uint32_t total) {
  uint64_t expectedOffset = 0;
  uint64_t totalLength = 0;
  for (const auto& [offset, length] : plan) {
    Require(offset == expectedOffset, "chunk plan must be contiguous");
    expectedOffset += length;
    totalLength += length;
  }
  Require(totalLength == total, "chunk plan total length mismatch");
}

void CasePlanChunksBoundaries() {
  {
    auto plan = PlanChunks(0, 65536, 8);
    Require(plan.empty(), "zero-length plan should be empty");
  }
  {
    auto plan = PlanChunks(65536, 0, 8);
    Require(plan.size() == 1, "chunkBytes==0 should disable splitting");
    Require(plan[0].first == 0 && plan[0].second == 65536, "unsplit plan mismatch");
  }
  {
    auto plan = PlanChunks(65536, 65536, 8);
    Require(plan.size() == 1, "total==chunkBytes should not split");
    Require(plan[0].first == 0 && plan[0].second == 65536, "boundary non-split mismatch");
  }
  {
    auto plan = PlanChunks(65537, 65536, 8);
    Require(plan.size() == 2, "chunkBytes+1 should split into 2 chunks");
    RequireChunkPlanCoverage(plan, 65537);
    Require(plan[0].second == 32769 && plan[1].second == 32768,
            "unexpected chunkBytes+1 split geometry");
  }
  {
    auto plan = PlanChunks(1024 * 1024, 131072, 4);
    Require(plan.size() == 4, "maxChunks must cap chunk count");
    RequireChunkPlanCoverage(plan, 1024 * 1024);
    for (const auto& [_, length] : plan) {
      Require(length == 262144, "capped chunk plan should rebalance evenly");
    }
  }
  {
    auto plan = PlanChunks(65536, 65536, 0);
    Require(plan.empty(), "invalid maxChunks should produce empty plan");
  }
}

void CaseChunkGeometrySingleSgeCountMatchesPlanner() {
  constexpr uint64_t kKiB = 1024ull;
  constexpr uint64_t kMiB = 1024ull * kKiB;
  constexpr uint64_t kGiB = 1024ull * kMiB;

  const std::vector<size_t> chunkBytesValues{4 * kKiB, 64 * kKiB, kMiB, 0};
  const std::vector<int> maxChunksValues{1, 4, 64, 4096};
  const std::vector<uint64_t> maxMessageValues{8 * kKiB, kMiB, 0x80000000ull};
  const std::vector<uint64_t> totals{0, 1, 4095, 4096, 4097, 64 * kKiB, kMiB, kGiB};

  for (size_t chunkBytes : chunkBytesValues) {
    for (int maxChunks : maxChunksValues) {
      for (uint64_t maxMessageSize : maxMessageValues) {
        for (uint64_t total : totals) {
          const uint64_t actual = CountChunksForSize(total, chunkBytes, maxChunks, maxMessageSize);

          uint64_t expected = 1;
          const bool splittable =
              total != 0 && ((chunkBytes > 0 && total > chunkBytes) || total > maxMessageSize);
          if (splittable) {
            std::vector<ibv_sge> sges{
                ibv_sge{.addr = 0x1000000000ull, .length = static_cast<uint32_t>(total), .lkey = 1},
            };
            std::vector<ChunkedSgeSegment> segments;
            PlanSgeStreamChunks(segments, sges, total, chunkBytes, maxChunks, maxMessageSize);
            expected = segments.size();
          }

          Require(actual == expected,
                  "CountChunksForSize mismatch for total=" + std::to_string(total) +
                      " chunkBytes=" + std::to_string(chunkBytes) +
                      " maxChunks=" + std::to_string(maxChunks) + " maxMessageSize=" +
                      std::to_string(maxMessageSize) + " expected=" + std::to_string(expected) +
                      " actual=" + std::to_string(actual));
        }
      }
    }
  }
}

void CaseChunkGeometryProperties() {
  ChunkGeometry geometry = PlanChunkGeometry(6, 1, 4, 2);
  Require(geometry.finalCount == 4, "geometry repro should cap soft count at 4");
  Require(geometry.targetChunkBytes == 2, "geometry target should respect max message size");
  Require(CountChunksForSize(6, 1, 4, 2) == 3,
          "actual chunk count should be ceil(total/target), not finalCount");

  const std::vector<uint64_t> totals{1, 4096, 4097, 1024 * 1024, 17 * 1024 * 1024};
  const std::vector<uint64_t> maxMessages{2, 4096, 65536, 1024 * 1024};
  for (uint64_t total : totals) {
    for (uint64_t maxMessage : maxMessages) {
      ChunkGeometry g = PlanChunkGeometry(total, 4096, 64, maxMessage);
      Require(g.targetChunkBytes <= maxMessage,
              "target chunk bytes must not exceed max message size");
      Require(CountChunksForSize(total, 4096, 64, maxMessage) >= 1,
              "non-empty requests must emit at least one WR");
    }
  }
}

void CaseChunkCountSplitInvariant() {
  constexpr size_t kKiB = 1024ull;
  constexpr size_t kMiB = 1024ull * kKiB;
  const SizeVec sizes{0, 1, 4096, 4097, 64 * kKiB + 1, kMiB, 3 * kMiB + 7};
  constexpr size_t kChunkBytes = 64 * kKiB;
  constexpr int kMaxChunks = 64;
  constexpr uint64_t kMaxMessageSize = kMiB;

  auto countRange = [&](size_t begin, size_t end) {
    uint64_t sum = 0;
    for (size_t i = begin; i < end; ++i) {
      sum += CountChunksForSize(sizes[i], kChunkBytes, kMaxChunks, kMaxMessageSize);
    }
    return sum;
  };

  const uint64_t full = countRange(0, sizes.size());
  const std::vector<std::vector<size_t>> partitions{
      {0, sizes.size()},
      {0, 1, sizes.size()},
      {0, 2, 5, sizes.size()},
      {0, 3, 3, sizes.size()},
  };
  for (const auto& cuts : partitions) {
    uint64_t partitioned = 0;
    for (size_t i = 1; i < cuts.size(); ++i) {
      partitioned += countRange(cuts[i - 1], cuts[i]);
    }
    Require(partitioned == full, "chunk count must be invariant under worker splits");
  }
}

EpPair MakeRejectingEp(uint64_t maxMessageSize, uint32_t maxSge = 8) {
  EpPair ep{};
  ep.local.handle.maxSge = maxSge;
  ep.local.maxMsgSize = maxMessageSize;
  ep.sqDepth = std::make_shared<std::atomic<int>>(0);
  ep.maxSqDepth = 0;
  ep.degraded = std::make_shared<std::atomic<bool>>(false);
  ep.ledger = std::make_shared<SubmissionLedger>(16);
  return ep;
}

void CaseRdmaTransferControlDisableMergeAndOwnsTotal() {
  EpPairVec eps{MakeRejectingEp(1024 * 1024)};
  mori::application::RdmaMemoryRegion localMr{
      .addr = 0x1000000000ull,
      .lkey = 1,
      .rkey = 0,
      .length = 4096,
  };
  mori::application::RdmaMemoryRegion remoteMr{
      .addr = 0x2000000000ull,
      .lkey = 0,
      .rkey = 2,
      .length = 4096,
  };
  SizeVec offsets{0, 1024, 2048};
  SizeVec sizes{1024, 1024, 1024};

  RdmaTransferControl control{};
  control.chunkBytes = 4096;
  control.maxChunks = 64;
  control.creditByWrCount = true;
  control.ownsTotalBatchSize = true;
  control.disableMerge = true;

  TransferStatus status;
  auto meta = std::make_shared<CqCallbackMeta>(&status, 91, 99);
  RdmaOpRet ret = RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                                     std::vector<mori::application::RdmaMemoryRegion>{remoteMr},
                                     offsets, offsets, sizes, meta, 91, false, -1, control);
  Require(ret.Failed(), "rejecting EP should fail before post");
  Require(meta->totalBatchSize == 3, "disableMerge should keep one WR per request");
  Require(ret.message.find("requested=3") != std::string::npos,
          "disableMerge path should reserve three WRs; got: " + ret.message);

  control.disableMerge = false;
  meta = std::make_shared<CqCallbackMeta>(&status, 92, 99);
  ret = RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                           std::vector<mori::application::RdmaMemoryRegion>{remoteMr}, offsets,
                           offsets, sizes, meta, 92, false, -1, control);
  Require(ret.Failed(), "rejecting EP should fail before post");
  Require(meta->totalBatchSize == 1, "merge-enabled path should collapse contiguous requests");
  Require(ret.message.find("requested=1") != std::string::npos,
          "merge-enabled path should reserve one WR; got: " + ret.message);

  control.disableMerge = true;
  control.ownsTotalBatchSize = false;
  meta = std::make_shared<CqCallbackMeta>(&status, 93, 42);
  ret = RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                           std::vector<mori::application::RdmaMemoryRegion>{remoteMr}, offsets,
                           offsets, sizes, meta, 93, false, -1, control);
  Require(ret.Failed(), "rejecting EP should fail before post");
  Require(meta->totalBatchSize == 42,
          "worker control must not overwrite dispatcher-owned totalBatchSize");
  Require(ret.message.find("requested=3") != std::string::npos,
          "worker no-merge path should still post one WR per request; got: " + ret.message);
}

void CaseRdmaRejectsSingleRequestLargerThanUint32() {
  EpPairVec eps{MakeRejectingEp(1024 * 1024)};
  const size_t tooLarge = static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1;
  mori::application::RdmaMemoryRegion localMr{
      .addr = 0x1000000000ull,
      .lkey = 1,
      .rkey = 0,
      .length = tooLarge,
  };
  mori::application::RdmaMemoryRegion remoteMr{
      .addr = 0x2000000000ull,
      .lkey = 0,
      .rkey = 2,
      .length = tooLarge,
  };

  TransferStatus status;
  auto meta = std::make_shared<CqCallbackMeta>(&status, 94, 1);
  RdmaTransferControl control{};
  RdmaOpRet ret =
      RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                         std::vector<mori::application::RdmaMemoryRegion>{remoteMr}, SizeVec{0},
                         SizeVec{0}, SizeVec{tooLarge}, meta, 94, false, -1, control);

  Require(ret.Failed(), "single requests larger than uint32 SGE length must be rejected");
  Require(ret.code == StatusCode::ERR_INVALID_ARGS, "oversized single request status mismatch");
  Require(ret.message.find("UINT32_MAX") != std::string::npos,
          "oversized single request error should mention UINT32_MAX");
}

void CaseChunkingDisabledOversizedWrReturnsError() {
  constexpr size_t kMiB = 1024ull * 1024ull;

  EpPair ep{};
  ep.local.handle.maxSge = 2;
  ep.local.maxMsgSize = 3 * kMiB;
  EpPairVec eps{ep};

  mori::application::RdmaMemoryRegion localMr{
      .addr = 0x1000000000ull,
      .lkey = 1,
      .rkey = 0,
      .length = 10 * kMiB,
  };
  mori::application::RdmaMemoryRegion remoteMr{
      .addr = 0x2000000000ull,
      .lkey = 0,
      .rkey = 2,
      .length = 4 * kMiB,
  };
  SizeVec localOffsets{0, 8 * kMiB};
  SizeVec remoteOffsets{0, 2 * kMiB};
  SizeVec sizes{2 * kMiB, 2 * kMiB};

  TransferStatus status;
  auto meta = std::make_shared<CqCallbackMeta>(&status, 77, static_cast<int>(sizes.size()));
  RdmaOpRet ret =
      RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                         std::vector<mori::application::RdmaMemoryRegion>{remoteMr}, localOffsets,
                         remoteOffsets, sizes, meta, 77, false /* isRead */, -1, 0, 1, false);

  Require(ret.Failed(), "oversized merged WR must fail before ibv_post_send when chunking is off");
  Require(ret.code == StatusCode::ERR_INVALID_ARGS, "unexpected status for oversized WR");
  Require(ret.message.find("max_msg_sz") != std::string::npos,
          "oversized WR error should mention max_msg_sz");
}

void RequireSgeSegmentCoverage(const std::vector<ChunkedSgeSegment>& segments,
                               const std::vector<ibv_sge>& sges, uint64_t total) {
  uint64_t sgeTotal = 0;
  for (const ibv_sge& sge : sges) sgeTotal += sge.length;
  Require(sgeTotal == total, "test SGE stream total length mismatch");

  uint64_t expectedOffset = 0;
  uint64_t totalLength = 0;
  uint64_t sgeStreamOffset = 0;
  size_t sgeIndex = 0;
  for (const ChunkedSgeSegment& segment : segments) {
    Require(segment.length > 0, "SGE chunk segment length must be non-zero");
    Require(segment.remoteOffset == expectedOffset, "SGE chunk segments must be contiguous");
    while (sgeIndex < sges.size() &&
           segment.remoteOffset >= sgeStreamOffset + sges[sgeIndex].length) {
      sgeStreamOffset += sges[sgeIndex].length;
      ++sgeIndex;
    }
    Require(sgeIndex < sges.size(), "SGE chunk segment offset exceeds SGE stream");

    const ibv_sge& sge = sges[sgeIndex];
    const uint64_t sgeOffset = segment.remoteOffset - sgeStreamOffset;
    Require(sgeOffset + segment.length <= sge.length,
            "SGE chunk segment must not cross an SGE boundary");
    Require(segment.localAddr == sge.addr + sgeOffset,
            "SGE chunk segment local address must match stream offset inside source SGE");

    expectedOffset += segment.length;
    totalLength += segment.length;
  }
  Require(totalLength == total, "SGE chunk segment total length mismatch");
}

std::vector<ibv_sge> MakeFourGiBTwoSgeStream() {
  constexpr uint64_t kMiB = 1024ull * 1024ull;
  constexpr uint64_t kPage = 2ull * kMiB;
  constexpr uint64_t kFirstLen = 2047ull * kPage;
  return {
      ibv_sge{.addr = 0x1000000000ull, .length = static_cast<uint32_t>(kFirstLen), .lkey = 1},
      ibv_sge{.addr = 0x2000000000ull, .length = static_cast<uint32_t>(kPage), .lkey = 1},
  };
}

void CaseSgeStreamChunkingCoversAndRespectsLimits() {
  constexpr uint64_t kMiB = 1024ull * 1024ull;
  constexpr uint64_t kTotal = 0x100000000ull;
  constexpr uint64_t kMaxMessageBytes = 0x80000000ull;
  std::vector<ibv_sge> sges = MakeFourGiBTwoSgeStream();

  std::vector<ChunkedSgeSegment> segments;
  PlanSgeStreamChunks(segments, sges, kTotal, 64 * 1024, 64, kMaxMessageBytes);

  RequireSgeSegmentCoverage(segments, sges, kTotal);
  Require(segments.size() >= 64 && segments.size() <= 65,
          "4GiB repro should stay near 64 target chunks, allowing one SGE-boundary split");
  uint32_t maxLen = 0;
  for (const ChunkedSgeSegment& segment : segments) {
    Require(segment.length <= kMaxMessageBytes, "segment exceeds max_msg_sz");
    maxLen = std::max(maxLen, segment.length);
  }
  Require(maxLen == 64ull * kMiB, "target chunk geometry should remain 64MiB");
}

void CaseSgeStreamChunkingNeverCrossesSgeBoundary() {
  std::vector<ibv_sge> sges = {
      ibv_sge{.addr = 0x1000000000ull, .length = 30 * 4096, .lkey = 1},
      ibv_sge{.addr = 0x2000000000ull, .length = 70 * 4096, .lkey = 1},
  };

  std::vector<ChunkedSgeSegment> segments;
  PlanSgeStreamChunks(segments, sges, 100 * 4096, 60 * 4096, 2, 1024 * 4096);

  RequireSgeSegmentCoverage(segments, sges, 100 * 4096);
  Require(segments.size() == 3, "target chunk crossing an SGE boundary should split at boundary");
  for (const ChunkedSgeSegment& segment : segments) {
    bool insideAnySge = false;
    for (const ibv_sge& sge : sges) {
      const uint64_t sgeBegin = sge.addr;
      const uint64_t sgeEnd = sge.addr + sge.length;
      const uint64_t segBegin = segment.localAddr;
      const uint64_t segEnd = segment.localAddr + segment.length;
      if (segBegin >= sgeBegin && segEnd <= sgeEnd) {
        insideAnySge = true;
        break;
      }
    }
    Require(insideAnySge, "chunk planner must not emit a segment crossing SGE boundaries");
  }
}

void CaseChunkingExpandsMultiSgeWrBeforePost() {
  constexpr size_t kMiB = 1024ull * 1024ull;
  constexpr size_t kPage = 2 * kMiB;
  constexpr size_t kFirstLen = 2047 * kPage;
  constexpr size_t kTotal = kFirstLen + kPage;

  EpPair ep{};
  ep.local.handle.maxSge = 2;
  ep.local.maxMsgSize = 0x80000000ull;
  ep.sqDepth = std::make_shared<std::atomic<int>>(0);
  ep.maxSqDepth = 0;
  ep.degraded = std::make_shared<std::atomic<bool>>(false);
  EpPairVec eps{ep};

  mori::application::RdmaMemoryRegion localMr{
      .addr = 0x1000000000ull,
      .lkey = 1,
      .rkey = 0,
      .length = kTotal + (8ull * kMiB),
  };
  mori::application::RdmaMemoryRegion remoteMr{
      .addr = 0x2000000000ull,
      .lkey = 0,
      .rkey = 2,
      .length = kTotal,
  };
  SizeVec localOffsets{0, 8ull * kMiB};
  SizeVec remoteOffsets{0, kFirstLen};
  SizeVec sizes{kFirstLen, kPage};

  TransferStatus status;
  auto meta = std::make_shared<CqCallbackMeta>(&status, 88, static_cast<int>(sizes.size()));
  RdmaOpRet ret = RdmaBatchReadWrite(eps, std::vector<mori::application::RdmaMemoryRegion>{localMr},
                                     std::vector<mori::application::RdmaMemoryRegion>{remoteMr},
                                     localOffsets, remoteOffsets, sizes, meta, 88,
                                     false /* isRead */, -1, 64 * 1024, 64, true);

  Require(ret.Failed(), "zero SQ capacity should reject after chunk expansion");
  Require(ret.message.find("requested=65") != std::string::npos,
          "4GiB multi-SGE repro should expand to 65 WRs before posting; got: " + ret.message);
  Require(meta->totalBatchSize == 65, "chunked completion accounting should use expanded WR count");
}

void CaseRdmaEndpointCarriesLocalMaxMsgSize() {
  if (!RdmaBackend::HasActiveDevices()) {
    throw TestSkip("requires at least one active RDMA device");
  }

  auto ctx =
      std::make_unique<mori::application::RdmaContext>(mori::application::RdmaBackendType::IBVerbs);
  RdmaBackendConfig cfg{};
  RdmaManager mgr(cfg, ctx.get());
  (void)ctx.release();

  if (mgr.NumAvailDevices() == 0) throw TestSkip("requires at least one active RDMA device");
  mori::application::RdmaEndpoint endpoint = mgr.CreateEndpoint(0);
  const ibv_port_attr* portAttr =
      mgr.GetRdmaDeviceContext(0)->GetRdmaDevice()->GetPortAttr(endpoint.handle.portId);

  Require(portAttr != nullptr, "port attr must be available");
  Require(portAttr->max_msg_sz > 0, "port max_msg_sz must be non-zero");
  Require(endpoint.maxMsgSize == portAttr->max_msg_sz,
          "endpoint maxMsgSize should match local device max_msg_sz");
}

void CaseBuildDesiredQpCounts() {
  {
    auto counts = BuildDesiredQpCounts(4, 3);
    Require(counts.size() == 3, "counts size mismatch");
    Require(counts[0] == 2 && counts[1] == 1 && counts[2] == 1,
            "4 QPs over 3 ranks should distribute as 2/1/1");
  }
  {
    auto counts = BuildDesiredQpCounts(8, 1);
    Require(counts.size() == 1 && counts[0] == 8, "single-rank distribution mismatch");
  }
  {
    auto counts = BuildDesiredQpCounts(2, 4);
    Require(counts.size() == 4, "counts size mismatch for sparse distribution");
    Require(counts[0] == 1 && counts[1] == 1 && counts[2] == 0 && counts[3] == 0,
            "2 QPs over 4 ranks should distribute as 1/1/0/0");
  }
  {
    auto counts = BuildDesiredQpCounts(0, 4);
    int total = 0;
    for (int v : counts) total += v;
    Require(total == 0, "zero-QP distribution should sum to zero");
  }
}

void CaseInterleaveEndpointsByLocalDevice() {
  EpPairVec eps;
  auto add = [&](int ldevId) {
    EpPair ep{};
    ep.ldevId = ldevId;
    eps.push_back(ep);
  };
  add(0);
  add(0);
  add(1);
  add(1);
  add(2);

  {
    auto interleaved = InterleaveEndpointsByLocalDevice(eps, {0, 1, 2}, {2, 1, 1});
    Require(interleaved.size() == 4, "interleaved endpoint count mismatch");
    Require(interleaved[0].ldevId == 0 && interleaved[1].ldevId == 1 &&
                interleaved[2].ldevId == 2 && interleaved[3].ldevId == 0,
            "unexpected interleave order for 0/1/2 buckets");
  }
  {
    auto interleaved = InterleaveEndpointsByLocalDevice(eps, {1, 0}, {1, 2});
    Require(interleaved.size() == 3, "rank-limited interleave endpoint count mismatch");
    Require(interleaved[0].ldevId == 1 && interleaved[1].ldevId == 0 && interleaved[2].ldevId == 0,
            "unexpected interleave order for reordered buckets");
  }
}

void CaseUsesInlineOnly() {
  RdmaBackendConfig cfg{};
  Require(!UsesInlineOnly(cfg), "default config should keep executor-compatible path");

  cfg.enableTransferChunking = true;
  Require(!UsesInlineOnly(cfg), "single-NIC chunking should keep executor-compatible path");

  cfg.enableTransferChunking = false;
  cfg.numNicsPerTransfer = 2;
  Require(UsesInlineOnly(cfg), "multi-NIC should force inline-only path");
}

void CaseValidateRdmaTransferConfig() {
  {
    RdmaBackendConfig cfg{};
    ValidateRdmaTransferConfig(cfg);
  }
  {
    RdmaBackendConfig cfg{};
    cfg.maxChunksPerTransfer = 0;
    bool threw = false;
    try {
      ValidateRdmaTransferConfig(cfg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "maxChunksPerTransfer<1 should be rejected");
  }
  {
    RdmaBackendConfig cfg{};
    cfg.numNicsPerTransfer = 0;
    bool threw = false;
    try {
      ValidateRdmaTransferConfig(cfg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "numNicsPerTransfer<1 should be rejected");
  }
  {
    RdmaBackendConfig cfg{};
    cfg.enableTransferChunking = true;
    cfg.chunkBytes = 1024;
    bool threw = false;
    try {
      ValidateRdmaTransferConfig(cfg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "chunkBytes<4096 should be rejected when chunking is enabled");
  }
  {
    RdmaBackendConfig cfg{};
    cfg.enableTransferChunking = true;
    cfg.chunkBytes = 4096;
    cfg.maxChunksPerTransfer = 1;
    cfg.numNicsPerTransfer = 1;
    ValidateRdmaTransferConfig(cfg);
  }
}

void CaseRdmaNotificationRejectsZeroNotifPerQp() {
  if (!RdmaBackend::HasActiveDevices()) {
    throw TestSkip("requires at least one active RDMA device");
  }

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("rdma_invalid_notif_per_qp", cfg);

  RdmaBackendConfig rdmaCfg{};
  rdmaCfg.enableNotification = true;
  rdmaCfg.notifPerQp = 0;

  bool threw = false;
  try {
    engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  } catch (const std::runtime_error& e) {
    threw = true;
    Require(std::string(e.what()).find("notifPerQp") != std::string::npos,
            "zero notifPerQp failure should mention notifPerQp");
  }
  Require(threw, "notification-enabled RDMA backend should reject notifPerQp == 0");
}

void CaseRdmaBackendHasActiveDevicesReturnsFalseWhenNoDevice() {
  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  Require(!RdmaBackend::HasActiveDevices(),
          "RdmaBackend::HasActiveDevices() should return false when MORI_RDMA_DEVICES filters "
          "out all devices");
}

void CaseRdmaManagerThrowsWhenNoActiveDevices() {
  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  auto ctx =
      std::make_unique<mori::application::RdmaContext>(mori::application::RdmaBackendType::IBVerbs);
  RdmaBackendConfig cfg{};

  bool threw = false;
  try {
    RdmaManager mgr(cfg, ctx.get());
    (void)ctx.release();
    (void)mgr;
  } catch (const std::runtime_error&) {
    threw = true;
  }

  Require(threw, "RdmaManager ctor must throw when no active RDMA device is available");
}

void CaseCreateBackendRdmaThrowsByDefaultWhenNoRdmaDevice() {
  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "1");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_default_no_rdma_fallback", cfg);

  RdmaBackendConfig rdmaCfg{};
  bool threw = false;
  std::string what;
  try {
    engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  } catch (const std::runtime_error& e) {
    threw = true;
    what = e.what();
  }

  Require(threw,
          "CreateBackend(RDMA) must throw when no RDMA device is available and fallback is not "
          "explicitly enabled");
  Require(what.find("MORI_DISABLE_AUTO_XGMI=0") != std::string::npos,
          "no-RDMA error should mention MORI_DISABLE_AUTO_XGMI=0; got: " + what);
}

void CaseCreateBackendRdmaFallsBackToXgmiWhenOptedIn() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "0");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_rdma_fallback_to_xgmi", cfg);

  RdmaBackendConfig rdmaCfg{};
  engine.CreateBackend(BackendType::RDMA, rdmaCfg);

  EngineDesc desc = engine.GetEngineDesc();
  Require(desc.port == internal::kXgmiOnlyFallbackPlaceholderPort,
          "XGMI-only fallback should set engine_desc.port to sentinel; got " +
              std::to_string(desc.port));

  engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  desc = engine.GetEngineDesc();
  Require(desc.port == internal::kXgmiOnlyFallbackPlaceholderPort,
          "repeated fallback should keep engine_desc.port at sentinel; got " +
              std::to_string(desc.port));
}

void CaseCreateBackendRdmaThrowsWhenOptedInButNoXgmi() {
  if (GetGpuCount() != 0) {
    throw TestSkip("requires a no-GPU host to deterministically exercise no-XGMI fallback failure");
  }

  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "0");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_no_rdma_no_xgmi", cfg);

  RdmaBackendConfig rdmaCfg{};
  bool threw = false;
  std::string what;
  try {
    engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  } catch (const std::runtime_error& e) {
    threw = true;
    what = e.what();
  }

  Require(threw, "CreateBackend(RDMA) must throw when neither RDMA nor XGMI is usable");
  Require(what.find("XGMI") != std::string::npos || what.find("GPU P2P") != std::string::npos,
          "no-XGMI error should mention XGMI/GPU P2P; got: " + what);
}

void CaseExplicitXgmiThenRdmaWithoutOptInStillThrows() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "1");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_explicit_xgmi_then_rdma_no_optin", cfg);

  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  RdmaBackendConfig rdmaCfg{};
  bool threw = false;
  std::string what;
  try {
    engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  } catch (const std::runtime_error& e) {
    threw = true;
    what = e.what();
  }

  Require(threw, "explicit XGMI must not bypass the RDMA fallback env gate");
  Require(what.find("MORI_DISABLE_AUTO_XGMI=0") != std::string::npos,
          "env-gate error should remain actionable; got: " + what);
}

void CaseExplicitXgmiThenRdmaWithOptInRefreshesPort() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "0");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_explicit_xgmi_then_rdma_optin", cfg);

  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  RdmaBackendConfig rdmaCfg{};
  engine.CreateBackend(BackendType::RDMA, rdmaCfg);

  EngineDesc desc = engine.GetEngineDesc();
  Require(desc.port == internal::kXgmiOnlyFallbackPlaceholderPort,
          "opted-in RDMA fallback should refresh desc.port to sentinel after explicit XGMI; got " +
              std::to_string(desc.port));
}

void CaseRdmaBackendRefusesSentinelPortConfig() {
  if (!RdmaBackend::HasActiveDevices()) {
    throw TestSkip("requires at least one active RDMA device");
  }

  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "1");
  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = internal::kXgmiOnlyFallbackPlaceholderPort;
  IOEngine engine("test_rdma_sentinel_port_refused", cfg);

  RdmaBackendConfig rdmaCfg{};
  bool threw = false;
  std::string what;
  try {
    engine.CreateBackend(BackendType::RDMA, rdmaCfg);
  } catch (const std::runtime_error& e) {
    threw = true;
    what = e.what();
  }

  Require(threw, "real RDMA backend must refuse the XGMI-only sentinel port");
  Require(what.find("sentinel") != std::string::npos || what.find("reserved") != std::string::npos,
          "sentinel port error should explain that the port is reserved; got: " + what);
}

void CaseSelectBackendReturnsNullForCrossNodeUnderXgmiOnly() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar noRdma("MORI_RDMA_DEVICES", kNoRdmaDeviceFilter);
  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "0");

  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_xgmi_only_cross_node", cfg);

  RdmaBackendConfig rdmaCfg{};
  engine.CreateBackend(BackendType::RDMA, rdmaCfg);

  EngineDesc fakeRemote{};
  fakeRemote.key = "fake_cross_node_remote";
  fakeRemote.nodeId = "different-node";
  fakeRemote.hostname = "different-host";
  fakeRemote.host = "127.0.0.1";
  fakeRemote.port = internal::kXgmiOnlyFallbackPlaceholderPort;
  fakeRemote.pid = 0;
  engine.RegisterRemoteEngine(fakeRemote);

  auto local = RegisterGpuMemory(&engine, 4096, 0);
  MemoryDesc remote{};
  remote.engineKey = fakeRemote.key;
  remote.id = 999;
  remote.deviceId = 0;
  remote.deviceBusId = local.desc.deviceBusId;
  remote.data = local.desc.data;
  remote.size = local.desc.size;
  remote.loc = MemoryLocationType::GPU;

  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  engine.Write(local.desc, 0, remote, 0, 16, &status, uid);

  Require(status.Code() == StatusCode::ERR_BAD_STATE,
          "cross-node transfer under XGMI-only fallback should return ERR_BAD_STATE; got " +
              std::to_string(status.CodeUint32()) + ", msg='" + status.Message() + "'");
  Require(status.Message().find("No backend can handle") != std::string::npos,
          "cross-node transfer under XGMI-only fallback should be rejected by route layer; got: " +
              status.Message());
}

void CaseRdmaBackendCanHandleRejectsSentinelPortRemote() {
  if (!RdmaBackend::HasActiveDevices()) {
    throw TestSkip("requires at least one active RDMA device");
  }

  ScopedEnvVar gate("MORI_DISABLE_AUTO_XGMI", "1");
  IOEngineConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("test_rdma_rejects_sentinel_remote", cfg);

  RdmaBackendConfig rdmaCfg{};
  engine.CreateBackend(BackendType::RDMA, rdmaCfg);

  EngineDesc fakeRemote{};
  fakeRemote.key = "remote_xgmi_only";
  fakeRemote.nodeId = "remote-node";
  fakeRemote.hostname = "remote-host";
  fakeRemote.host = "10.255.255.255";
  fakeRemote.port = internal::kXgmiOnlyFallbackPlaceholderPort;
  fakeRemote.pid = 0;
  engine.RegisterRemoteEngine(fakeRemote);

  int localValue = 0;
  int remoteValue = 0;
  MemoryDesc local{};
  local.engineKey = engine.GetEngineDesc().key;
  local.id = 1;
  local.deviceId = -1;
  local.data = reinterpret_cast<uintptr_t>(&localValue);
  local.size = sizeof(localValue);
  local.loc = MemoryLocationType::CPU;

  MemoryDesc remote{};
  remote.engineKey = fakeRemote.key;
  remote.id = 2;
  remote.deviceId = -1;
  remote.data = reinterpret_cast<uintptr_t>(&remoteValue);
  remote.size = sizeof(remoteValue);
  remote.loc = MemoryLocationType::CPU;

  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  engine.Write(local, 0, remote, 0, sizeof(localValue), &status, uid);

  Require(status.Code() == StatusCode::ERR_BAD_STATE,
          "RDMA backend must reject sentinel-port remote before Connect; got " +
              std::to_string(status.CodeUint32()) + ", msg='" + status.Message() + "'");
  Require(status.Message().find("No backend can handle") != std::string::npos,
          "sentinel-port remote should be rejected by route layer; got: " + status.Message());
}

void CaseRdmaTransferBasic() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");
  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_basic", true);
  auto src = RegisterGpuMemory(pair.initiator.get(), 1024 * 1024, 0);
  auto dst = RegisterGpuMemory(pair.target.get(), 1024 * 1024, 0);

  TransferStatus initStatus;
  TransferUniqueId uid = pair.initiator->AllocateTransferUniqueId();
  pair.initiator->Read(src.desc, 0, dst.desc, 0, 1024 * 1024, &initStatus, uid);

  std::string err;
  Require(WaitTransferDone(&initStatus, 3000, &err), "rdma initiator status timeout: " + err);
  Require(initStatus.Succeeded(),
          "rdma initiator status failed: code=" + std::to_string(initStatus.CodeUint32()) +
              ", msg='" + initStatus.Message() + "'");

  TransferStatus inbound;
  Require(WaitInboundStatusWithTimeout(pair.target.get(), pair.initiator->GetEngineDesc().key, uid,
                                       3000, &inbound, &err),
          "rdma inbound status timeout: " + err);
  Require(inbound.Succeeded(),
          "rdma inbound status failed: code=" + std::to_string(inbound.CodeUint32()) + ", msg='" +
              inbound.Message() + "'");
}

// A connection can ask for a shorter timeout than the control plane's, as the notice of cut
// connections does, so that an unreachable peer does not hold its sender for seconds. One
// that does not ask keeps the control plane's.
void CaseCpConnectTakesAShorterTimeout() {
  using mori::application::TCPContext;
  constexpr int kCapMs = 500;
  TCPContext listener("127.0.0.1", 0);
  listener.Listen();
  TCPContext client("127.0.0.1", 0);
  auto sendTimeoutMs = [](int fd) {
    timeval tv{};
    socklen_t len = sizeof(tv);
    Require(getsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, &len) == 0, "getsockopt(SO_SNDTIMEO)");
    return static_cast<long>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
  };
  auto plain = client.Connect("127.0.0.1", listener.GetPort());
  auto capped = client.Connect("127.0.0.1", listener.GetPort(), kCapMs);
  const long plainMs = sendTimeoutMs(plain.fd);
  const long cappedMs = sendTimeoutMs(capped.fd);
  // 0 is no timeout at all (MORI_IO_CP_TIMEOUT_MS=0); the cap still applies then.
  const long expectedMs = (plainMs == 0 || plainMs > kCapMs) ? kCapMs : plainMs;
  Require(std::labs(cappedMs - expectedMs) <= 10,
          "a capped connection has a timeout of " + std::to_string(cappedMs) + " ms, expected " +
              std::to_string(expectedMs) + " (uncapped: " + std::to_string(plainMs) + ")");
  Require(plainMs == 0 || plainMs >= cappedMs, "the cap must not lengthen a timeout");
  client.CloseEndpoint(plain);
  client.CloseEndpoint(capped);
}

// Which registrations of a key reset its connections: another incarnation does, even with
// the same address and pid (a peer restarted in place); the same incarnation under another
// port does not (a description taken before the peer bound its port). Deregistering with the
// description of an incarnation registered over since is ignored.
void CaseEngineRegistrationFollowsTheIncarnation() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");
  ConnectedEnginePair pair = CreateConnectedRdmaPair("reg_incarnation", true);
  IOEngine& initiator = *pair.initiator;
  constexpr size_t kSize = 64 * 1024;
  auto src = RegisterGpuMemory(&initiator, kSize, 0);
  auto dst = RegisterGpuMemory(pair.target.get(), kSize, 0);
  const EngineDesc first = pair.target->GetEngineDesc();
  Require(first.incarnation != 0, "an engine must draw an incarnation");
  Require(first.incarnation != initiator.GetEngineDesc().incarnation,
          "two engines must not share an incarnation");

  auto write = [&](IOEngineSession& sess, const std::string& what) {
    TransferStatus status;
    sess.Write(0, 0, kSize, &status, initiator.AllocateTransferUniqueId());
    std::string err;
    Require(WaitTransferDone(&status, 5000, &err), what + ": " + err);
    Require(status.Succeeded(), what + ": code=" + std::to_string(status.CodeUint32()) + ", msg='" +
                                    status.Message() + "'");
  };

  std::optional<IOEngineSession> sess = initiator.CreateSession(src.desc, dst.desc);
  Require(sess.has_value(), "no session");
  write(*sess, "first write");

  EngineDesc unbound = first;
  unbound.port = 0;
  initiator.RegisterRemoteEngine(unbound);
  initiator.RegisterRemoteEngine(first);
  Require(sess->Alive(), "registering the engine under another port must keep its connections");
  write(*sess, "write after registering another port");

  EngineDesc restarted = first;
  restarted.incarnation = first.incarnation + 1;
  initiator.RegisterRemoteEngine(restarted);
  Require(!sess->Alive(), "registering another incarnation over the engine must reset it");

  std::optional<IOEngineSession> next = initiator.CreateSession(src.desc, dst.desc);
  Require(next.has_value(), "no session after the reset");
  write(*next, "write after the reset");
  initiator.DeregisterRemoteEngine(first);
  Require(next->Alive(), "deregistering a replaced incarnation must leave its replacement");
  write(*next, "write after the late deregistration");

  initiator.DeregisterRemoteEngine(restarted);
  Require(!next->Alive(), "deregistering the registered incarnation must reset it");
}

// An RdmaBackend used without an IOEngine, so a test can count the QPs it holds.
struct DirectRdmaBackend {
  std::unique_ptr<RdmaBackend> backend;
  EngineDesc desc;
};

DirectRdmaBackend MakeDirectRdmaBackend(const std::string& key) {
  IOEngineConfig engCfg;
  engCfg.host = "127.0.0.1";
  engCfg.port = 0;
  RdmaBackendConfig cfg{};
  cfg.enableNotification = true;
  DirectRdmaBackend b;
  b.backend = std::make_unique<RdmaBackend>(key, engCfg, cfg);
  b.desc.key = key;
  b.desc.host = engCfg.host;
  b.desc.port = b.backend->GetListenPort().value();
  return b;
}

MemoryDesc RegisterOnBackend(DirectRdmaBackend& b, const RegisteredGpuMem& mem, size_t size,
                             MemoryUniqueId id = 1) {
  MemoryDesc desc;
  desc.engineKey = b.desc.key;
  desc.id = id;  // Each engine numbers its memory from the same start.
  desc.deviceId = 0;
  desc.data = reinterpret_cast<uintptr_t>(mem.ptr);
  desc.size = size;
  desc.loc = MemoryLocationType::GPU;
  b.backend->RegisterMemory(desc);
  return desc;
}

RegisteredGpuMem AllocGpu(size_t size, uint8_t fill) {
  RegisteredGpuMem m;
  HIP_RUNTIME_CHECK(hipSetDevice(0));
  HIP_RUNTIME_CHECK(hipMalloc(&m.ptr, size));
  HIP_RUNTIME_CHECK(hipMemset(m.ptr, fill, size));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  return m;
}

bool GpuBufferIs(const RegisteredGpuMem& m, size_t size, uint8_t value) {
  std::vector<uint8_t> host(size);
  HIP_RUNTIME_CHECK(hipMemcpy(host.data(), m.ptr, size, hipMemcpyDeviceToHost));
  return std::all_of(host.begin(), host.end(), [value](uint8_t b) { return b == value; });
}

void WriteAndWait(BackendSession* sess, size_t size, TransferUniqueId id, const std::string& what) {
  TransferStatus status;
  sess->Write(0, 0, size, &status, id);
  WaitOrAbort(&status, 5000, what);
  Require(status.Succeeded(), what + " failed: code=" + std::to_string(status.CodeUint32()) +
                                  ", msg='" + status.Message() + "'");
}

bool WaitForQps(const DirectRdmaBackend& b, size_t expected) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (b.backend->NumQps() != expected) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

// Deregistering a remote engine tears down its QPs: a session still held to it is dead and
// fails at once, the QPs keep their numbers through the release delay and are destroyed
// after it, and registering the engine again builds new ones. Without the teardown the QPs
// stay up and pile up with every cycle.
void CaseRdmaDeregisterFreesQpsAndRebuilds() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  constexpr int kQps = 2;
  ScopedEnvVar qps("MORI_IO_QP_PER_TRANSFER", std::to_string(kQps).c_str());
  ScopedEnvVar delay("MORI_IO_FENCE_RELEASE_DELAY_MS", "200");
  constexpr size_t kSize = 64 * 1024;

  DirectRdmaBackend a = MakeDirectRdmaBackend("dereg_initiator");
  DirectRdmaBackend b = MakeDirectRdmaBackend("dereg_target");
  a.backend->RegisterRemoteEngine(b.desc);
  b.backend->RegisterRemoteEngine(a.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xA1);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize);
  MemoryDesc dstDesc = RegisterOnBackend(b, dst, kSize);

  std::unique_ptr<BackendSession> held(a.backend->CreateSession(srcDesc, dstDesc));
  WriteAndWait(held.get(), kSize, 1, "first write");
  Require(a.backend->NumQps() == kQps,
          "expected " + std::to_string(kQps) + " QPs, have " + std::to_string(a.backend->NumQps()));

  a.backend->DeregisterRemoteEngine(b.desc);
  Require(!held->Alive(), "a session to a deregistered engine must report dead");
  TransferStatus status;
  held->Write(0, 0, kSize, &status, 2);
  WaitOrAbort(&status, 1000, "a write on a deregistered engine's session");
  Require(status.Failed(), "a write on a deregistered engine's session must fail, got code=" +
                               std::to_string(status.CodeUint32()));
  Require(WaitForQps(a, 0),
          std::to_string(a.backend->NumQps()) + " QP(s) left after the release delay");
  held.reset();

  for (int cycle = 0; cycle < 4; ++cycle) {
    const std::string at = "cycle " + std::to_string(cycle) + ": ";
    a.backend->RegisterRemoteEngine(b.desc);
    std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, dstDesc));
    Require(sess->Alive(), at + "a session built after registering again must be alive");
    WriteAndWait(sess.get(), kSize, 10 + cycle, at + "write after the rebuild");
    Require(a.backend->NumQps() == kQps, at + "expected " + std::to_string(kQps) + " QPs, have " +
                                             std::to_string(a.backend->NumQps()));
    sess.reset();
    a.backend->DeregisterRemoteEngine(b.desc);
    // The peer may still use its ends, so the numbers stay taken through the delay.
    Require(a.backend->NumQps() == kQps, at + "QPs were destroyed before the release delay");
    Require(WaitForQps(a, 0), at + std::to_string(a.backend->NumQps()) + " QP(s) left");
  }

  // The target was told which connections were cut, and holds its ends until it
  // deregisters the initiator in turn.
  Require(b.backend->NumQps() > 0, "the target should still hold its QPs");
  b.backend->DeregisterRemoteEngine(a.desc);
  Require(WaitForQps(b, 0), std::to_string(b.backend->NumQps()) +
                                " target QP(s) left after it deregistered the initiator");

  b.backend->DeregisterMemory(dstDesc);
  a.backend->DeregisterMemory(srcDesc);
}

// Deregistering an engine the application fenced does not lift the fence: the engine stays
// refused, and the QPs the fence cut stay until it is unfenced and the delay has passed.
void CaseRdmaDeregisterKeepsTheApplicationsFence() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  constexpr int kQps = 2;
  constexpr int kReleaseDelayMs = 200;
  ScopedEnvVar qps("MORI_IO_QP_PER_TRANSFER", std::to_string(kQps).c_str());
  ScopedEnvVar delay("MORI_IO_FENCE_RELEASE_DELAY_MS", std::to_string(kReleaseDelayMs).c_str());
  constexpr size_t kSize = 64 * 1024;

  DirectRdmaBackend a = MakeDirectRdmaBackend("fenced_dereg_writer");
  DirectRdmaBackend b = MakeDirectRdmaBackend("fenced_dereg_target");
  a.backend->RegisterRemoteEngine(b.desc);
  b.backend->RegisterRemoteEngine(a.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xB1);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize);
  MemoryDesc dstDesc = RegisterOnBackend(b, dst, kSize);
  {
    std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, dstDesc));
    WriteAndWait(sess.get(), kSize, 1, "write before the fence");
  }
  Require(b.backend->NumQps() == kQps, "expected " + std::to_string(kQps) + " target QPs");

  FenceResult fence = b.backend->FenceRemoteEngine(a.desc.key);
  Require(fence.Ok() && fence.endpointsFenced == kQps, "the fence must cut every QP");
  b.backend->DeregisterRemoteEngine(a.desc);
  std::this_thread::sleep_for(std::chrono::milliseconds(3 * kReleaseDelayMs));
  Require(b.backend->NumQps() == kQps, "deregistering must keep the QPs the fence cut");
  TransferStatus refused;
  a.backend->ReadWrite(srcDesc, 0, dstDesc, 0, kSize, &refused, 2, /*isRead=*/false);
  WaitOrAbort(&refused, 30000, "the write to the fenced engine");
  Require(refused.Failed(), "a fenced engine's writes must still be refused after deregistering");
  Require(b.backend->UnfenceRemoteEngine(a.desc.key), "deregistering must not lift the fence");
  Require(WaitForQps(b, 0), std::to_string(b.backend->NumQps()) +
                                " target QP(s) left after the unfence and the delay");

  a.backend->DeregisterRemoteEngine(b.desc);
  b.backend->DeregisterMemory(dstDesc);
  a.backend->DeregisterMemory(srcDesc);
}

// A peer replaced by a new engine under the same key, e.g. a restarted process, numbers
// its memory as the old one did. Once the old engine is deregistered and the new one
// registered, writes must reach the new engine's buffer: neither the old QPs nor the
// old engine's memory region may be reused for it. The old engine stays up, so a write
// misrouted to it succeeds and only the buffer contents tell.
void CaseRdmaDeregisterThenReplacedEngineGetsTheData() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  constexpr size_t kSize = 64 * 1024;

  DirectRdmaBackend a = MakeDirectRdmaBackend("replace_initiator");
  DirectRdmaBackend oldPeer = MakeDirectRdmaBackend("replace_target");
  a.backend->RegisterRemoteEngine(oldPeer.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xB2);
  RegisteredGpuMem oldDst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize);
  MemoryDesc oldDstDesc = RegisterOnBackend(oldPeer, oldDst, kSize);
  {
    std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, oldDstDesc));
    WriteAndWait(sess.get(), kSize, 1, "write to the old engine");
  }
  Require(GpuBufferIs(oldDst, kSize, 0xB2), "the old engine did not get the first write");
  HIP_RUNTIME_CHECK(hipMemset(oldDst.ptr, 0x00, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  DirectRdmaBackend newPeer = MakeDirectRdmaBackend("replace_target");
  RegisteredGpuMem newDst = AllocGpu(kSize, 0x00);
  MemoryDesc newDstDesc = RegisterOnBackend(newPeer, newDst, kSize);
  a.backend->DeregisterRemoteEngine(oldPeer.desc);
  a.backend->RegisterRemoteEngine(newPeer.desc);
  HIP_RUNTIME_CHECK(hipMemset(src.ptr, 0xC3, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  {
    std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, newDstDesc));
    WriteAndWait(sess.get(), kSize, 2, "write to the new engine");
  }
  Require(GpuBufferIs(oldDst, kSize, 0x00),
          "the write meant for the new engine landed in the old engine's buffer");
  Require(GpuBufferIs(newDst, kSize, 0xC3), "the new engine's buffer did not get the write");

  newPeer.backend->DeregisterMemory(newDstDesc);
  oldPeer.backend->DeregisterMemory(oldDstDesc);
  a.backend->DeregisterMemory(srcDesc);
}

// A verbs async event already acknowledged when the QP and CQ it is about are released is
// reported before they are destroyed. Reported after, it could match a new QP or CQ that took
// the old one's number or address, and fail transfers the NIC is running. Driven through the
// fence and unfence, which release QPs as a deregistration does, but without the
// deregistration's purge of queued failures, which waits for the event on its own.
void CaseRdmaReleaseWaitsOutAnAsyncEvent() {
#ifndef MORI_IO_FAULT_INJECTION
  throw TestSkip("requires a build with ENABLE_IO_FAULT_INJECTION");
#else
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  ScopedEnvVar qps("MORI_IO_QP_PER_TRANSFER", "1");
  ScopedEnvVar delay("MORI_IO_FENCE_RELEASE_DELAY_MS", "50");
  constexpr size_t kSize = 64 * 1024;
  constexpr auto kHold = std::chrono::milliseconds(300);
  // Destroyed after the backends, so their monitor threads are gone when the hook goes.
  struct ClearOnExit {
    ~ClearOnExit() {
      RdmaAsyncEventMonitor::testEventAcked = nullptr;
      FaultInjector::Instance().Disarm();
    }
  } clearOnExit;

  // The initiator's monitor holds the event between acknowledging and reporting it. Set
  // before the backends start their monitor threads, which read the hook unsynchronized.
  std::promise<void> acked;
  std::atomic<bool> fired{false}, reported{false};
  RdmaAsyncEventMonitor::testEventAcked = [&] {
    if (fired.exchange(true)) return;
    acked.set_value();
    std::this_thread::sleep_for(kHold);
    reported.store(true);
  };

  DirectRdmaBackend a = MakeDirectRdmaBackend("async_initiator");
  DirectRdmaBackend b = MakeDirectRdmaBackend("async_target");
  a.backend->RegisterRemoteEngine(b.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xA7);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize);
  MemoryDesc dstDesc = RegisterOnBackend(b, dst, kSize);
  std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, dstDesc));

  FaultInjector::Instance().Arm(ParseFaultRule("async_event:value=cq_err:op=write:count=1"));
  TransferStatus status;
  sess->Write(0, 0, kSize, &status, 1);
  const bool held =
      acked.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  FaultInjector::Instance().Disarm();
  if (!held) WaitOrAbort(&status, 10000, "the write the async event was injected on");
  Require(held, "the injected async event never reached the monitor");
  sess.reset();
  Require(a.backend->FenceRemoteEngine(b.desc.key).Ok(), "the fence must succeed");
  Require(a.backend->UnfenceRemoteEngine(b.desc.key), "the peer must have been fenced");
  WaitOrAbort(&status, 10000, "the write the async event was injected on");
  Require(WaitForQps(a, 0), std::to_string(a.backend->NumQps()) + " QP(s) left");
  Require(reported.load(),
          "the QP and CQ were destroyed before the async event about them was reported");

  HIP_RUNTIME_CHECK(hipMemset(dst.ptr, 0x00, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  sess.reset(a.backend->CreateSession(srcDesc, dstDesc));
  WriteAndWait(sess.get(), kSize, 2, "write after the release");
  Require(GpuBufferIs(dst, kSize, 0xA7), "the write after the release did not land");
  sess.reset();
  a.backend->DeregisterRemoteEngine(b.desc);
  b.backend->DeregisterMemory(dstDesc);
  a.backend->DeregisterMemory(srcDesc);
#endif
}

// A deregistered peer that is still up is told which of its connections were cut, so its
// next write rebuilds them instead of going out on a QP whose other end is gone and failing
// after the transport's retries.
void CaseRdmaDeregisteredLivePeerRebuildsAtOnce() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  ScopedEnvVar qps("MORI_IO_QP_PER_TRANSFER", "1");
  constexpr size_t kSize = 64 * 1024;
  // Time for the notice, one local TCP message, to reach the peer.
  constexpr auto kNotice = std::chrono::milliseconds(500);

  DirectRdmaBackend a = MakeDirectRdmaBackend("told_deregistering");
  DirectRdmaBackend b = MakeDirectRdmaBackend("told_peer");
  a.backend->RegisterRemoteEngine(b.desc);
  b.backend->RegisterRemoteEngine(a.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xC9);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(b, src, kSize);
  MemoryDesc dstDesc = RegisterOnBackend(a, dst, kSize);
  TransferStatus first;
  b.backend->ReadWrite(srcDesc, 0, dstDesc, 0, kSize, &first, 1, /*isRead=*/false);
  WaitOrAbort(&first, 5000, "the peer's first write");
  Require(first.Succeeded(), "the peer's first write failed: " + first.Message());

  // Registered again only once the notice has gone: it must reach the peer although the
  // control plane forgot the peer's address.
  a.backend->DeregisterRemoteEngine(b.desc);
  std::this_thread::sleep_for(kNotice);
  a.backend->RegisterRemoteEngine(b.desc);
  HIP_RUNTIME_CHECK(hipMemset(src.ptr, 0xDA, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  TransferStatus again;
  b.backend->ReadWrite(srcDesc, 0, dstDesc, 0, kSize, &again, 2, /*isRead=*/false);
  WaitOrAbort(&again, 60000, "the peer's write after being deregistered");
  Require(again.Succeeded(),
          "the peer's first write after being deregistered must rebuild the cut connection and "
          "succeed, got: " +
              again.Message());
  Require(GpuBufferIs(dst, kSize, 0xDA), "the write over the rebuilt connection did not land");

  b.backend->DeregisterRemoteEngine(a.desc);
  a.backend->DeregisterRemoteEngine(b.desc);
  a.backend->DeregisterMemory(dstDesc);
  b.backend->DeregisterMemory(srcDesc);
}

// A transfer a deregistration fails says the peer was deregistered. Worded as for a fence,
// it sends whoever debugs a peer restart looking for a fence nobody made.
void CaseRdmaDeregisterNamesItselfInTheStatus() {
#ifndef MORI_IO_FAULT_INJECTION
  throw TestSkip("requires a build with ENABLE_IO_FAULT_INJECTION");
#else
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  ScopedEnvVar qps("MORI_IO_QP_PER_TRANSFER", "1");
  constexpr size_t kSize = 64 * 1024;
  struct DisarmOnExit {
    ~DisarmOnExit() { FaultInjector::Instance().Disarm(); }
  } disarmOnExit;

  DirectRdmaBackend a = MakeDirectRdmaBackend("dereg_status_initiator");
  DirectRdmaBackend b = MakeDirectRdmaBackend("dereg_status_target");
  a.backend->RegisterRemoteEngine(b.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xE1);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize);
  MemoryDesc dstDesc = RegisterOnBackend(b, dst, kSize);
  std::unique_ptr<BackendSession> sess(a.backend->CreateSession(srcDesc, dstDesc));
  WriteAndWait(sess.get(), kSize, 1, "the first write");

  // Its completion never arrives, so the write is still in flight when the peer goes.
  FaultInjector::Instance().Arm(ParseFaultRule("cqe_drop:op=write:count=1"));
  TransferStatus status;
  sess->Write(0, 0, kSize, &status, 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  Require(status.InProgress(), "the write should wait for the completion that was dropped");
  a.backend->DeregisterRemoteEngine(b.desc);
  WaitOrAbort(&status, 5000, "the write the deregistration fails");
  Require(status.Failed(), "the deregistration must fail the write in flight");
  Require(status.Message().find("was deregistered") != std::string::npos &&
              status.Message().find("fenced") == std::string::npos,
          "the status must name the deregistration, got: " + status.Message());

  sess.reset();
  b.backend->DeregisterMemory(dstDesc);
  a.backend->DeregisterMemory(srcDesc);
#endif
}

// Deregistering a buffer keeps the session with another engine's buffer of the same number: a
// transfer may be using it.
void CaseRdmaDeregisterMemoryKeepsSessionsWithOtherEngines() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  if (!RdmaBackend::HasActiveDevices()) throw TestSkip("requires at least one active RDMA device");
  constexpr size_t kSize = 64 * 1024;

  DirectRdmaBackend a = MakeDirectRdmaBackend("same_number_initiator");
  DirectRdmaBackend b = MakeDirectRdmaBackend("same_number_target");
  a.backend->RegisterRemoteEngine(b.desc);
  b.backend->RegisterRemoteEngine(a.desc);
  RegisteredGpuMem src = AllocGpu(kSize, 0xF1);
  RegisteredGpuMem dst = AllocGpu(kSize, 0x00);
  RegisteredGpuMem other = AllocGpu(kSize, 0x00);
  MemoryDesc srcDesc = RegisterOnBackend(a, src, kSize, /*id=*/2);
  MemoryDesc dstDesc = RegisterOnBackend(b, dst, kSize, /*id=*/1);
  MemoryDesc otherDesc = RegisterOnBackend(a, other, kSize, /*id=*/1);

  TransferStatus status;
  a.backend->ReadWrite(srcDesc, 0, dstDesc, 0, kSize, &status, /*id=*/1, /*isRead=*/false);
  WaitOrAbort(&status, 5000, "the write");
  Require(status.Succeeded(), "the write failed: " + status.Message());
  a.backend->DeregisterMemory(otherDesc);
  Require(a.backend->NumCachedSessions() == 1, "the session with the other engine was dropped");

  b.backend->DeregisterMemory(dstDesc);
  a.backend->DeregisterMemory(srcDesc);
  Require(a.backend->NumCachedSessions() == 0, "the session outlived its own buffer");
}

// Subprocess of CaseXgmiTransferAfterDeregisterIsRefused. Writes 0x5A into the exporter's
// buffer through an XgmiBackend, deregisters the exporter, then sends 0xA5 through the same
// backend, as a transfer that chose it before the deregistration would. That one must be
// refused: made anew for the key, the peer's state would map the old memory again, and cache
// the mapping for an engine registered next under the key. Exit code 0 when refused.
int RunXgmiDeregisteredWriter(const char* descPath) {
  SetLogLevel("info");
  int fd = open(descPath, O_RDONLY);
  if (fd < 0) return 10;
  char buf[4096];
  ssize_t n = read(fd, buf, sizeof(buf));
  close(fd);
  if (n <= 0) return 10;
  MemoryDesc remote;
  msgpack::unpack(buf, static_cast<size_t>(n)).get().convert(remote);

  IOEngineConfig engCfg;
  engCfg.host = "127.0.0.1";
  engCfg.port = 0;
  XgmiBackend backend("xgmi_dereg_writer", engCfg, XgmiBackendConfig{});
  EngineDesc remoteEngine;
  remoteEngine.key = remote.engineKey;
  char hostname[HOST_NAME_MAX];
  gethostname(hostname, HOST_NAME_MAX);
  remoteEngine.hostname = hostname;
  remoteEngine.nodeId = mori::ResolveNodeId(remoteEngine.hostname);
  remoteEngine.host = "127.0.0.1";
  remoteEngine.port = 0;
  remoteEngine.pid = static_cast<int>(getppid());
  backend.RegisterRemoteEngine(remoteEngine);

  void* src = nullptr;
  HIP_RUNTIME_CHECK(hipSetDevice(0));
  HIP_RUNTIME_CHECK(hipMalloc(&src, remote.size));
  MemoryDesc local;
  local.engineKey = "xgmi_dereg_writer";
  local.id = 1;
  local.deviceId = 0;
  local.data = reinterpret_cast<uintptr_t>(src);
  local.size = remote.size;
  local.loc = MemoryLocationType::GPU;
  auto write = [&](uint8_t value, TransferUniqueId id, TransferStatus* status) {
    HIP_RUNTIME_CHECK(hipMemset(src, value, remote.size));
    HIP_RUNTIME_CHECK(hipDeviceSynchronize());
    backend.ReadWrite(local, 0, remote, 0, remote.size, status, id, /*isRead=*/false);
    std::string err;
    return WaitTransferDone(status, 5000, &err);
  };

  TransferStatus first;
  if (!write(0x5A, 1, &first) || !first.Succeeded()) {
    std::fprintf(stderr, "writer: the first write failed: %s\n", first.Message().c_str());
    return 1;
  }
  backend.DeregisterRemoteEngine(remoteEngine);
  TransferStatus late;
  if (!write(0xA5, 2, &late) || late.Code() != StatusCode::ERR_BAD_STATE) {
    std::fprintf(stderr, "writer: the write after the deregistration was not refused: code=%u %s\n",
                 late.CodeUint32(), late.Message().c_str());
    return 2;
  }
  HIP_RUNTIME_CHECK(hipFree(src));
  return 0;
}

void CaseXgmiTransferAfterDeregisterIsRefused() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");
  const std::string descPath = "/dev/shm/mori_test_xgmi_dereg_" + std::to_string(getpid());

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_dereg_exporter", cfg);
  engine.CreateBackend(BackendType::XGMI, XgmiBackendConfig{});
  constexpr size_t kSize = 1024 * 1024;
  auto mem = RegisterGpuMemory(&engine, kSize, 0);
  HIP_RUNTIME_CHECK(hipSetDevice(0));
  HIP_RUNTIME_CHECK(hipMemset(mem.ptr, 0x00, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  msgpack::sbuffer sbuf;
  msgpack::pack(sbuf, mem.desc);
  int fd = open(descPath.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
  Require(fd >= 0, "failed to create " + descPath);
  ssize_t written = write(fd, sbuf.data(), sbuf.size());
  close(fd);
  Require(written == static_cast<ssize_t>(sbuf.size()), "failed to write the descriptor");

  char selfExe[PATH_MAX];
  ssize_t len = readlink("/proc/self/exe", selfExe, sizeof(selfExe) - 1);
  Require(len > 0, "failed to read /proc/self/exe");
  selfExe[len] = '\0';
  const std::string cmd =
      std::string(selfExe) + " --xgmi-deregistered-writer " + descPath + " 2>&1";
  int rc = system(cmd.c_str());
  unlink(descPath.c_str());
  int exitCode = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
  Require(exitCode == 0, "writer subprocess failed with exit code " + std::to_string(exitCode));

  std::vector<uint8_t> host(kSize);
  HIP_RUNTIME_CHECK(hipMemcpy(host.data(), mem.ptr, kSize, hipMemcpyDeviceToHost));
  Require(std::all_of(host.begin(), host.end(), [](uint8_t b) { return b == 0x5A; }),
          "the buffer must hold the first write and only it");
}

// Memory is registered with the NIC at its first transfer. When the NIC refuses it, on the
// initiator or on the target, that transfer fails (with an exception, as whatever else stops
// a session from being built); neither process may go down with it, and both engines keep
// serving other memory.
void CaseRdmaRegistrationFailureFailsTheTransfer() {
  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_reg_failure", false);
  constexpr size_t kBytes = 64 * 1024;
  auto hostPages = [](int prot) {
    void* ptr = mmap(nullptr, kBytes, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Require(ptr != MAP_FAILED, "mmap failed");
    return std::unique_ptr<void, void (*)(void*)>(ptr, [](void* p) { munmap(p, kBytes); });
  };
  auto src = hostPages(PROT_READ | PROT_WRITE);
  auto dst = hostPages(PROT_READ | PROT_WRITE);
  auto unmappable = hostPages(PROT_NONE);  // no provider can pin it
  std::fill_n(static_cast<unsigned char*>(src.get()), kBytes, 0xCD);

  auto onInitiator = [&](void* ptr) {
    return pair.initiator->RegisterMemory(ptr, kBytes, -1, MemoryLocationType::CPU);
  };
  auto onTarget = [&](void* ptr) {
    return pair.target->RegisterMemory(ptr, kBytes, -1, MemoryLocationType::CPU);
  };
  MemoryDesc local = onInitiator(dst.get());
  MemoryDesc remote = onTarget(src.get());
  MemoryDesc badLocal = onInitiator(unmappable.get());
  MemoryDesc badRemote = onTarget(unmappable.get());

  auto read = [&](const MemoryDesc& to, const MemoryDesc& from) {
    TransferStatus status;
    pair.initiator->Read(to, 0, from, 0, kBytes, &status,
                         pair.initiator->AllocateTransferUniqueId());
    std::string err;
    if (!WaitTransferDone(&status, 3000, &err)) throw std::runtime_error(err);
    if (!status.Succeeded()) throw std::runtime_error(status.Message());
  };
  auto refused = [&](const MemoryDesc& to, const MemoryDesc& from) {
    try {
      read(to, from);
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };

  Require(refused(badLocal, remote), "a read into memory the NIC refused must fail");
  Require(refused(local, badRemote), "a read from memory the peer's NIC refused must fail");
  read(local, remote);
  const auto* got = static_cast<const unsigned char*>(dst.get());
  Require(std::all_of(got, got + kBytes, [](unsigned char b) { return b == 0xCD; }),
          "the payload did not arrive");
}

// Writes kXfer bytes from srcBase + offset to dstBase + offset over the dma-buf
// registration path and checks the payload landed at dstBase + offset, not at
// dstBase. Both bases point at allocations of at least allocSize bytes.
void CheckDmabufInteriorWrite(ConnectedEnginePair& pair, void* srcBase, void* dstBase,
                              size_t allocSize, size_t offset, size_t xfer) {
  void* srcInterior = static_cast<char*>(srcBase) + offset;
  void* dstInterior = static_cast<char*>(dstBase) + offset;

  // Base regions get a sentinel (0x11); the src sub-range gets the payload (0xCD),
  // the dst sub-range is cleared (0x00). If the MR wrongly resolves to the base,
  // the write lands at dstBase and the checks below catch it two ways: the dst
  // sub-range stays 0x00 (payload missing) and/or the dst base sentinel is clobbered.
  HIP_RUNTIME_CHECK(hipMemset(srcBase, 0x11, allocSize));
  HIP_RUNTIME_CHECK(hipMemset(dstBase, 0x11, allocSize));
  HIP_RUNTIME_CHECK(hipMemset(srcInterior, 0xCD, xfer));
  HIP_RUNTIME_CHECK(hipMemset(dstInterior, 0x00, xfer));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  MemoryDesc srcDesc =
      pair.initiator->RegisterMemory(srcInterior, xfer, 0, MemoryLocationType::GPU);
  MemoryDesc dstDesc = pair.target->RegisterMemory(dstInterior, xfer, 0, MemoryLocationType::GPU);

  TransferStatus status;
  TransferUniqueId uid = pair.initiator->AllocateTransferUniqueId();
  pair.initiator->Write(srcDesc, 0, dstDesc, 0, xfer, &status, uid);

  std::string err;
  Require(WaitTransferDone(&status, 5000, &err), "dmabuf interior transfer timeout: " + err);
  Require(status.Succeeded(),
          "dmabuf interior transfer failed: code=" + std::to_string(status.CodeUint32()) +
              ", msg='" + status.Message() + "'");

  std::vector<uint8_t> host(xfer);
  HIP_RUNTIME_CHECK(hipMemcpy(host.data(), dstInterior, xfer, hipMemcpyDeviceToHost));
  size_t badAt = xfer;
  for (size_t i = 0; i < xfer; ++i) {
    if (host[i] != 0xCD) {
      badAt = i;
      break;
    }
  }
  Require(badAt == xfer,
          "dma-buf interior-range transfer wrote wrong data at byte " + std::to_string(badAt) +
              " (a zero dma-buf offset lands the write at the allocation base, not base+offset)");

  std::vector<uint8_t> hostBase(xfer);
  HIP_RUNTIME_CHECK(hipMemcpy(hostBase.data(), dstBase, xfer, hipMemcpyDeviceToHost));
  size_t clobberAt = xfer;
  for (size_t i = 0; i < xfer; ++i) {
    if (hostBase[i] != 0x11) {
      clobberAt = i;
      break;
    }
  }
  Require(clobberAt == xfer,
          "dma-buf interior-range transfer clobbered the allocation base at byte " +
              std::to_string(clobberAt) + " (indicates the MR resolved to offset 0)");

  pair.initiator->DeregisterMemory(srcDesc);
  pair.target->DeregisterMemory(dstDesc);
}

void CaseRdmaDmabufInteriorRangeTransfer() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  // Force the dma-buf registration path (RegisterRdmaMemoryRegionAuto), which this
  // fix touches. The regression: TryExportDmabufFd exports a dma-buf fd for the
  // whole *backing* allocation, so registering an interior sub-range with offset 0
  // pointed the MR at the allocation base instead of base+offset. Transfers then
  // hit LOC_PROT or silently landed at the wrong address.
  ScopedEnvVar enableDmabuf("MORI_ENABLE_DMABUF_REG", "1");
  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");

  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_dmabuf_interior", true);

  constexpr size_t kAlloc = 64 * 1024 * 1024;   // 64 MiB backing allocation
  constexpr size_t kOffset = 32 * 1024 * 1024;  // nonzero interior offset
  constexpr size_t kXfer = 1 * 1024 * 1024;     // transferred sub-range

  HIP_RUNTIME_CHECK(hipSetDevice(0));
  void* srcBase = nullptr;
  void* dstBase = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&srcBase, kAlloc));
  HIP_RUNTIME_CHECK(hipMalloc(&dstBase, kAlloc));
  CheckDmabufInteriorWrite(pair, srcBase, dstBase, kAlloc, kOffset, kXfer);
  HIP_RUNTIME_CHECK(hipFree(srcBase));
  HIP_RUNTIME_CHECK(hipFree(dstBase));
}

// Two VMM allocations (POSIX fd handle type) mapped back to back into one VA
// reservation, the way vLLM's cuMem allocator backs a large tensor.
struct VmmPair {
  void* va{nullptr};
  size_t chunk{0};
  hipMemGenericAllocationHandle_t handles[2]{};

  explicit VmmPair(size_t chunkSize) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;
    prop.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
    size_t gran = 0;
    HIP_RUNTIME_CHECK(
        hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum));
    chunk = (chunkSize + gran - 1) / gran * gran;
    HIP_RUNTIME_CHECK(hipMemAddressReserve(&va, 2 * chunk, 0, nullptr, 0));
    for (int i = 0; i < 2; ++i) {
      HIP_RUNTIME_CHECK(hipMemCreate(&handles[i], chunk, &prop, 0));
      HIP_RUNTIME_CHECK(hipMemMap(At(i), chunk, 0, handles[i], 0));
    }
    hipMemAccessDesc access{};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    HIP_RUNTIME_CHECK(hipMemSetAccess(va, 2 * chunk, &access, 1));
  }
  ~VmmPair() {
    for (int i = 0; i < 2; ++i) {
      (void)hipMemUnmap(At(i), chunk);
      (void)hipMemRelease(handles[i]);
    }
    (void)hipMemAddressFree(va, 2 * chunk);
  }
  void* At(int i) const { return static_cast<char*>(va) + i * chunk; }
};

void CaseRdmaDmabufVmmInteriorRangeTransfer() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  // Same check as CaseRdmaDmabufInteriorRangeTransfer for VMM memory, which
  // TryExportDmabufFd exports through its allocation handle. The registered range
  // sits inside the second allocation of the reservation, so its dma-buf offset
  // must be relative to that allocation, not to the reservation base.
  ScopedEnvVar enableDmabuf("MORI_ENABLE_DMABUF_REG", "1");
  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");

  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_dmabuf_vmm_interior", true);

  HIP_RUNTIME_CHECK(hipSetDevice(0));
  VmmPair src(64 * 1024 * 1024);
  VmmPair dst(64 * 1024 * 1024);
  CheckDmabufInteriorWrite(pair, src.At(1), dst.At(1), src.chunk, src.chunk / 2, 1 * 1024 * 1024);
}

void CaseRdmaNotificationDisabledBehavior() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");
  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_no_notif", false);
  auto src = RegisterGpuMemory(pair.initiator.get(), 64 * 1024, 0);
  auto dst = RegisterGpuMemory(pair.target.get(), 64 * 1024, 0);

  TransferStatus initStatus;
  TransferUniqueId uid = pair.initiator->AllocateTransferUniqueId();
  pair.initiator->Write(src.desc, 0, dst.desc, 0, 64 * 1024, &initStatus, uid);

  std::string err;
  Require(WaitTransferDone(&initStatus, 3000, &err),
          "rdma(no_notif) initiator status timeout: " + err);
  Require(initStatus.Succeeded(), "rdma(no_notif) initiator status failed: code=" +
                                      std::to_string(initStatus.CodeUint32()) + ", msg='" +
                                      initStatus.Message() + "'");

  TransferStatus inbound;
  bool popped = WaitInboundStatusWithTimeout(pair.target.get(), pair.initiator->GetEngineDesc().key,
                                             uid, 200, &inbound, nullptr);
  Require(!popped, "inbound notification should be unavailable when notification is disabled");
}

void CaseRdmaNotificationEnvOverrideDisables() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");
  ScopedEnvVar forceDisableNotif("MORI_IO_ENABLE_NOTIFICATION", "0");
  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_env_no_notif", true);
  auto src = RegisterGpuMemory(pair.initiator.get(), 64 * 1024, 0);
  auto dst = RegisterGpuMemory(pair.target.get(), 64 * 1024, 0);

  TransferStatus initStatus;
  TransferUniqueId uid = pair.initiator->AllocateTransferUniqueId();
  pair.initiator->Write(src.desc, 0, dst.desc, 0, 64 * 1024, &initStatus, uid);

  std::string err;
  Require(WaitTransferDone(&initStatus, 3000, &err),
          "rdma(env_no_notif) initiator status timeout: " + err);
  Require(initStatus.Succeeded(), "rdma(env_no_notif) initiator status failed: code=" +
                                      std::to_string(initStatus.CodeUint32()) + ", msg='" +
                                      initStatus.Message() + "'");

  TransferStatus inbound;
  bool popped = WaitInboundStatusWithTimeout(pair.target.get(), pair.initiator->GetEngineDesc().key,
                                             uid, 200, &inbound, nullptr);
  Require(!popped, "inbound notification should be disabled by MORI_IO_ENABLE_NOTIFICATION=0");
}

void CaseRdmaNotificationInvalidEnvKeepsConfig() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  ScopedEnvVar disableAutoXgmi("MORI_DISABLE_AUTO_XGMI", "1");
  ScopedEnvVar invalidNotif("MORI_IO_ENABLE_NOTIFICATION", "invalid");
  ConnectedEnginePair pair = CreateConnectedRdmaPair("rdma_invalid_env_notif", true);
  auto src = RegisterGpuMemory(pair.initiator.get(), 64 * 1024, 0);
  auto dst = RegisterGpuMemory(pair.target.get(), 64 * 1024, 0);

  TransferStatus initStatus;
  TransferUniqueId uid = pair.initiator->AllocateTransferUniqueId();
  pair.initiator->Write(src.desc, 0, dst.desc, 0, 64 * 1024, &initStatus, uid);

  std::string err;
  Require(WaitTransferDone(&initStatus, 3000, &err),
          "rdma(invalid_env_notif) initiator status timeout: " + err);
  Require(initStatus.Succeeded(), "rdma(invalid_env_notif) initiator status failed: code=" +
                                      std::to_string(initStatus.CodeUint32()) + ", msg='" +
                                      initStatus.Message() + "'");

  TransferStatus inbound;
  Require(WaitInboundStatusWithTimeout(pair.target.get(), pair.initiator->GetEngineDesc().key, uid,
                                       3000, &inbound, &err),
          "rdma(invalid_env_notif) inbound status timeout: " + err);
  Require(inbound.Succeeded(),
          "invalid MORI_IO_ENABLE_NOTIFICATION should keep config(true), inbound code=" +
              std::to_string(inbound.CodeUint32()) + ", msg='" + inbound.Message() + "'");
}

// Mirror of the NormalizeBusId logic in src/io/xgmi/backend_impl.cpp for testing.
std::string TestNormalizeBusId(const std::string& busId) {
  std::string result = busId;
  for (auto& c : result) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return result;
}

void CaseNormalizeBusId() {
  Require(TestNormalizeBusId("0000:C1:00.0") == "0000:c1:00.0",
          "uppercase hex should be lowercased");
  Require(TestNormalizeBusId("0000:c1:00.0") == "0000:c1:00.0",
          "already lowercase should be unchanged");
  Require(TestNormalizeBusId("0000:AB:CD.0") == "0000:ab:cd.0",
          "mixed case should be fully lowered");
  Require(TestNormalizeBusId("") == "", "empty string should remain empty");
}

void CaseIsIpcHandleEmpty() {
  constexpr size_t kSize = 64;
  std::array<char, kSize> zeroHandle{};
  Require(std::all_of(zeroHandle.begin(), zeroHandle.end(), [](char c) { return c == 0; }),
          "zero-initialized handle should be empty");

  std::array<char, kSize> nonZeroFirst{};
  nonZeroFirst[0] = 1;
  Require(!std::all_of(nonZeroFirst.begin(), nonZeroFirst.end(), [](char c) { return c == 0; }),
          "handle with non-zero first byte should not be empty");

  std::array<char, kSize> nonZeroLast{};
  nonZeroLast[kSize - 1] = 1;
  Require(!std::all_of(nonZeroLast.begin(), nonZeroLast.end(), [](char c) { return c == 0; }),
          "handle with non-zero last byte should not be empty");
}

void CaseXgmiVisibleDeviceRegression() {
  if (GetGpuCount() < 2) throw TestSkip("requires at least 2 GPUs");

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_visible_regression_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  auto src = RegisterGpuMemory(&engine, 1024 * 1024, 0);
  auto dst = RegisterGpuMemory(&engine, 1024 * 1024, 1);

  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  engine.Write(src.desc, 0, dst.desc, 0, 1024 * 1024, &status, uid);

  std::string err;
  Require(WaitTransferDone(&status, 5000, &err),
          "xgmi visible-device regression transfer timeout: " + err);
  Require(status.Succeeded(), "xgmi visible-device regression transfer failed: code=" +
                                  std::to_string(status.CodeUint32()) + ", msg='" +
                                  status.Message() + "'");
}

// The same engine key and memory id with another IPC handle is another process's memory (a
// peer restarted without being deregistered); a session cached for the old one must not be
// used for it.
void CaseXgmiRefusesAnotherIpcHandleForACachedSession() {
  if (GetGpuCount() < 2) throw TestSkip("requires at least 2 GPUs");
  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  auto engineA = std::make_unique<IOEngine>("xgmi_handle_A", cfg);
  auto engineB = std::make_unique<IOEngine>("xgmi_handle_B", cfg);
  XgmiBackendConfig xgmiCfg{};
  engineA->CreateBackend(BackendType::XGMI, xgmiCfg);
  engineB->CreateBackend(BackendType::XGMI, xgmiCfg);
  engineA->RegisterRemoteEngine(engineB->GetEngineDesc());
  engineB->RegisterRemoteEngine(engineA->GetEngineDesc());

  constexpr size_t kSize = 64 * 1024;
  auto src = RegisterGpuMemory(engineA.get(), kSize, 0);
  auto dst = RegisterGpuMemory(engineB.get(), kSize, 1);
  auto other = RegisterGpuMemory(engineB.get(), kSize, 1);
  auto write = [&](const MemoryDesc& remote, TransferStatus* status) {
    engineA->Write(src.desc, 0, remote, 0, kSize, status, engineA->AllocateTransferUniqueId());
    std::string err;
    Require(WaitTransferDone(status, 5000, &err), "xgmi write timeout: " + err);
  };

  TransferStatus first;
  write(dst.desc, &first);
  Require(first.Succeeded(), "xgmi write failed: " + first.Message());

  MemoryDesc restarted = dst.desc;
  restarted.ipcHandle = other.desc.ipcHandle;
  Require(restarted.ipcHandle != dst.desc.ipcHandle, "two allocations share an IPC handle");
  TransferStatus second;
  write(restarted, &second);
  Require(second.Failed(),
          "a write to memory with another IPC handle than its cached session's must fail, got "
          "code=" +
              std::to_string(second.CodeUint32()));
}

void CaseXgmiCrossEngineIpc() {
  // Tests cross-engine XGMI IPC: two IOEngines in the same process exchange
  // data between GPU 0 and GPU 1 using IPC handles.
  //
  // NOTE: This exercises the cross-engine IPC handle open/remap path but NOT
  // the hidden-device branch (LookupVisibleDevice returns nullopt).  In a
  // single process all GPUs are visible, so CreateSession always takes the
  // visible-remote path.  The true hidden-device path (split HIP_VISIBLE_DEVICES)
  // is tested by CaseXgmiHiddenDeviceSplitVisibility which launches a subprocess.
  if (GetGpuCount() < 2) throw TestSkip("requires at least 2 GPUs");

  IOEngineConfig cfgA;
  cfgA.host = "127.0.0.1";
  cfgA.port = 0;
  auto engineA = std::make_unique<IOEngine>("xgmi_cross_A", cfgA);

  IOEngineConfig cfgB;
  cfgB.host = "127.0.0.1";
  cfgB.port = 0;
  auto engineB = std::make_unique<IOEngine>("xgmi_cross_B", cfgB);

  XgmiBackendConfig xgmiCfg{};
  engineA->CreateBackend(BackendType::XGMI, xgmiCfg);
  engineB->CreateBackend(BackendType::XGMI, xgmiCfg);

  engineA->RegisterRemoteEngine(engineB->GetEngineDesc());
  engineB->RegisterRemoteEngine(engineA->GetEngineDesc());

  constexpr size_t kSize = 1024 * 1024;
  auto srcMem = RegisterGpuMemory(engineA.get(), kSize, 0);
  auto dstMem = RegisterGpuMemory(engineB.get(), kSize, 1);

  HIP_RUNTIME_CHECK(hipSetDevice(0));
  HIP_RUNTIME_CHECK(hipMemset(srcMem.ptr, 0xAB, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  HIP_RUNTIME_CHECK(hipSetDevice(1));
  HIP_RUNTIME_CHECK(hipMemset(dstMem.ptr, 0x00, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  TransferStatus status;
  TransferUniqueId uid = engineA->AllocateTransferUniqueId();
  engineA->Write(srcMem.desc, 0, dstMem.desc, 0, kSize, &status, uid);

  std::string err;
  Require(WaitTransferDone(&status, 5000, &err), "xgmi cross-engine IPC transfer timeout: " + err);
  Require(status.Succeeded(),
          "xgmi cross-engine IPC transfer failed: code=" + std::to_string(status.CodeUint32()) +
              ", msg='" + status.Message() + "'");

  std::vector<uint8_t> hostBuf(kSize);
  HIP_RUNTIME_CHECK(hipSetDevice(1));
  HIP_RUNTIME_CHECK(hipMemcpy(hostBuf.data(), dstMem.ptr, kSize, hipMemcpyDeviceToHost));
  bool allMatch = true;
  for (size_t i = 0; i < kSize; ++i) {
    if (hostBuf[i] != 0xAB) {
      allMatch = false;
      break;
    }
  }
  Require(allMatch, "xgmi cross-engine IPC data verification failed");
}

// --------------------------------------------------------------------------
// Subprocess-based hidden-device test.
//
// The real hidden-device path requires a bus ID that is NOT in the importing
// process's HIP_VISIBLE_DEVICES.  In a single process all GPUs are visible, so
// we can never trigger LookupVisibleDevice() -> nullopt.  To test it properly
// we launch a subprocess with restricted HIP_VISIBLE_DEVICES.
//
// Protocol (via shared memory file in /dev/shm):
//   1. Exporter (this process, GPU <exportDevice>):  allocates GPU memory,
//      registers it with an IOEngine to populate the IPC handle, writes a
//      MemoryDesc blob to the shared file, and waits for the importer to signal
//      completion.
//   2. Importer (subprocess, restricted HIP_VISIBLE_DEVICES that excludes the
//      exporter's GPU):  reads the MemoryDesc, creates its own IOEngine, and
//      does a Write from its local GPU <importerDevice> to the exporter's
//      memory.  The exporter's bus ID is NOT in the importer's
//      localDeviceByBusId, so it must go through the hidden-device branch.
// --------------------------------------------------------------------------
int RunHiddenDeviceImporter(const char* shmPath, int localDevice) {
  // This function runs in a subprocess with restricted HIP_VISIBLE_DEVICES.
  SetLogLevel("info");
  int gpuCount = GetGpuCount();
  if (gpuCount <= localDevice) {
    std::fprintf(stderr, "importer: device %d not visible (%d GPUs)\n", localDevice, gpuCount);
    return 1;
  }

  // Read serialized MemoryDesc from shared file
  int fd = open(shmPath, O_RDONLY);
  if (fd < 0) {
    std::fprintf(stderr, "importer: failed to open shm\n");
    return 1;
  }

  // Read msgpack blob
  char buf[4096];
  ssize_t n = read(fd, buf, sizeof(buf));
  close(fd);
  if (n <= 0) {
    std::fprintf(stderr, "importer: failed to read shm\n");
    return 1;
  }

  // Deserialize remote MemoryDesc
  msgpack::object_handle oh = msgpack::unpack(buf, static_cast<size_t>(n));
  MemoryDesc remoteDesc;
  oh.get().convert(remoteDesc);

  std::fprintf(stderr, "importer: remote bus_id=%s engineKey=%s ipcHandle[0]=%d\n",
               remoteDesc.deviceBusId.c_str(), remoteDesc.engineKey.c_str(),
               static_cast<int>(remoteDesc.ipcHandle[0]));

  // Create local engine with XGMI backend
  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("importer_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  // Register the remote engine so IsSameNodeEngine returns true
  EngineDesc remoteEngDesc;
  remoteEngDesc.key = remoteDesc.engineKey;
  {
    char hostname[HOST_NAME_MAX];
    gethostname(hostname, HOST_NAME_MAX);
    remoteEngDesc.hostname = std::string(hostname);
    // Match the node id the exporter's backend resolves (MORI_NODE_ID, then
    // boot_id, then hostname), or IsSameNodeEngine rejects the peer.
    remoteEngDesc.nodeId = mori::ResolveNodeId(remoteEngDesc.hostname);
  }
  remoteEngDesc.host = "127.0.0.1";
  remoteEngDesc.port = 0;
  remoteEngDesc.pid = 0;
  engine.RegisterRemoteEngine(remoteEngDesc);

  // Allocate local memory on the importer's chosen local device
  constexpr size_t kSize = 1024 * 1024;
  auto localMem = RegisterGpuMemory(&engine, kSize, localDevice);

  // Fill local source with 0xCD
  HIP_RUNTIME_CHECK(hipSetDevice(localDevice));
  HIP_RUNTIME_CHECK(hipMemset(localMem.ptr, 0xCD, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  // Create a session from local to remote (hidden-device path!)
  auto session = engine.CreateSession(localMem.desc, remoteDesc);
  if (!session.has_value()) {
    std::fprintf(stderr, "importer: CreateSession failed\n");
    return 1;
  }

  // Write local data to remote memory
  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  session->Write(0, 0, kSize, &status, uid);

  std::string err;
  bool ok = WaitTransferDone(&status, 5000, &err);
  if (!ok || !status.Succeeded()) {
    std::fprintf(stderr, "importer: transfer failed: %s\n", err.c_str());
    return 1;
  }

  std::fprintf(stderr, "importer: transfer succeeded\n");

  // Signal completion by writing "done" to shm
  int wfd = open(shmPath, O_WRONLY | O_TRUNC);
  if (wfd >= 0) {
    const char* msg = "done";
    (void)write(wfd, msg, 4);
    close(wfd);
  }

  return 0;
}

// Exports from physical GPU `exportDevice` in this process (which sees every
// GPU) and imports from a subprocess that sees only `importerVisible`, writing
// from that subprocess's local device `importerDevice`.
void RunHiddenDeviceSplitVisibility(int exportDevice, const std::string& importerVisible,
                                    int importerDevice) {
  // Create shared memory file for IPC
  std::string shmPath = "/dev/shm/mori_test_hidden_" + std::to_string(getpid());
  int shmFd = open(shmPath.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
  Require(shmFd >= 0, "failed to create shared memory file");

  // Exporter: allocate on GPU exportDevice, register, and serialize the descriptor.
  // RegisterGpuMemory leaves exportDevice current, as a per-rank process would.
  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("exporter_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  constexpr size_t kSize = 1024 * 1024;
  auto exportMem = RegisterGpuMemory(&engine, kSize, exportDevice);

  // RegisterMemory switches to device 0 to export the IPC handle; it must hand
  // the caller's current device back.
  int currentDevice = -1;
  HIP_RUNTIME_CHECK(hipGetDevice(&currentDevice));
  Require(currentDevice == exportDevice, "RegisterMemory changed the current device from " +
                                             std::to_string(exportDevice) + " to " +
                                             std::to_string(currentDevice));

  // Clear export buffer
  HIP_RUNTIME_CHECK(hipSetDevice(exportDevice));
  HIP_RUNTIME_CHECK(hipMemset(exportMem.ptr, 0x00, kSize));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());

  // Serialize MemoryDesc via msgpack
  msgpack::sbuffer sbuf;
  msgpack::pack(sbuf, exportMem.desc);
  ssize_t written = write(shmFd, sbuf.data(), sbuf.size());
  close(shmFd);
  Require(written == static_cast<ssize_t>(sbuf.size()), "failed to write descriptor to shm");

  // Get our own executable path
  char selfExe[PATH_MAX];
  ssize_t len = readlink("/proc/self/exe", selfExe, sizeof(selfExe) - 1);
  Require(len > 0, "failed to read /proc/self/exe");
  selfExe[len] = '\0';

  // Launch the importer subprocess with only importerVisible visible
  // (so the exporter's bus ID is NOT in the importer's localDeviceByBusId)
  std::string cmd = "HIP_VISIBLE_DEVICES=" + importerVisible + " " + std::string(selfExe) +
                    " --hidden-device-importer " + shmPath + " " + std::to_string(importerDevice) +
                    " 2>&1";
  int rc = system(cmd.c_str());
  int exitCode = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
  Require(exitCode == 0, "importer subprocess failed with exit code " + std::to_string(exitCode));

  // Read back the signal from shm
  shmFd = open(shmPath.c_str(), O_RDONLY);
  char doneBuf[8] = {};
  if (shmFd >= 0) {
    (void)read(shmFd, doneBuf, sizeof(doneBuf));
    close(shmFd);
  }
  unlink(shmPath.c_str());
  Require(std::string(doneBuf, 4) == "done", "importer did not signal completion");

  // Verify the exporter's buffer now contains 0xCD (written by importer)
  std::vector<uint8_t> hostBuf(kSize);
  HIP_RUNTIME_CHECK(hipSetDevice(exportDevice));
  HIP_RUNTIME_CHECK(hipMemcpy(hostBuf.data(), exportMem.ptr, kSize, hipMemcpyDeviceToHost));
  bool allMatch = true;
  for (size_t i = 0; i < kSize; ++i) {
    if (hostBuf[i] != 0xCD) {
      allMatch = false;
      break;
    }
  }
  Require(allMatch, "hidden-device data verification failed: expected 0xCD in exporter buffer");
}

void CaseXgmiHiddenDeviceSplitVisibility() {
  int totalGpus = GetGpuCount();
  if (totalGpus < 2) throw TestSkip("requires at least 2 GPUs");
  // Exporter on GPU 0, importer sees only the last GPU.
  RunHiddenDeviceSplitVisibility(0, std::to_string(totalGpus - 1), 0);
}

// Regression: the exporter registers memory on a non-zero device that is also
// the current device, and the importer sees fewer GPUs than that ordinal.
// hipIpcGetMemHandle records the current ordinal in the handle, so before the
// fix hipIpcOpenMemHandle failed with hipErrorInvalidValue and CreateSession
// returned nullopt. This is prefill TP1 -> decode TP2 rank 1 on one node.
void CaseXgmiHiddenDeviceExportFromNonZeroDevice() {
  int totalGpus = GetGpuCount();
  if (totalGpus < 2) throw TestSkip("requires at least 2 GPUs");
  RunHiddenDeviceSplitVisibility(totalGpus - 1, "0", 0);
}

// Same as above, but the importer sees two GPUs and writes from its local
// device 1, so the importer's own device is not ordinal 0 either.
void CaseXgmiHiddenDeviceImporterNonZeroDevice() {
  int totalGpus = GetGpuCount();
  if (totalGpus < 4) throw TestSkip("requires at least 4 GPUs");
  RunHiddenDeviceSplitVisibility(totalGpus - 1, "0,1", 1);
}

// Regression: GPUs outside an XGMI hive (PCIe-only cards) all report KFD hive_id 0,
// and hidden-device eligibility required a shared non-zero hive, so CreateSession
// returned nullopt for every pair. This is prefill and decode on adjacent GPUs,
// one GPU per process.
void CaseXgmiHiddenDeviceAdjacentGpus() {
  int totalGpus = GetGpuCount();
  if (totalGpus < 2) throw TestSkip("requires at least 2 GPUs");
  RunHiddenDeviceSplitVisibility(0, "1", 0);
}

// A hidden remote GPU that is neither in the local GPU's hive nor one of its KFD P2P
// peers must still be rejected.
void CaseXgmiHiddenDeviceRejectsUnknownPeer() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_hidden_unknown_peer_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  auto local = RegisterGpuMemory(&engine, 4096, 0);
  MemoryDesc remote = local.desc;
  remote.deviceBusId = "0000:ff:1f.7";
  Require(!engine.CreateSession(local.desc, remote).has_value(),
          "CreateSession should fail for a hidden GPU that is not a P2P peer");
}

void CaseXgmiInboundNotificationIsUnsupported() {
  if (GetGpuCount() < 1) throw TestSkip("requires at least one GPU");

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_semantics_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  auto src = RegisterGpuMemory(&engine, 64 * 1024, 0);
  auto dst = RegisterGpuMemory(&engine, 64 * 1024, 0);

  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  engine.Write(src.desc, 0, dst.desc, 0, 64 * 1024, &status, uid);

  status.Wait();
  Require(status.Succeeded(), "xgmi transfer failed: code=" + std::to_string(status.CodeUint32()) +
                                  ", msg='" + status.Message() + "'");

  TransferStatus inbound;
  bool popped = engine.PopInboundTransferStatus("dummy_remote", uid, &inbound);
  Require(!popped, "xgmi pop inbound should return false");
}

void CaseXgmiConcurrentWaitAndPollIsSafe() {
  if (GetGpuCount() < 2) throw TestSkip("requires at least 2 GPUs");

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_concurrent_wait_poll_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  auto src = RegisterGpuMemory(&engine, 64 * 1024 * 1024, 0);
  auto dst = RegisterGpuMemory(&engine, 64 * 1024 * 1024, 1);

  TransferStatus status;
  TransferUniqueId uid = engine.AllocateTransferUniqueId();
  engine.Write(src.desc, 0, dst.desc, 0, 64 * 1024 * 1024, &status, uid);

  std::atomic<bool> stopPolling{false};
  std::thread poller([&]() {
    while (!stopPolling.load(std::memory_order_acquire)) {
      (void)status.Code();
      if (!status.Init() && !status.InProgress()) {
        break;
      }
      std::this_thread::yield();
    }
  });

  status.Wait();
  stopPolling.store(true, std::memory_order_release);
  if (poller.joinable()) poller.join();

  Require(status.Succeeded(),
          "xgmi concurrent wait/poll transfer failed: code=" + std::to_string(status.CodeUint32()) +
              ", msg='" + status.Message() + "'");
}

void CaseXgmiBoundedWaitReturnsOnCompletion() {
  if (GetGpuCount() < 2) throw TestSkip("requires at least 2 GPUs");

  IOEngineConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  IOEngine engine("xgmi_bounded_wait_engine", cfg);
  XgmiBackendConfig xgmiCfg{};
  engine.CreateBackend(BackendType::XGMI, xgmiCfg);

  constexpr size_t kSize = 64 * 1024 * 1024;
  auto src = RegisterGpuMemory(&engine, kSize, 0);
  auto dst = RegisterGpuMemory(&engine, kSize, 1);

  // An XGMI status completes only when polled; a bounded wait must poll it rather than sleep to
  // its deadline.
  for (bool waitAll : {false, true}) {
    TransferStatus status;
    engine.Write(src.desc, 0, dst.desc, 0, kSize, &status, engine.AllocateTransferUniqueId());
    auto start = std::chrono::steady_clock::now();
    if (waitAll) {
      engine.WaitAll({&status}, 10000);
    } else {
      status.WaitFor(10000);
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count();
    const std::string how = waitAll ? "WaitAll(10000)" : "WaitFor(10000)";
    Require(status.Succeeded(),
            how + " transfer failed: code=" + std::to_string(status.CodeUint32()) + ", msg='" +
                status.Message() + "'");
    Require(ms < 2000, how + " returned after " + std::to_string(ms) + " ms for a 64 MiB copy");
  }
}

struct TestCase {
  const char* name;
  std::function<void()> run;
};

}  // namespace

int main(int argc, char* argv[]) {
  // Subprocess entry point for hidden-device importer
  if (argc >= 3 && std::string(argv[1]) == "--hidden-device-importer") {
    return RunHiddenDeviceImporter(argv[2], argc >= 4 ? std::atoi(argv[3]) : 0);
  }
  if (argc >= 3 && std::string(argv[1]) == "--xgmi-deregistered-writer") {
    return RunXgmiDeregisteredWriter(argv[2]);
  }

  SetLogLevel("info");
  std::vector<TestCase> cases = {
      {"submission_ledger_basic", CaseSubmissionLedgerBasic},
      {"submission_ledger_fail_all", CaseSubmissionLedgerFailAll},
      {"transfer_failure_waits_for_every_qp", CaseTransferFailureWaitsForEveryQp},
      {"submission_ledger_closed_after_fail_all", CaseSubmissionLedgerClosedAfterFailAll},
      {"submission_ledger_notif_disabled", CaseSubmissionLedgerNotifDisabled},
      {"submission_ledger_post_commit_race", CaseSubmissionLedgerPostCommitRace},
      {"submission_ledger_close_race_stress", CaseSubmissionLedgerCloseRaceStress},
      {"async_event_scope_matching", CaseAsyncEventScopeMatching},
      {"sq_admission_release_wakes_waiter", CaseSqAdmissionReleaseWakesWaiter},
      {"sq_admission_degraded_wakes_waiter", CaseSqAdmissionDegradedWakesWaiter},
      {"sq_admission_negative_depth_reserve_repairs_counter",
       CaseSqAdmissionNegativeDepthReserveRepairsCounter},
      {"sq_admission_missing_event_falls_back", CaseSqAdmissionMissingEventFallsBack},
      {"wr_id_namespace_helpers", CaseWrIdNamespaceHelpers},
      {"rdma_backend_config_chunking_fields", CaseRdmaBackendConfigChunkingFields},
      {"resolve_requested_nics", CaseResolveRequestedNics},
      {"plan_chunks_boundaries", CasePlanChunksBoundaries},
      {"chunk_geometry_single_sge_count_matches_planner",
       CaseChunkGeometrySingleSgeCountMatchesPlanner},
      {"chunk_geometry_properties", CaseChunkGeometryProperties},
      {"chunk_count_split_invariant", CaseChunkCountSplitInvariant},
      {"rdma_transfer_control_disable_merge_and_owns_total",
       CaseRdmaTransferControlDisableMergeAndOwnsTotal},
      {"rdma_rejects_single_request_larger_than_uint32",
       CaseRdmaRejectsSingleRequestLargerThanUint32},
      {"chunking_disabled_oversized_wr_returns_error", CaseChunkingDisabledOversizedWrReturnsError},
      {"sge_stream_chunking_covers_and_respects_limits",
       CaseSgeStreamChunkingCoversAndRespectsLimits},
      {"sge_stream_chunking_never_crosses_sge_boundary",
       CaseSgeStreamChunkingNeverCrossesSgeBoundary},
      {"chunking_expands_multi_sge_wr_before_post", CaseChunkingExpandsMultiSgeWrBeforePost},
      {"rdma_endpoint_carries_local_max_msg_size", CaseRdmaEndpointCarriesLocalMaxMsgSize},
      {"build_desired_qp_counts", CaseBuildDesiredQpCounts},
      {"interleave_endpoints_by_local_device", CaseInterleaveEndpointsByLocalDevice},
      {"uses_inline_only", CaseUsesInlineOnly},
      {"validate_rdma_transfer_config", CaseValidateRdmaTransferConfig},
      {"rdma_notification_rejects_zero_notif_per_qp", CaseRdmaNotificationRejectsZeroNotifPerQp},
      {"rdma_backend_has_active_devices_returns_false_when_no_device",
       CaseRdmaBackendHasActiveDevicesReturnsFalseWhenNoDevice},
      {"rdma_manager_throws_when_no_active_devices", CaseRdmaManagerThrowsWhenNoActiveDevices},
      {"create_backend_rdma_throws_by_default_when_no_rdma_device",
       CaseCreateBackendRdmaThrowsByDefaultWhenNoRdmaDevice},
      {"create_backend_rdma_falls_back_to_xgmi_when_opted_in",
       CaseCreateBackendRdmaFallsBackToXgmiWhenOptedIn},
      {"create_backend_rdma_throws_when_opted_in_but_no_xgmi",
       CaseCreateBackendRdmaThrowsWhenOptedInButNoXgmi},
      {"explicit_xgmi_then_rdma_without_opt_in_still_throws",
       CaseExplicitXgmiThenRdmaWithoutOptInStillThrows},
      {"explicit_xgmi_then_rdma_with_opt_in_refreshes_port",
       CaseExplicitXgmiThenRdmaWithOptInRefreshesPort},
      {"rdma_backend_refuses_sentinel_port_config", CaseRdmaBackendRefusesSentinelPortConfig},
      {"select_backend_returns_null_for_cross_node_under_xgmi_only",
       CaseSelectBackendReturnsNullForCrossNodeUnderXgmiOnly},
      {"rdma_backend_can_handle_rejects_sentinel_port_remote",
       CaseRdmaBackendCanHandleRejectsSentinelPortRemote},
      {"rdma_transfer_basic", CaseRdmaTransferBasic},
      {"rdma_registration_failure_fails_the_transfer", CaseRdmaRegistrationFailureFailsTheTransfer},
      {"rdma_deregister_frees_qps_and_rebuilds", CaseRdmaDeregisterFreesQpsAndRebuilds},
      {"rdma_deregister_keeps_the_applications_fence", CaseRdmaDeregisterKeepsTheApplicationsFence},
      {"rdma_deregister_then_replaced_engine_gets_the_data",
       CaseRdmaDeregisterThenReplacedEngineGetsTheData},
      {"rdma_deregistered_live_peer_rebuilds_at_once", CaseRdmaDeregisteredLivePeerRebuildsAtOnce},
      {"rdma_release_waits_out_an_async_event", CaseRdmaReleaseWaitsOutAnAsyncEvent},
      {"rdma_deregister_names_itself_in_the_status", CaseRdmaDeregisterNamesItselfInTheStatus},
      {"rdma_deregister_memory_keeps_sessions_with_other_engines",
       CaseRdmaDeregisterMemoryKeepsSessionsWithOtherEngines},
      {"engine_registration_follows_the_incarnation", CaseEngineRegistrationFollowsTheIncarnation},
      {"cp_connect_takes_a_shorter_timeout", CaseCpConnectTakesAShorterTimeout},
      {"xgmi_transfer_after_deregister_is_refused", CaseXgmiTransferAfterDeregisterIsRefused},
      {"rdma_dmabuf_interior_range_transfer", CaseRdmaDmabufInteriorRangeTransfer},
      {"rdma_dmabuf_vmm_interior_range_transfer", CaseRdmaDmabufVmmInteriorRangeTransfer},
      {"rdma_notification_disabled_behavior", CaseRdmaNotificationDisabledBehavior},
      {"rdma_notification_env_override_disables", CaseRdmaNotificationEnvOverrideDisables},
      {"rdma_notification_invalid_env_keeps_config", CaseRdmaNotificationInvalidEnvKeepsConfig},
      {"normalize_bus_id", CaseNormalizeBusId},
      {"is_ipc_handle_empty", CaseIsIpcHandleEmpty},
      {"xgmi_visible_device_regression", CaseXgmiVisibleDeviceRegression},
      {"xgmi_cross_engine_ipc", CaseXgmiCrossEngineIpc},
      {"xgmi_refuses_another_ipc_handle_for_a_cached_session",
       CaseXgmiRefusesAnotherIpcHandleForACachedSession},
      {"xgmi_hidden_device_split_visibility", CaseXgmiHiddenDeviceSplitVisibility},
      {"xgmi_hidden_device_export_from_nonzero_device",
       CaseXgmiHiddenDeviceExportFromNonZeroDevice},
      {"xgmi_hidden_device_importer_nonzero_device", CaseXgmiHiddenDeviceImporterNonZeroDevice},
      {"xgmi_hidden_device_adjacent_gpus", CaseXgmiHiddenDeviceAdjacentGpus},
      {"xgmi_hidden_device_rejects_unknown_peer", CaseXgmiHiddenDeviceRejectsUnknownPeer},
      {"xgmi_inbound_notification_is_unsupported", CaseXgmiInboundNotificationIsUnsupported},
      {"xgmi_concurrent_wait_and_poll_is_safe", CaseXgmiConcurrentWaitAndPollIsSafe},
      {"xgmi_bounded_wait_returns_on_completion", CaseXgmiBoundedWaitReturnsOnCompletion},
  };

  int passed = 0;
  int failed = 0;
  int skipped = 0;
  auto allStart = std::chrono::steady_clock::now();

  for (const auto& tc : cases) {
    auto st = std::chrono::steady_clock::now();
    try {
      tc.run();
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - st)
                    .count();
      std::printf("[PASS] %s (%lld ms)\n", tc.name, static_cast<long long>(ms));
      passed++;
    } catch (const TestSkip& e) {
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - st)
                    .count();
      std::printf("[SKIP] %s (%lld ms): %s\n", tc.name, static_cast<long long>(ms), e.what());
      skipped++;
    } catch (const std::exception& e) {
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - st)
                    .count();
      std::printf("[FAIL] %s (%lld ms): %s\n", tc.name, static_cast<long long>(ms), e.what());
      failed++;
    }
  }

  auto allMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - allStart)
                   .count();
  std::printf("==== test_engine summary ====\n");
  std::printf("total=%zu passed=%d failed=%d skipped=%d elapsed_ms=%lld\n", cases.size(), passed,
              failed, skipped, static_cast<long long>(allMs));
  return failed == 0 ? 0 : 1;
}
