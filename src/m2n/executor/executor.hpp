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

// The M2N executor's C++ entry: a CCO communicator borrowed from the caller, attached
// once (collective), then stream-ordered reshards, alone or grouped, or a set prepared
// once from its layouts, bound once to its tiles and executed as often as needed. Pairs
// within a node move over LSA (or SDMA), pairs across nodes through the NIC (GDA).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/cco/cco.hpp"
#include "mori/opt/topology/group_view.hpp"
#include "src/m2n/executor/device_types.hpp"
#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/planner/layout.hpp"
#include "src/m2n/planner/plan_cache.hpp"
#include "src/m2n/planner/planner.hpp"

namespace mori::opt {
class Observer;
}  // namespace mori::opt

namespace mori::m2n {

namespace executor {
// staged_kernel.hpp, for the HIP translation unit only.
struct KernelArgs;
struct InlineTable;
}  // namespace executor

enum class Result : int {
  kSuccess = 0,
  kInvalidArgument,
  kInvalidUsage,
  kUnsupported,
  kSystemError,
  kInternalError,
  kRemoteError,  // a peer or the transport failed: fail-stop for the communicator
};

struct Config {
  uint64_t chunkBytes = 1 << 20;  // staging chunk payload; a multiple of 64, at most 1 GiB
  int slots = 2;                  // slots per (peer, channel)
  int channels = 8;               // chunk streams per (peer, direction), up to kMaxChannels
  int timeoutMs = 30000;          // bound on every wait in the kernels
  // Peers on other nodes always go through the NIC (GDA), from a send area in the window.
  // kTransportGda sends to every peer that way, a check of that path on one node.
  // kTransportSdma needs the communicator created with MORI_ENABLE_SDMA=1 and one SDMA
  // queue per channel (Attach asks for them; a communicator that already has fewer
  // fails the attach), and at most kMaxSdmaChannels channels; larger chunks suit it
  // (the engine's rate grows with the bytes per copy). Its window holds a send area as
  // large as the receive slots.
  executor::Transport transport = executor::kTransportLsa;
};

// One side of a reshard: the layout every rank describes, and this rank's tile,
// or nullptr when the rank is not in that side's mesh.
struct DistTensor {
  planner::TensorLayout layout;
  void* data = nullptr;
};

class Communicator;

// A set of reshards planned once, from the layouts alone (Communicator::Prepare): the
// owner of every fragment and this rank's byte stream to and from each peer, without
// addresses. Every rank of the communicator prepares the same set, the same entries in
// the same order, including ranks in neither mesh. One plan serves any number of
// bindings, on that communicator only.
class Plan {
 public:
  size_t size() const { return set_.size(); }
  const std::vector<planner::ReshardEntry>& entries() const { return set_; }
  // Bytes this rank sends and receives per execution.
  uint64_t sendBytes() const { return sendBytes_; }
  uint64_t recvBytes() const { return recvBytes_; }
  // The group view and topology epoch it was planned under; Bind refuses it once the
  // communicator's epoch moves on.
  uint64_t groupFingerprint() const { return groupFingerprint_; }
  uint64_t topologyEpoch() const { return topologyEpoch_; }

 private:
  friend class Communicator;
  const Communicator* comm_ = nullptr;
  uint64_t commSerial_ = 0;  // the attach it belongs to (a later one may reuse the address)
  uint64_t groupFingerprint_ = 0;
  uint64_t topologyEpoch_ = 0;
  std::vector<planner::ReshardEntry> set_;
  std::shared_ptr<const executor::ScheduleTemplate> tmpl_;
  executor::ScheduleParams params_;  // how each stream moves (ChooseScheduleParams)
  uint64_t sendBytes_ = 0;
  uint64_t recvBytes_ = 0;
  uint32_t blocks_ = 0;  // pairs x channels; 0 when nothing moves through this rank
  bool anyGda_ = false;  // a pair goes through the NIC
};

// A plan on fixed tiles (Communicator::Bind): its tables, built and uploaded once, so an
// execution is a single launch. The communicator owns it until Unbind or Detach.
struct Binding {
  std::shared_ptr<const Plan> plan;
  void* table = nullptr;  // PairDesc[pairs], then SegDesc[segments] at pairBytes; device memory
  size_t tableBytes = 0;
  uint32_t pairBytes = 0;
};

class Communicator {
 public:
  // Collective over `comm`, every rank in the same order, one thread per GPU:
  // registers the staging window and creates the DevComm. The caller keeps `comm`
  // alive until Detach. The calling thread's current device becomes this
  // communicator's device.
  static Result Attach(mori::cco::ccoComm* comm, int rank, int worldSize, const Config& config,
                       std::unique_ptr<Communicator>* out);
  // Collective: waits for this device's work, then releases the window and DevComm.
  Result Detach();
  ~Communicator();

  // Stream-ordered: returns once the work is enqueued. Every rank of the
  // communicator calls it in the same order with both descriptions, including
  // ranks in neither mesh. Between GroupStart and GroupEnd it is recorded, and the
  // group is planned and submitted as one set at GroupEnd.
  Result Reshard(const DistTensor& src, const DistTensor& dst, hipStream_t stream);

  // Prepare, bind, execute: the set planned once from its layouts (no tensors needed),
  // its tables built once for fixed tiles, and then every execution a single launch.
  // Prepare and Bind are local: no traffic, no other rank involved. Owners are chosen
  // within the set alone, as for a group. Execute is stream-ordered like Reshard: every
  // rank executes its bindings of the same plans in the same order, interleaved alike
  // with its other calls, and outside groups.
  Result Prepare(std::vector<planner::ReshardEntry> set, std::shared_ptr<const Plan>* out);
  // This rank's tile of each entry, or nullptr where it holds none. The tiles must stay
  // allocated until Unbind, or Detach, which releases every binding.
  Result Bind(std::shared_ptr<const Plan> plan, const std::vector<const void*>& srcs,
              const std::vector<void*>& dsts, Binding** out);
  Result Execute(Binding* binding, hipStream_t stream);
  // Waits until the binding's executions have passed, then releases its tables.
  Result Unbind(Binding* binding);

  // After the streams this communicator used have synchronized: kSuccess, or
  // kRemoteError with LastError() naming the peer, the direction and the chunk.
  Result Check();

  int rank() const { return rank_; }
  int worldSize() const { return worldSize_; }
  const executor::WindowLayout& layout() const { return lay_; }
  // What every rank agreed on at attach: LSA domains, the NIC map, the planning digest.
  const opt::GroupView& groupView() const { return view_; }

  struct Entry {
    DistTensor src;
    DistTensor dst;
  };
  Result Submit(std::vector<Entry> entries, hipStream_t stream, bool grouped);

 private:
  Communicator() = default;

  // Whether this rank's streams can run here, and how each moves (ChooseScheduleParams).
  Result CheckPairs(const executor::ScheduleTemplate& t, executor::ScheduleParams* params) const;
  // The tables of `t` on `tiles`: PairDesc[pairs] at `table`, SegDesc[segments] after
  // pairBytes.
  void FillTable(const executor::ScheduleTemplate& t, const executor::ScheduleParams& params,
                 const executor::LocalTiles& tiles, char* table, size_t pairBytes) const;
  executor::KernelArgs BaseArgs() const;
  // Calls run one after another, whatever their streams: each waits for the previous
  // call's kernel (the counters in seqDev_ and the shared table need it done). On the
  // previous call's stream, stream order already does it; on another, the stream waits
  // until every block launched so far has counted itself in doneDev_.
  Result OrderAfterPrevious(hipStream_t stream);
  // Blocks the calling thread until every kernel launched so far has finished.
  Result WaitLaunched();
  // The staged kernel, its tables in device memory at a.pairs, or in its arguments.
  Result Launch(executor::KernelArgs a, const executor::InlineTable* inlineTable, uint32_t blocks,
                bool anyGda, hipStream_t stream);

  mori::cco::ccoComm* comm_ = nullptr;
  uint64_t serial_ = 0;  // this attach's number in the process
  int rank_ = -1;
  int worldSize_ = 0;
  int device_ = -1;
  Config config_;
  executor::WindowLayout lay_{};
  mori::cco::ccoWindow_t win_ = nullptr;
  void* local_ = nullptr;
  mori::cco::ccoDevComm dc_{};
  mori::cco::ccoDevComm* dcDev_ = nullptr;  // dc_ in device memory, for SDMA and GDA
  bool gdaReady_ = false;                   // the DevComm has GDA QPs
  bool attached_ = false;
  int numCus_ = 0;
  executor::ScheduleInputs inputs_;  // what ChooseScheduleParams decides from
  uint64_t ticksPerMs_ = 100000;
  int* abortFlag_ = nullptr;
  executor::DeviceStatus* status_ = nullptr;
  // MORI_M2N_DEBUG=1: the per-block exit trace of the last launch.
  bool debug_ = false;
  uint64_t* trace_ = nullptr;
  uint32_t lastBlocks_ = 0;
  uintptr_t lastTable_ = 0;
  size_t lastTableBytes_ = 0;

  opt::GroupView view_;
  planner::PlanCache<planner::SetGeometry> geometries_{64};
  planner::PlanOptions options_;   // ranks per node and NIC map from view_
  planner::BalanceState balance_;  // ungrouped calls balance as a sequence
  // Grouped calls and prepared plans: this rank's streams per set (by geometry key), and
  // the last grouped set.
  planner::PlanCache<executor::ScheduleTemplate> templates_{64};
  std::vector<planner::ReshardEntry> lastGroupSet_;
  std::shared_ptr<const executor::ScheduleTemplate> lastGroup_;
  bool checksum_ = false;  // MORI_M2N_CHECKSUM=1
  // Per (role, peer, channel): the chunks carried since attach (executor::SeqIndex).
  uint64_t* seqDev_ = nullptr;
  // The blocks of this communicator's kernels that have finished (counted by the kernels),
  // the blocks launched so far, and the last call's stream (OrderAfterPrevious). No event
  // per call: recording one costs every call ~2.5 us of GPU time.
  uint64_t* doneDev_ = nullptr;
  uint64_t launched_ = 0;
  hipStream_t lastStream_ = nullptr;

  // The per-call tables on the device: one buffer, grown when a call needs more.
  void* tableDev_ = nullptr;
  size_t tableCap_ = 0;
  std::unordered_map<const Binding*, std::unique_ptr<Binding>> bindings_;
  // Bind's uploads and WaitLaunched: non-blocking, waits for no other stream.
  hipStream_t bindStream_ = nullptr;
  // Pinned host copies of the per-call tables, used in turn. A slot is refilled once the
  // upload that last read it has passed, so the host runs at most kHostSlots calls ahead
  // of the device; nothing is allocated or freed per call (hipHostFree waits for the device).
  struct HostSlot {
    void* host = nullptr;
    size_t cap = 0;
    hipEvent_t uploaded = nullptr;  // recorded after the upload that read the slot
    bool pending = false;           // `uploaded` is recorded and may not have passed yet
  };
  static constexpr int kHostSlots = 8;
  HostSlot hostSlots_[kHostSlots];
  int nextHostSlot_ = 0;
  std::vector<void*> retiredHost_;  // outgrown slot buffers, freed when the device is idle
};

Result GroupStart();
Result GroupEnd();
Result GroupAbort();
// The calling thread's last error, best effort.
const char* LastError();

// Receives every communicator's host steps in this process (plan, prepare, bind,
// submit) as mori::opt trace events, or nothing with nullptr. Off by default;
// MORI_OPT_TRACE=1 starts with an observer that writes to stderr. The observer must
// outlive every call that may report to it.
void SetObserver(mori::opt::Observer* observer);

}  // namespace mori::m2n
