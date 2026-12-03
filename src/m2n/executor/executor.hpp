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

// The M2N executor's C++ entry: a CCO communicator borrowed from the caller,
// attached once (collective), then stream-ordered reshards, alone or grouped.
// This first version moves bytes between ranks of one node (LSA through xGMI);
// pairs across nodes return kUnsupported until the GDA path lands.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "mori/cco/cco.hpp"
#include "src/m2n/executor/device_types.hpp"
#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/planner/layout.hpp"
#include "src/m2n/planner/plan_cache.hpp"
#include "src/m2n/planner/planner.hpp"

namespace mori::m2n {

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

  // After the streams this communicator used have synchronized: kSuccess, or
  // kRemoteError with LastError() naming the peer, the direction and the chunk.
  Result Check();

  int rank() const { return rank_; }
  int worldSize() const { return worldSize_; }
  const executor::WindowLayout& layout() const { return lay_; }

  struct Entry {
    DistTensor src;
    DistTensor dst;
  };
  Result Submit(std::vector<Entry> entries, hipStream_t stream, bool grouped);

 private:
  Communicator() = default;

  mori::cco::ccoComm* comm_ = nullptr;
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
  uint64_t ticksPerMs_ = 100000;
  int* abortFlag_ = nullptr;
  executor::DeviceStatus* status_ = nullptr;
  // MORI_M2N_DEBUG=1: the per-block exit trace of the last launch.
  bool debug_ = false;
  uint64_t* trace_ = nullptr;
  uint32_t lastBlocks_ = 0;
  uintptr_t lastTable_ = 0;
  size_t lastTableBytes_ = 0;

  planner::PlanCache<planner::SetGeometry> geometries_{64};
  planner::PlanOptions options_;
  planner::BalanceState balance_;  // ungrouped calls balance as a sequence
  // Grouped calls: this rank's streams per set (by geometry key), and the last set.
  planner::PlanCache<executor::ScheduleTemplate> templates_{64};
  std::vector<planner::ReshardEntry> lastGroupSet_;
  std::shared_ptr<const executor::ScheduleTemplate> lastGroup_;
  bool checksum_ = false;  // MORI_M2N_CHECKSUM=1
  // Chunks carried so far per (peer, channel), by direction.
  std::map<int, std::vector<uint64_t>> sendSeq_, recvSeq_;

  // The per-call tables on the device: one buffer, grown when a call needs more.
  // A call's upload is ordered after the previous call's kernel (lastDone_).
  void* tableDev_ = nullptr;
  size_t tableCap_ = 0;
  hipEvent_t lastDone_ = nullptr;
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

}  // namespace mori::m2n
