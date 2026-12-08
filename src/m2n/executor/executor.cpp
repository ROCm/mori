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
#include "src/m2n/executor/executor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "mori/application/memory/l2_flush.hpp"
#include "mori/opt/hash.hpp"
#include "mori/opt/runtime/telemetry.hpp"
#include "mori/opt/topology/agreement.hpp"
#include "src/m2n/executor/comm_layout.hpp"
#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/executor/staged_kernel.hpp"

namespace mori::m2n {

namespace {

using executor::DeviceStatus;
using executor::KernelArgs;
using executor::PairDesc;
using executor::PairSchedule;
using executor::SegDesc;
using opt::ScopedTrace;
using opt::TracePoint;

std::atomic<opt::Observer*>& ObserverSlot() {
  static std::atomic<opt::Observer*> slot{opt::ObserverFromEnv()};
  return slot;
}

opt::Observer* CurrentObserver() { return ObserverSlot().load(std::memory_order_acquire); }

uint64_t StreamBytes(const executor::ScheduleTemplate& t) {
  uint64_t bytes = 0;
  for (const PairSchedule& ps : t.pairs) bytes += ps.bytes;
  return bytes;
}

// Bump when the window layout, the stream order or the planner change, so ranks of
// different builds refuse to attach together rather than plan apart.
constexpr uint64_t kProtocolVersion = 1;

// What every rank must share for their independently built plans and windows to match.
uint64_t PlanningDigest(const Config& config, const planner::PlanOptions& options, bool checksum) {
  return opt::Hasher("m2n-planning-v1")
      .Add(kProtocolVersion)
      .Add(config.chunkBytes)
      .Add(static_cast<uint64_t>(config.slots))
      .Add(static_cast<uint64_t>(config.channels))
      .Add(static_cast<uint64_t>(config.transport))
      .Add(static_cast<uint64_t>(options.loadBalance))
      .Add(static_cast<uint64_t>(checksum))
      .value();
}

std::atomic<uint64_t> gAttachSerial{0};
thread_local std::string tLastError;
thread_local int tGroupDepth = 0;
struct Pending {
  Communicator* comm;
  Communicator::Entry entry;
  hipStream_t stream;
};
thread_local std::vector<Pending> tPending;

Result Fail(Result r, std::string message) {
  tLastError = std::move(message);
  return r;
}

Result FromStatus(const planner::Status& s) {
  if (s.ok()) return Result::kSuccess;
  return Fail(
      s.code == planner::StatusCode::kUnsupported ? Result::kUnsupported : Result::kInvalidArgument,
      s.message);
}

#define M2N_HIP(call)                                                                       \
  do {                                                                                      \
    hipError_t e_ = (call);                                                                 \
    if (e_ != hipSuccess) {                                                                 \
      return Fail(Result::kSystemError, std::string(#call) + ": " + hipGetErrorString(e_)); \
    }                                                                                       \
  } while (0)

// Entry points bind the communicator's device and restore the caller's, so one
// thread may submit for several local ranks.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    (void)hipGetDevice(&prev_);
    if (prev_ != device) (void)hipSetDevice(device);
  }
  ~DeviceGuard() {
    int cur = -1;
    (void)hipGetDevice(&cur);
    if (cur != prev_) (void)hipSetDevice(prev_);
  }

 private:
  int prev_ = -1;
};

uint64_t RoundUp(uint64_t x, uint64_t to) { return (x + to - 1) / to * to; }

}  // namespace

namespace {

bool SameLayout(const planner::TensorLayout& a, const planner::TensorLayout& b) {
  return a.elementBytes == b.elementBytes && a.mesh.startRank == b.mesh.startRank &&
         a.localShape == b.localShape && a.mesh.dims == b.mesh.dims && a.placements == b.placements;
}

// Whether a call's entries describe `set`, entry by entry.
bool SameSet(const std::vector<Communicator::Entry>& entries,
             const std::vector<planner::ReshardEntry>& set) {
  if (entries.size() != set.size()) return false;
  for (size_t i = 0; i < set.size(); ++i) {
    if (!SameLayout(entries[i].src.layout, set[i].src) ||
        !SameLayout(entries[i].dst.layout, set[i].dst)) {
      return false;
    }
  }
  return true;
}

__global__ void PeerPtrsKernel(mori::cco::ccoWindow_t win, int n, uint64_t* out) {
  for (int i = 0; i < n; ++i)
    out[i] = reinterpret_cast<uint64_t>(mori::cco::ccoGetLsaPeerPtr(win, i, 0));
}

}  // namespace

const char* LastError() { return tLastError.c_str(); }

void SetObserver(opt::Observer* observer) {
  ObserverSlot().store(observer, std::memory_order_release);
}

Result Communicator::Attach(mori::cco::ccoComm* comm, int rank, int worldSize, const Config& config,
                            std::unique_ptr<Communicator>* out) {
  using namespace executor;
  if (!comm || !out) return Fail(Result::kInvalidArgument, "Attach: null communicator or output");
  if (worldSize < 1 || rank < 0 || rank >= worldSize) {
    return Fail(Result::kInvalidArgument,
                "Attach: rank " + std::to_string(rank) + " of " + std::to_string(worldSize));
  }
  int device = -1;
  M2N_HIP(hipGetDevice(&device));
  const char* cs = getenv("MORI_M2N_CHECKSUM");
  const bool checksum = cs && *cs == '1';
  const planner::PlanOptions options;  // a communicator's, before its view fills them in

  // Every rank plans on its own, so all of them must plan from the same inputs. They
  // agree on those, and on the group's view of its topology, before anything else: a
  // rank that differs, even with a configuration the checks below refuse, fails every
  // rank alike instead of leaving the others waiting in a collective it never joins.
  opt::GroupView view;
  {
    const uint64_t planning = PlanningDigest(config, options, checksum);
    std::unique_ptr<opt::AgreementChannel> channel = BootstrapChannel(comm);
    opt::Status s = opt::AgreeOnGroupView(
        *channel, LocalRecord(comm, device, planning), &view,
        "M2N planning inputs (Config chunkBytes, slots, channels and transport, "
        "MORI_M2N_CHECKSUM, and the MORI build)");
    if (!s.ok()) {
      return Fail(
          s.code == opt::StatusCode::kUnavailable ? Result::kSystemError : Result::kInvalidArgument,
          "Attach: " + s.message);
    }
  }

  if (config.chunkBytes < 64 || config.chunkBytes % 64 != 0 || config.chunkBytes > (1ull << 30)) {
    return Fail(Result::kInvalidArgument, "chunkBytes must be a multiple of 64, at most 1 GiB");
  }
  if (config.slots < 1 || config.slots > 64) {
    return Fail(Result::kInvalidArgument, "slots must be in [1, 64]");
  }
  if (config.channels < 1 || config.channels > kMaxChannels) {
    return Fail(Result::kInvalidArgument,
                "channels must be in [1, " + std::to_string(kMaxChannels) + "]");
  }
  if (config.timeoutMs < 1) return Fail(Result::kInvalidArgument, "timeoutMs must be positive");
  if (config.transport != kTransportLsa && config.transport != kTransportSdma &&
      config.transport != kTransportGda) {
    return Fail(Result::kInvalidArgument,
                "transport must be kTransportLsa, kTransportSdma or kTransportGda");
  }
  const bool sdma = config.transport == kTransportSdma;
  const bool gdaAll = config.transport == kTransportGda;
  if (sdma && config.channels > kMaxSdmaChannels) {
    return Fail(Result::kInvalidArgument,
                "the SDMA transport takes at most " + std::to_string(kMaxSdmaChannels) +
                    " channels (one SDMA queue per channel and peer, and an engine has few "
                    "queue slots); a peer's chunks cross one link, so 1 or 2 fill it");
  }
  if (tGroupDepth > 0) return Fail(Result::kInvalidUsage, "Attach inside a group");

  std::unique_ptr<Communicator> c(new Communicator());
  c->comm_ = comm;
  c->serial_ = ++gAttachSerial;
  c->rank_ = rank;
  c->worldSize_ = worldSize;
  c->config_ = config;
  c->device_ = device;
  c->checksum_ = checksum;
  c->view_ = std::move(view);
  c->options_ = options;
  c->options_.ranksPerNode = c->view_.ranksPerDomain;
  c->options_.nicOfRank = c->view_.nicOfRank;

  // Peers on other nodes are reached through the NIC (GDA), from a send slot.
  int lsaSize = 1, nodeStart = 0;
  CommNodeLayout(comm, &lsaSize, &nodeStart);
  const bool crossNode = lsaSize < worldSize;

  WindowLayout& L = c->lay_;
  L.chunkBytes = config.chunkBytes;
  L.slotStride = kSlotHeaderBytes + config.chunkBytes;
  L.slots = config.slots;
  L.channels = config.channels;
  L.worldSize = worldSize;
  const uint64_t counters = static_cast<uint64_t>(worldSize) *
                            static_cast<uint64_t>(config.channels) *
                            static_cast<uint64_t>(config.slots);
  L.transport = config.transport;
  L.readyBase = counters * L.slotStride;
  L.creditBase = L.readyBase + counters * sizeof(uint64_t);
  uint64_t end = L.creditBase + counters * sizeof(uint64_t);
  if (sdma || gdaAll || crossNode) {
    L.sendBase = RoundUp(end, 64);
    end = L.sendBase + counters * L.slotStride;
  }
  L.totalBytes = RoundUp(end, 2ull << 20);

  if (mori::cco::ccoWindowRegister(comm, L.totalBytes, &c->win_, &c->local_) != 0) {
    return Fail(Result::kSystemError,
                "ccoWindowRegister of " + std::to_string(L.totalBytes) + " bytes failed");
  }
  M2N_HIP(hipMemset(c->local_, 0, L.totalBytes));
  M2N_HIP(hipDeviceSynchronize());

  mori::cco::ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  // QPs to the peers on other nodes (none on a one-node world), or to every peer under
  // kTransportGda: one QP set per channel, so no two blocks post to or poll the same QP.
  reqs.gdaConnectionType =
      gdaAll ? mori::cco::CCO_GDA_CONNECTION_FULL : mori::cco::CCO_GDA_CONNECTION_CROSSNODE;
  reqs.gdaContextCount = config.channels;
  reqs.sdmaQueueCount = sdma ? config.channels : 0;  // one queue per channel
  if (mori::cco::ccoDevCommCreate(comm, &reqs, &c->dc_) != 0) {
    return Fail(Result::kSystemError, "ccoDevCommCreate failed");
  }
  c->gdaReady_ =
      c->dc_.gdaConnType != mori::cco::CCO_GDA_CONNECTION_NONE && c->dc_.ibgda.numQpPerPe > 0;
  // A refusal below is the same on every rank (queue counts and connections are the
  // communicator's), so every rank undoes its collective setup alike, once no peer is
  // still inside ccoDevCommCreate (opening this rank's signal pool, say): a rank that
  // tore down at once left slower ones hanging.
  const auto undo = [&](const std::string& why) {
    (void)mori::cco::ccoBarrierAll(comm);
    mori::cco::ccoDevCommDestroy(comm, &c->dc_);
    mori::cco::ccoWindowDeregister(comm, c->win_);
    mori::cco::ccoMemFree(comm, c->local_);
    c->win_ = nullptr;
    c->local_ = nullptr;
    return Fail(Result::kUnsupported, why);
  };
  if (sdma && c->dc_.sdma.sdmaNumQueue < static_cast<uint32_t>(config.channels)) {
    return undo("the SDMA transport needs " + std::to_string(config.channels) +
                " SDMA queues per peer (one per channel), and this communicator has " +
                std::to_string(c->dc_.sdma.sdmaNumQueue) +
                ": create it with MORI_ENABLE_SDMA=1 set, or attach with fewer channels");
  }
  if (gdaAll && !c->gdaReady_) {
    return undo(
        "kTransportGda needs GDA connections, and this communicator has none (no RDMA NIC?)");
  }
  M2N_HIP(hipMalloc(&c->dcDev_, sizeof(mori::cco::ccoDevComm)));
  M2N_HIP(hipMemcpy(c->dcDev_, &c->dc_, sizeof(mori::cco::ccoDevComm), hipMemcpyHostToDevice));
  if (c->dc_.rank != rank || c->dc_.worldSize != worldSize) {
    return Fail(Result::kInvalidArgument,
                "the communicator is rank " + std::to_string(c->dc_.rank) + " of " +
                    std::to_string(c->dc_.worldSize) + ", not " + std::to_string(rank) + " of " +
                    std::to_string(worldSize));
  }

  int clockKhz = 0;
  M2N_HIP(hipDeviceGetAttribute(&c->numCus_, hipDeviceAttributeMultiprocessorCount, c->device_));
  M2N_HIP(hipDeviceGetAttribute(&clockKhz, hipDeviceAttributeWallClockRate, c->device_));
  c->inputs_.slotBytes = config.chunkBytes;
  c->inputs_.channels = config.channels;
  c->inputs_.transport = config.transport;
  c->inputs_.nodeStart = c->dc_.myNodeStart;
  c->inputs_.nodeSize = c->dc_.lsaSize;
  c->inputs_.gdaReady = c->gdaReady_;
  c->inputs_.maxBlocks = static_cast<uint64_t>(c->numCus_);
  if (clockKhz > 0) c->ticksPerMs_ = static_cast<uint64_t>(clockKhz);
  M2N_HIP(hipMalloc(&c->abortFlag_, sizeof(int)));
  M2N_HIP(hipMemset(c->abortFlag_, 0, sizeof(int)));
  M2N_HIP(hipMalloc(&c->status_, sizeof(DeviceStatus)));
  M2N_HIP(hipMemset(c->status_, 0, sizeof(DeviceStatus)));
  const size_t seqBytes = sizeof(uint64_t) * 2 * static_cast<size_t>(worldSize) * kMaxChannels;
  M2N_HIP(hipMalloc(&c->seqDev_, seqBytes));
  M2N_HIP(hipMemset(c->seqDev_, 0, seqBytes));
  M2N_HIP(hipMalloc(&c->doneDev_, sizeof(uint64_t)));
  M2N_HIP(hipMemset(c->doneDev_, 0, sizeof(uint64_t)));
  if (const char* dbg = getenv("MORI_M2N_DEBUG"); dbg && *dbg == '1') {
    c->debug_ = true;
    M2N_HIP(hipMalloc(&c->trace_, sizeof(uint64_t) * 4 * static_cast<size_t>(c->numCus_)));
    {
      uint64_t* d = nullptr;
      std::vector<uint64_t> h(static_cast<size_t>(c->dc_.lsaSize));
      M2N_HIP(hipMalloc(&d, sizeof(uint64_t) * h.size()));
      hipLaunchKernelGGL(PeerPtrsKernel, dim3(1), dim3(1), 0, 0, c->win_, c->dc_.lsaSize, d);
      M2N_HIP(hipMemcpy(h.data(), d, sizeof(uint64_t) * h.size(), hipMemcpyDeviceToHost));
      M2N_HIP(hipFree(d));
      std::string s;
      for (uint64_t v : h) s += " " + std::to_string(v >> 20);
      fprintf(stderr, "[m2n rank %d] attach: win %p, peer windows (MiB):%s\n", rank,
              static_cast<void*>(c->win_), s.c_str());
    }
    fprintf(stderr, "[m2n rank %d] attach: abort %p status %p trace %p window %p..%p\n", rank,
            static_cast<void*>(c->abortFlag_), static_cast<void*>(c->status_),
            static_cast<void*>(c->trace_), c->local_,
            static_cast<void*>(static_cast<char*>(c->local_) + L.totalBytes));
  }
  M2N_HIP(hipDeviceSynchronize());
  // Every rank has zeroed its counters before any peer may write into them.
  if (mori::cco::ccoBarrierAll(comm) != 0) {
    return Fail(Result::kSystemError, "ccoBarrierAll failed");
  }
  c->attached_ = true;
  *out = std::move(c);
  return Result::kSuccess;
}

Result Communicator::Detach() {
  if (!attached_) return Fail(Result::kInvalidUsage, "Detach: not attached");
  if (tGroupDepth > 0) return Fail(Result::kInvalidUsage, "Detach inside a group");
  DeviceGuard guard(device_);
  M2N_HIP(hipDeviceSynchronize());
  for (HostSlot& h : hostSlots_) h.pending = false;  // every upload has passed
  for (auto& kv : bindings_) {
    if (kv.second->table) (void)hipFree(kv.second->table);
  }
  bindings_.clear();
  for (void* p : retiredHost_) (void)hipHostFree(p);
  retiredHost_.clear();
  // No peer may still write into this window, nor read the ones released below.
  if (mori::cco::ccoBarrierAll(comm_) != 0) {
    return Fail(Result::kSystemError, "ccoBarrierAll failed");
  }
  // Known issue 6: the window and the DevComm's resources are uncached memory, which
  // gfx942/gfx950 cache in this GPU's L2 and which nothing cleans when it is freed; a stale
  // line would later be written over whatever reuses the pages (a re-attach's tensors, in our
  // tests). Nothing touches them after the barrier, so write back and invalidate the L2 now.
  if (const char* no = getenv("MORI_M2N_NO_L2_FLUSH"); !(no && *no == '1')) {
    mori::application::FlushL2Now(device_);
  }
  mori::cco::ccoDevCommDestroy(comm_, &dc_);
  if (dcDev_) (void)hipFree(dcDev_);
  dcDev_ = nullptr;
  mori::cco::ccoWindowDeregister(comm_, win_);
  mori::cco::ccoMemFree(comm_, local_);
  win_ = nullptr;
  local_ = nullptr;
  attached_ = false;
  return Result::kSuccess;
}

Communicator::~Communicator() {
  if (device_ < 0) return;
  DeviceGuard guard(device_);
  for (HostSlot& h : hostSlots_) {
    if (h.pending) (void)hipEventSynchronize(h.uploaded);
    if (h.uploaded) (void)hipEventDestroy(h.uploaded);
    if (h.host) (void)hipHostFree(h.host);
  }
  if (!retiredHost_.empty() || !bindings_.empty()) (void)hipDeviceSynchronize();
  for (void* p : retiredHost_) (void)hipHostFree(p);
  for (auto& kv : bindings_) {
    if (kv.second->table) (void)hipFree(kv.second->table);
  }
  if (seqDev_) (void)hipFree(seqDev_);
  if (bindStream_) (void)hipStreamDestroy(bindStream_);
  if (abortFlag_) (void)hipFree(abortFlag_);
  if (status_) (void)hipFree(status_);
  if (trace_) (void)hipFree(trace_);
  if (tableDev_) (void)hipFree(tableDev_);
  if (dcDev_) (void)hipFree(dcDev_);
  if (doneDev_) (void)hipFree(doneDev_);
}

Result Communicator::Reshard(const DistTensor& src, const DistTensor& dst, hipStream_t stream) {
  if (!attached_)
    return Fail(Result::kInvalidUsage, "Reshard on a communicator that is not attached");
  if (tGroupDepth > 0) {
    tPending.push_back({this, {src, dst}, stream});
    return Result::kSuccess;
  }
  return Submit({{src, dst}}, stream, /*grouped=*/false);
}

Result Communicator::CheckPairs(const executor::ScheduleTemplate& t,
                                executor::ScheduleParams* params) const {
  if (planner::Status s = executor::ChooseScheduleParams(t, inputs_, params); !s.ok()) {
    return FromStatus(s);
  }
  if (t.numSegments > UINT32_MAX) {
    return Fail(Result::kUnsupported, "too many segments in one call");
  }
  return Result::kSuccess;
}

void Communicator::FillTable(const executor::ScheduleTemplate& t,
                             const executor::ScheduleParams& params,
                             const executor::LocalTiles& tiles, char* table,
                             size_t pairBytes) const {
  using namespace executor;
  PairDesc* hp = reinterpret_cast<PairDesc*>(table);
  SegDesc* hs = reinterpret_cast<SegDesc*>(table + pairBytes);
  uint32_t seg = 0;
  for (size_t i = 0; i < t.pairs.size(); ++i) {
    const PairSchedule& ps = t.pairs[i];
    const PairParams& pp = params.pairs[i];
    PairDesc d{};
    d.peer = ps.peer;
    d.peerLsa = pp.peerLsa;
    d.gda = pp.transport == kTransportGda ? 1 : 0;
    d.role = ps.role;
    d.segBegin = seg;
    for (const SegDesc& sd : ps.segments) {
      hs[seg] = PlaceSegment(t, tiles, ps.role, seg, sd);
      ++seg;
    }
    d.segEnd = seg;
    d.bytes = ps.bytes;
    d.chunkBytes = pp.chunkBytes;
    d.chunks = pp.chunks;
    hp[i] = d;
  }
  if (debug_) {
    for (size_t i = 0; i < t.pairs.size(); ++i) {
      const PairDesc& d = hp[i];
      fprintf(stderr, "[m2n rank %d] %s peer %d (lsa %d): %llu B, %llu chunks, segs [%u, %u)\n",
              rank_, d.role == kRoleSend ? "send" : "recv", d.peer, d.peerLsa,
              (unsigned long long)d.bytes, (unsigned long long)d.chunks, d.segBegin, d.segEnd);
    }
  }
}

executor::KernelArgs Communicator::BaseArgs() const {
  executor::KernelArgs a{};
  a.win = win_;
  a.local = static_cast<char*>(local_);
  a.rank = rank_;
  a.lay = lay_;
  a.timeoutTicks = static_cast<uint64_t>(config_.timeoutMs) * ticksPerMs_;
  a.abortFlag = abortFlag_;
  a.status = status_;
  a.dc = dcDev_;
  a.seq = seqDev_;
  a.done = doneDev_;
  a.trace = nullptr;
  return a;
}

Result Communicator::OrderAfterPrevious(hipStream_t stream) {
  // Nothing touches the previous call's stream, which the caller may have destroyed since.
  if (launched_ > 0 && stream != lastStream_) {
    M2N_HIP(hipStreamWaitValue64(stream, doneDev_, launched_, hipStreamWaitValueGte, ~uint64_t{0}));
  }
  return Result::kSuccess;
}

Result Communicator::WaitLaunched() {
  if (launched_ == 0) return Result::kSuccess;
  if (!bindStream_) M2N_HIP(hipStreamCreateWithFlags(&bindStream_, hipStreamNonBlocking));
  M2N_HIP(
      hipStreamWaitValue64(bindStream_, doneDev_, launched_, hipStreamWaitValueGte, ~uint64_t{0}));
  M2N_HIP(hipStreamSynchronize(bindStream_));
  return Result::kSuccess;
}

Result Communicator::Launch(executor::KernelArgs a, const executor::InlineTable* inlineTable,
                            uint32_t blocks, bool anyGda, hipStream_t stream) {
  using namespace executor;
  if (debug_) {
    // 0xFF..: a block that never wrote its record shows as all ones.
    M2N_HIP(hipMemsetAsync(trace_, 0xFF, sizeof(uint64_t) * 4 * blocks, stream));
    a.trace = trace_;
    lastBlocks_ = blocks;
    lastTable_ = inlineTable ? 0 : reinterpret_cast<uintptr_t>(a.pairs);
  }
  const bool sdma = lay_.transport == kTransportSdma;
  if (inlineTable) {
    void (*const kernels[2][2][2])(KernelArgs, InlineTable) = {
        {{StagedInlineKernel<false, false, false>, StagedInlineKernel<false, false, true>},
         {StagedInlineKernel<false, true, false>, StagedInlineKernel<false, true, true>}},
        {{StagedInlineKernel<true, false, false>, StagedInlineKernel<true, false, true>},
         {StagedInlineKernel<true, true, false>, StagedInlineKernel<true, true, true>}}};
    hipLaunchKernelGGL(kernels[checksum_][sdma][anyGda], dim3(blocks), dim3(kBlockThreads), 0,
                       stream, a, *inlineTable);
  } else {
    void (*const kernels[2][2][2])(KernelArgs) = {
        {{StagedKernel<false, false, false>, StagedKernel<false, false, true>},
         {StagedKernel<false, true, false>, StagedKernel<false, true, true>}},
        {{StagedKernel<true, false, false>, StagedKernel<true, false, true>},
         {StagedKernel<true, true, false>, StagedKernel<true, true, true>}}};
    hipLaunchKernelGGL(kernels[checksum_][sdma][anyGda], dim3(blocks), dim3(kBlockThreads), 0,
                       stream, a);
  }
  M2N_HIP(hipGetLastError());
  launched_ += blocks;
  lastStream_ = stream;
  return Result::kSuccess;
}

Result Communicator::Submit(std::vector<Entry> entries, hipStream_t stream, bool grouped) {
  using namespace executor;
  if (!attached_)
    return Fail(Result::kInvalidUsage, "submit on a communicator that is not attached");
  opt::Observer* const observer = CurrentObserver();
  ScopedTrace trace(observer, TracePoint::kSubmit, "m2n", rank_);
  DeviceGuard guard(device_);
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  M2N_HIP(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) {
    return Fail(Result::kUnsupported, "M2N calls cannot be captured into a HIP graph");
  }

  LocalTiles tiles;
  tiles.src.reserve(entries.size());
  tiles.dst.reserve(entries.size());
  for (const Entry& e : entries) {
    tiles.src.push_back(e.src.data);
    tiles.dst.push_back(e.dst.data);
  }

  // This rank's streams. A grouped set is planned without balance state, so its
  // streams depend on the set alone: they are cached by its geometry key, and a call
  // on the same set as the previous grouped call skips even the key. Ungrouped calls
  // balance through balance_ (planner.hpp's cache contract): only their geometry is
  // cached, and owners are assigned on every call.
  std::shared_ptr<const ScheduleTemplate> tmpl;
  if (grouped && lastGroup_ && SameSet(entries, lastGroupSet_)) {
    tmpl = lastGroup_;
  } else {
    std::vector<planner::ReshardEntry> set;
    set.reserve(entries.size());
    for (Entry& e : entries) set.push_back({std::move(e.src.layout), std::move(e.dst.layout)});
    const std::string key = planner::GeometryKey(set, worldSize_);
    if (grouped) tmpl = templates_.Find(key);
    if (!tmpl) {
      ScopedTrace planTrace(observer, TracePoint::kPlan, "m2n", rank_);
      std::shared_ptr<const planner::SetGeometry> geometry = geometries_.Find(key);
      if (!geometry) {
        planner::Status s = planner::BuildGeometry(set, worldSize_, &geometry);
        if (!s.ok()) return FromStatus(s);
        geometries_.Insert(key, geometry);
      }
      planner::LogicalReshardPlan plan;
      planner::Status s =
          planner::AssignOwners(geometry, options_, grouped ? nullptr : &balance_, &plan);
      if (!s.ok()) return FromStatus(s);
      auto built = std::make_shared<ScheduleTemplate>();
      s = BuildScheduleTemplate(plan, rank_, built.get());
      if (!s.ok()) return FromStatus(s);
      tmpl = std::move(built);
      if (grouped) templates_.Insert(key, tmpl);
    }
    if (grouped) {
      lastGroupSet_ = std::move(set);
      lastGroup_ = tmpl;
    }
  }
  if (planner::Status s = CheckTiles(*tmpl, tiles); !s.ok()) return FromStatus(s);
  const ScheduleTemplate& t = *tmpl;
  if (t.pairs.empty()) return Result::kSuccess;  // nothing moves through this rank
  if (trace.enabled()) trace.SetBytes(StreamBytes(t));
  ScheduleParams params;
  if (Result r = CheckPairs(t, &params); r != Result::kSuccess) return r;
  const uint32_t blocks = params.blocks;
  const bool anyGda = params.anyGda;

  // The tables: PairDesc[pairs], then SegDesc[segments], placed on this call's tiles.
  const size_t pairBytes = RoundUp(t.pairs.size() * sizeof(PairDesc), 64);
  const size_t tableBytes = pairBytes + t.numSegments * sizeof(SegDesc);
  if (Result r = OrderAfterPrevious(stream); r != Result::kSuccess) return r;
  KernelArgs a = BaseArgs();
  a.segOffset = static_cast<uint32_t>(pairBytes);
  if (debug_) lastTableBytes_ = tableBytes;

  // A small table travels in the kernel's arguments: no upload, no events.
  if (tableBytes <= kInlineTableBytes) {
    InlineTable it;
    FillTable(t, params, tiles, reinterpret_cast<char*>(it.bytes), pairBytes);
    return Launch(a, &it, blocks, anyGda, stream);
  }

  // The next host slot, once the upload that last read it has passed.
  HostSlot& slot = hostSlots_[nextHostSlot_];
  nextHostSlot_ = (nextHostSlot_ + 1) % kHostSlots;
  if (slot.pending) {
    M2N_HIP(hipEventSynchronize(slot.uploaded));
    slot.pending = false;
  }
  if (tableBytes > slot.cap) {
    // hipHostFree waits for the device (milliseconds), so the old buffer retires and goes
    // where the device is idle anyway: Detach or the destructor.
    const size_t cap = std::max({RoundUp(tableBytes, 4096), 2 * slot.cap, size_t{64} << 10});
    void* grown = nullptr;
    M2N_HIP(hipHostMalloc(&grown, cap, hipHostMallocDefault));
    if (slot.host) retiredHost_.push_back(slot.host);
    slot.host = grown;
    slot.cap = cap;
  }
  if (!slot.uploaded) M2N_HIP(hipEventCreateWithFlags(&slot.uploaded, hipEventDisableTiming));
  FillTable(t, params, tiles, static_cast<char*>(slot.host), pairBytes);

  // The device table is reused: the upload comes after the previous call's kernel, which
  // read it (OrderAfterPrevious). Growing it waits for the device.
  if (tableBytes > tableCap_) {
    const size_t cap = std::max({RoundUp(tableBytes, 4096), 2 * tableCap_, size_t{64} << 10});
    M2N_HIP(hipDeviceSynchronize());
    if (tableDev_) M2N_HIP(hipFree(tableDev_));
    tableDev_ = nullptr;
    tableCap_ = 0;
    M2N_HIP(hipMalloc(&tableDev_, cap));
    tableCap_ = cap;
  }
  void* dev = tableDev_;
  hipError_t up = hipMemcpyAsync(dev, slot.host, tableBytes, hipMemcpyHostToDevice, stream);
  if (up == hipSuccess) up = hipEventRecord(slot.uploaded, stream);
  if (up != hipSuccess) {
    (void)hipDeviceSynchronize();  // nothing may still read the slot when it is refilled
    return Fail(Result::kSystemError, std::string("table upload: ") + hipGetErrorString(up));
  }
  slot.pending = true;
  a.pairs = static_cast<const PairDesc*>(dev);
  a.segs = reinterpret_cast<const SegDesc*>(static_cast<char*>(dev) + pairBytes);
  return Launch(a, nullptr, blocks, anyGda, stream);
}

Result Communicator::Prepare(std::vector<planner::ReshardEntry> set,
                             std::shared_ptr<const Plan>* out) {
  using namespace executor;
  if (!attached_) {
    return Fail(Result::kInvalidUsage, "Prepare on a communicator that is not attached");
  }
  if (!out) return Fail(Result::kInvalidArgument, "Prepare: null output");
  if (set.empty()) return Fail(Result::kInvalidArgument, "Prepare: an empty set");
  opt::Observer* const observer = CurrentObserver();
  ScopedTrace trace(observer, TracePoint::kPrepare, "m2n", rank_);
  // As for a group: owners are chosen within the set alone, so the plan depends on the
  // set only, and a grouped call on the same set shares its streams.
  const std::string key = planner::GeometryKey(set, worldSize_);
  std::shared_ptr<const ScheduleTemplate> tmpl = templates_.Find(key);
  if (!tmpl) {
    ScopedTrace planTrace(observer, TracePoint::kPlan, "m2n", rank_);
    std::shared_ptr<const planner::SetGeometry> geometry = geometries_.Find(key);
    if (!geometry) {
      planner::Status s = planner::BuildGeometry(set, worldSize_, &geometry);
      if (!s.ok()) return FromStatus(s);
      geometries_.Insert(key, geometry);
    }
    planner::LogicalReshardPlan plan;
    planner::Status s = planner::AssignOwners(geometry, options_, nullptr, &plan);
    if (!s.ok()) return FromStatus(s);
    auto built = std::make_shared<ScheduleTemplate>();
    s = BuildScheduleTemplate(plan, rank_, built.get());
    if (!s.ok()) return FromStatus(s);
    tmpl = std::move(built);
    templates_.Insert(key, tmpl);
  }
  auto p = std::make_shared<Plan>();
  if (!tmpl->pairs.empty()) {
    if (Result r = CheckPairs(*tmpl, &p->params_); r != Result::kSuccess) return r;
    p->blocks_ = p->params_.blocks;
    p->anyGda_ = p->params_.anyGda;
  }
  for (const PairSchedule& ps : tmpl->pairs) {
    (ps.role == kRoleSend ? p->sendBytes_ : p->recvBytes_) += ps.bytes;
  }
  trace.SetBytes(p->sendBytes_ + p->recvBytes_);
  p->comm_ = this;
  p->commSerial_ = serial_;
  p->groupFingerprint_ = view_.fingerprint;
  p->topologyEpoch_ = view_.topologyEpoch;
  p->set_ = std::move(set);
  p->tmpl_ = std::move(tmpl);
  *out = std::move(p);
  return Result::kSuccess;
}

Result Communicator::Bind(std::shared_ptr<const Plan> plan, const std::vector<const void*>& srcs,
                          const std::vector<void*>& dsts, Binding** out) {
  using namespace executor;
  if (!attached_) return Fail(Result::kInvalidUsage, "Bind on a communicator that is not attached");
  if (!plan || !out) return Fail(Result::kInvalidArgument, "Bind: null plan or output");
  ScopedTrace trace(CurrentObserver(), TracePoint::kBind, "m2n", rank_);
  if (plan->comm_ != this || plan->commSerial_ != serial_) {
    return Fail(Result::kInvalidArgument, "Bind: the plan was prepared on another communicator");
  }
  if (plan->topologyEpoch_ != view_.topologyEpoch) {
    return Fail(Result::kInvalidArgument,
                "Bind: the plan was prepared at topology epoch " +
                    std::to_string(plan->topologyEpoch_) + ", and the communicator is at " +
                    std::to_string(view_.topologyEpoch) + "; prepare it again");
  }
  if (srcs.size() != plan->size() || dsts.size() != plan->size()) {
    return Fail(Result::kInvalidArgument, "Bind: tiles for " + std::to_string(srcs.size()) +
                                              " sources and " + std::to_string(dsts.size()) +
                                              " destinations, the plan has " +
                                              std::to_string(plan->size()) + " entries");
  }
  const ScheduleTemplate& t = *plan->tmpl_;
  LocalTiles tiles;
  tiles.src = srcs;
  tiles.dst = dsts;
  if (planner::Status s = CheckTiles(t, tiles); !s.ok()) return FromStatus(s);
  auto b = std::make_unique<Binding>();
  b->plan = plan;
  if (!t.pairs.empty()) {
    const size_t pairBytes = RoundUp(t.pairs.size() * sizeof(PairDesc), 64);
    const size_t tableBytes = pairBytes + t.numSegments * sizeof(SegDesc);
    std::vector<uint64_t> host((tableBytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    FillTable(t, plan->params_, tiles, reinterpret_cast<char*>(host.data()), pairBytes);
    trace.SetBytes(tableBytes);
    DeviceGuard guard(device_);
    // On a stream of its own that waits for no other: the table is new memory that no
    // kernel reads yet, and a copy on the null stream would wait for this rank's work in
    // flight, which may be waiting for its peers.
    if (!bindStream_) M2N_HIP(hipStreamCreateWithFlags(&bindStream_, hipStreamNonBlocking));
    M2N_HIP(hipMalloc(&b->table, tableBytes));
    hipError_t e =
        hipMemcpyAsync(b->table, host.data(), tableBytes, hipMemcpyHostToDevice, bindStream_);
    if (e == hipSuccess) e = hipStreamSynchronize(bindStream_);
    if (e != hipSuccess) {
      (void)hipFree(b->table);
      return Fail(Result::kSystemError, std::string("binding upload: ") + hipGetErrorString(e));
    }
    b->tableBytes = tableBytes;
    b->pairBytes = static_cast<uint32_t>(pairBytes);
  }
  Binding* raw = b.get();
  bindings_.emplace(raw, std::move(b));
  *out = raw;
  return Result::kSuccess;
}

Result Communicator::Execute(Binding* binding, hipStream_t stream) {
  using namespace executor;
  if (!attached_) {
    return Fail(Result::kInvalidUsage, "Execute on a communicator that is not attached");
  }
  if (tGroupDepth > 0) {
    return Fail(Result::kInvalidUsage,
                "Execute inside a group: a bound plan is one set already; execute it outside");
  }
  const auto it = bindings_.find(binding);
  if (it == bindings_.end()) {
    return Fail(Result::kInvalidArgument, "Execute: not a live binding of this communicator");
  }
  const Binding& b = *it->second;
  const Plan& p = *b.plan;
  if (p.blocks_ == 0) return Result::kSuccess;  // nothing moves through this rank
  ScopedTrace trace(CurrentObserver(), TracePoint::kSubmit, "m2n", rank_);
  trace.SetBytes(p.sendBytes_ + p.recvBytes_);
  DeviceGuard guard(device_);
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  M2N_HIP(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) {
    return Fail(Result::kUnsupported, "M2N calls cannot be captured into a HIP graph");
  }
  if (Result r = OrderAfterPrevious(stream); r != Result::kSuccess) return r;
  KernelArgs a = BaseArgs();
  a.pairs = static_cast<const PairDesc*>(b.table);
  a.segs = reinterpret_cast<const SegDesc*>(static_cast<const char*>(b.table) + b.pairBytes);
  a.segOffset = b.pairBytes;
  if (debug_) lastTableBytes_ = b.tableBytes;
  return Launch(a, nullptr, p.blocks_, p.anyGda_, stream);
}

Result Communicator::Unbind(Binding* binding) {
  const auto it = bindings_.find(binding);
  if (it == bindings_.end()) {
    if (!attached_) return Result::kSuccess;  // Detach released every binding
    return Fail(Result::kInvalidArgument, "Unbind: not a live binding of this communicator");
  }
  DeviceGuard guard(device_);
  // Calls run one after another (OrderAfterPrevious), so the end of every kernel launched
  // so far covers every execution of this binding.
  if (Result r = WaitLaunched(); r != Result::kSuccess) return r;
  if (it->second->table) M2N_HIP(hipFree(it->second->table));
  bindings_.erase(it);
  return Result::kSuccess;
}

Result Communicator::Check() {
  using namespace executor;
  DeviceGuard guard(device_);
  DeviceStatus st{};
  M2N_HIP(hipMemcpy(&st, status_, sizeof(st), hipMemcpyDeviceToHost));
  if (debug_ && lastBlocks_) {
    int abort = 0;
    M2N_HIP(hipMemcpy(&abort, abortFlag_, sizeof(abort), hipMemcpyDeviceToHost));
    std::vector<uint64_t> t(4 * static_cast<size_t>(lastBlocks_));
    M2N_HIP(hipMemcpy(t.data(), trace_, sizeof(uint64_t) * t.size(), hipMemcpyDeviceToHost));
    int shown = 0;
    for (uint32_t b = 0; b < lastBlocks_; ++b) {
      const uint64_t* r = &t[4 * b];
      const bool unwritten = r[0] == ~0ull;
      if (!unwritten && (r[0] & 0xffff) == 0 && r[1] == r[2]) continue;
      if (shown++ == 0) {
        fprintf(stderr, "[m2n rank %d] check: abort flag %d, status error %d; last table %p+%zu\n",
                rank_, abort, st.error, reinterpret_cast<void*>(lastTable_), lastTableBytes_);
      }
      if (unwritten) {
        fprintf(stderr, "[m2n rank %d]   block %u: no trace record\n", rank_, b);
      } else {
        fprintf(stderr,
                "[m2n rank %d]   block %u: %s peer %llu ch %llu stopped (reason %llu) after %llu "
                "of %llu chunks, value %llu\n",
                rank_, b, (r[0] >> 56) == kRoleSend ? "send" : "recv",
                (unsigned long long)((r[0] >> 32) & 0xffffff),
                (unsigned long long)((r[0] >> 16) & 0xffff), (unsigned long long)(r[0] & 0xffff),
                (unsigned long long)r[2], (unsigned long long)r[1], (unsigned long long)r[3]);
      }
    }
    if (abort && st.error == kDevOk) {
      fprintf(stderr, "[m2n rank %d] check: ABORT FLAG SET WITH NO RECORDED FAILURE\n", rank_);
    }
  }
  if (st.error == kDevOk) return Result::kSuccess;
  const bool sending = st.role == kRoleSend;
  std::string what = "rank " + std::to_string(rank_) +
                     (sending ? " sending to" : " receiving from") + " rank " +
                     std::to_string(st.peer) + ", channel " + std::to_string(st.channel) +
                     ", chunk " + std::to_string(st.seq) + ": ";
  if (st.error == kDevTimeout) {
    what += std::string("timed out waiting for the ") + (sending ? "credit" : "chunk") +
            " (counter at " + std::to_string(st.got) + ")";
  } else if (st.error == kDevBadPayload) {
    what += "payload checksum mismatch (first zero 16-byte unit at payload byte " +
            (st.got == ~0ull ? std::string("none") : std::to_string(st.got)) + ")";
  } else {
    what += "stale or short chunk (tag " + std::to_string(st.got) + ")";
  }
  return Fail(Result::kRemoteError, what);
}

Result GroupStart() {
  ++tGroupDepth;
  return Result::kSuccess;
}

Result GroupEnd() {
  if (tGroupDepth == 0) return Fail(Result::kInvalidUsage, "GroupEnd without GroupStart");
  if (--tGroupDepth > 0) return Result::kSuccess;  // nested groups flatten into the outer one
  std::vector<Pending> pending;
  pending.swap(tPending);
  std::vector<Communicator*> order;
  for (const Pending& p : pending) {
    if (std::find(order.begin(), order.end(), p.comm) == order.end()) order.push_back(p.comm);
  }
  // Each pending entry goes to exactly one Submit, so it is moved, not copied.
  // One set per communicator, in the order of their first call.
  for (Communicator* c : order) {
    std::vector<Communicator::Entry> entries;
    hipStream_t stream = nullptr;
    for (Pending& p : pending) {
      if (p.comm != c) continue;
      if (entries.empty()) {
        stream = p.stream;
      } else if (p.stream != stream) {
        return Fail(Result::kUnsupported,
                    "a group's calls on one communicator must share a stream");
      }
      entries.push_back(std::move(p.entry));
    }
    Result r = c->Submit(std::move(entries), stream, /*grouped=*/true);
    if (r != Result::kSuccess) return r;
  }
  return Result::kSuccess;
}

Result GroupAbort() {
  if (tGroupDepth == 0) return Fail(Result::kInvalidUsage, "GroupAbort without GroupStart");
  tGroupDepth = 0;
  tPending.clear();
  return Result::kSuccess;
}

}  // namespace mori::m2n
