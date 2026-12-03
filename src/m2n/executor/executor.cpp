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
#include <string>

#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/executor/staged_kernel.hpp"

namespace mori::m2n {

namespace {

using executor::DeviceStatus;
using executor::KernelArgs;
using executor::PairDesc;
using executor::PairSchedule;
using executor::SegDesc;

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
  return Fail(s.code == planner::StatusCode::kUnsupported ? Result::kUnsupported
                                                          : Result::kInvalidArgument,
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

const char* LastError() { return tLastError.c_str(); }

Result Communicator::Attach(mori::cco::ccoComm* comm, int rank, int worldSize,
                            const Config& config, std::unique_ptr<Communicator>* out) {
  using namespace executor;
  if (!comm || !out) return Fail(Result::kInvalidArgument, "Attach: null communicator or output");
  if (worldSize < 1 || rank < 0 || rank >= worldSize) {
    return Fail(Result::kInvalidArgument,
                "Attach: rank " + std::to_string(rank) + " of " + std::to_string(worldSize));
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
  if (tGroupDepth > 0) return Fail(Result::kInvalidUsage, "Attach inside a group");

  std::unique_ptr<Communicator> c(new Communicator());
  c->comm_ = comm;
  c->rank_ = rank;
  c->worldSize_ = worldSize;
  c->config_ = config;
  M2N_HIP(hipGetDevice(&c->device_));

  WindowLayout& L = c->lay_;
  L.chunkBytes = config.chunkBytes;
  L.slotStride = kSlotHeaderBytes + config.chunkBytes;
  L.slots = config.slots;
  L.channels = config.channels;
  L.worldSize = worldSize;
  const uint64_t counters =
      static_cast<uint64_t>(worldSize) * static_cast<uint64_t>(config.channels) *
      static_cast<uint64_t>(config.slots);
  L.readyBase = counters * L.slotStride;
  L.creditBase = L.readyBase + counters * sizeof(uint64_t);
  L.totalBytes = RoundUp(L.creditBase + counters * sizeof(uint64_t), 2ull << 20);

  if (mori::cco::ccoWindowRegister(comm, L.totalBytes, &c->win_, &c->local_) != 0) {
    return Fail(Result::kSystemError,
                "ccoWindowRegister of " + std::to_string(L.totalBytes) + " bytes failed");
  }
  M2N_HIP(hipMemset(c->local_, 0, L.totalBytes));
  M2N_HIP(hipDeviceSynchronize());

  mori::cco::ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.gdaConnectionType = mori::cco::CCO_GDA_CONNECTION_NONE;  // same-node pairs only for now
  if (mori::cco::ccoDevCommCreate(comm, &reqs, &c->dc_) != 0) {
    return Fail(Result::kSystemError, "ccoDevCommCreate failed");
  }
  if (c->dc_.rank != rank || c->dc_.worldSize != worldSize) {
    return Fail(Result::kInvalidArgument,
                "the communicator is rank " + std::to_string(c->dc_.rank) + " of " +
                    std::to_string(c->dc_.worldSize) + ", not " + std::to_string(rank) +
                    " of " + std::to_string(worldSize));
  }
  c->options_.ranksPerNode = c->dc_.lsaSize;

  int clockKhz = 0;
  M2N_HIP(hipDeviceGetAttribute(&c->numCus_, hipDeviceAttributeMultiprocessorCount, c->device_));
  M2N_HIP(hipDeviceGetAttribute(&clockKhz, hipDeviceAttributeWallClockRate, c->device_));
  if (clockKhz > 0) c->ticksPerMs_ = static_cast<uint64_t>(clockKhz);
  M2N_HIP(hipMalloc(&c->abortFlag_, sizeof(int)));
  M2N_HIP(hipMemset(c->abortFlag_, 0, sizeof(int)));
  M2N_HIP(hipMalloc(&c->status_, sizeof(DeviceStatus)));
  M2N_HIP(hipMemset(c->status_, 0, sizeof(DeviceStatus)));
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
  Reclaim(/*wait=*/true);
  // No peer may still write into this window, nor read the ones released below.
  if (mori::cco::ccoBarrierAll(comm_) != 0) {
    return Fail(Result::kSystemError, "ccoBarrierAll failed");
  }
  mori::cco::ccoDevCommDestroy(comm_, &dc_);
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
  Reclaim(/*wait=*/true);
  if (abortFlag_) (void)hipFree(abortFlag_);
  if (status_) (void)hipFree(status_);
}

void Communicator::Reclaim(bool wait) {
  while (!inFlight_.empty()) {
    InFlight& f = inFlight_.front();
    if (!f.done) {
      // A submission that failed before recording its event: its upload may have
      // been enqueued, so the buffer goes only once the device is idle.
      if (!wait) break;
      (void)hipDeviceSynchronize();
    } else if (wait) {
      (void)hipEventSynchronize(f.done);
    } else if (hipEventQuery(f.done) != hipSuccess) {
      break;
    }
    if (f.done) (void)hipEventDestroy(f.done);
    (void)hipHostFree(f.host);
    inFlight_.pop_front();
  }
}

Result Communicator::Reshard(const DistTensor& src, const DistTensor& dst, hipStream_t stream) {
  if (!attached_) return Fail(Result::kInvalidUsage, "Reshard on a communicator that is not attached");
  if (tGroupDepth > 0) {
    tPending.push_back({this, {src, dst}, stream});
    return Result::kSuccess;
  }
  return Submit({{src, dst}}, stream, /*grouped=*/false);
}

Result Communicator::Submit(const std::vector<Entry>& entries, hipStream_t stream, bool grouped) {
  using namespace executor;
  if (!attached_) return Fail(Result::kInvalidUsage, "submit on a communicator that is not attached");
  DeviceGuard guard(device_);
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  M2N_HIP(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) {
    return Fail(Result::kUnsupported, "M2N calls cannot be captured into a HIP graph");
  }
  Reclaim(/*wait=*/false);

  std::vector<planner::ReshardEntry> set;
  LocalTiles tiles;
  set.reserve(entries.size());
  for (const Entry& e : entries) {
    set.push_back({e.src.layout, e.dst.layout});
    tiles.src.push_back(e.src.data);
    tiles.dst.push_back(e.dst.data);
  }

  // The geometry is cached; owners are assigned on every call, since ungrouped
  // calls balance through balance_ (planner.hpp's cache contract).
  const std::string key = planner::GeometryKey(set, worldSize_);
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

  std::vector<PairSchedule> pairs;
  s = BuildSchedule(plan, rank_, tiles, &pairs);
  if (!s.ok()) return FromStatus(s);
  if (pairs.empty()) return Result::kSuccess;  // nothing moves through this rank

  for (const PairSchedule& ps : pairs) {
    const int lsa = ps.peer - dc_.myNodeStart;
    if (lsa < 0 || lsa >= dc_.lsaSize) {
      return Fail(Result::kUnsupported,
                  "rank " + std::to_string(rank_) + " and rank " + std::to_string(ps.peer) +
                      " are on different nodes; this version moves bytes within a node only");
    }
  }
  const int channels = config_.channels;
  const uint64_t blocks = static_cast<uint64_t>(pairs.size()) * static_cast<uint64_t>(channels);
  if (blocks > static_cast<uint64_t>(numCus_)) {
    return Fail(Result::kUnsupported,
                std::to_string(pairs.size()) + " pair streams x " + std::to_string(channels) +
                    " channels need " + std::to_string(blocks) +
                    " resident blocks, more than this GPU's " + std::to_string(numCus_) +
                    " CUs; attach with fewer channels");
  }

  // The tables: PairDesc[pairs], then SegDesc[segments], in one upload.
  size_t numSegs = 0;
  for (const PairSchedule& ps : pairs) numSegs += ps.segments.size();
  if (numSegs > UINT32_MAX) return Fail(Result::kUnsupported, "too many segments in one call");
  const size_t pairBytes = RoundUp(pairs.size() * sizeof(PairDesc), 64);
  const size_t tableBytes = pairBytes + numSegs * sizeof(SegDesc);
  void* host = nullptr;
  M2N_HIP(hipHostMalloc(&host, tableBytes, hipHostMallocDefault));
  inFlight_.push_back({host, nullptr});  // freed once the event below has passed
  PairDesc* hp = static_cast<PairDesc*>(host);
  SegDesc* hs = reinterpret_cast<SegDesc*>(static_cast<char*>(host) + pairBytes);
  uint32_t seg = 0;
  for (size_t i = 0; i < pairs.size(); ++i) {
    const PairSchedule& ps = pairs[i];
    PairDesc d{};
    d.peer = ps.peer;
    d.peerLsa = ps.peer - dc_.myNodeStart;
    d.role = ps.role;
    d.segBegin = seg;
    for (const SegDesc& sd : ps.segments) hs[seg++] = sd;
    d.segEnd = seg;
    d.bytes = ps.bytes;
    d.chunks = (ps.bytes + lay_.chunkBytes - 1) / lay_.chunkBytes;
    // Both ends count the same chunks per (pair, channel), so their sequence
    // numbers agree without exchanging anything.
    std::vector<uint64_t>& seqs = (ps.role == kRoleSend ? sendSeq_ : recvSeq_)[ps.peer];
    if (seqs.empty()) seqs.assign(kMaxChannels, 0);
    for (int ch = 0; ch < channels; ++ch) {
      d.seqBase[ch] = seqs[ch];
      seqs[ch] += ChannelChunks(d.chunks, channels, ch);
    }
    hp[i] = d;
  }

  void* dev = nullptr;
  M2N_HIP(hipMallocAsync(&dev, tableBytes, stream));
  M2N_HIP(hipMemcpyAsync(dev, host, tableBytes, hipMemcpyHostToDevice, stream));
  KernelArgs a{};
  a.win = win_;
  a.local = static_cast<char*>(local_);
  a.rank = rank_;
  a.lay = lay_;
  a.pairs = static_cast<const PairDesc*>(dev);
  a.segs = reinterpret_cast<const SegDesc*>(static_cast<char*>(dev) + pairBytes);
  a.timeoutTicks = static_cast<uint64_t>(config_.timeoutMs) * ticksPerMs_;
  a.abortFlag = abortFlag_;
  a.status = status_;
  hipLaunchKernelGGL(StagedLsaKernel, dim3(static_cast<uint32_t>(blocks)), dim3(kBlockThreads), 0,
                     stream, a);
  M2N_HIP(hipGetLastError());
  M2N_HIP(hipFreeAsync(dev, stream));
  hipEvent_t done = nullptr;
  M2N_HIP(hipEventCreateWithFlags(&done, hipEventDisableTiming));
  M2N_HIP(hipEventRecord(done, stream));
  inFlight_.back().done = done;
  return Result::kSuccess;
}

Result Communicator::Check() {
  using namespace executor;
  DeviceGuard guard(device_);
  DeviceStatus st{};
  M2N_HIP(hipMemcpy(&st, status_, sizeof(st), hipMemcpyDeviceToHost));
  if (st.error == kDevOk) return Result::kSuccess;
  const bool sending = st.role == kRoleSend;
  std::string what = "rank " + std::to_string(rank_) + (sending ? " sending to" : " receiving from") +
                     " rank " + std::to_string(st.peer) + ", channel " +
                     std::to_string(st.channel) + ", chunk " + std::to_string(st.seq) + ": ";
  if (st.error == kDevTimeout) {
    what += std::string("timed out waiting for the ") + (sending ? "credit" : "chunk") +
            " (counter at " + std::to_string(st.got) + ")";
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
  // One set per communicator, in the order of their first call.
  for (Communicator* c : order) {
    std::vector<Communicator::Entry> entries;
    hipStream_t stream = nullptr;
    for (const Pending& p : pending) {
      if (p.comm != c) continue;
      if (entries.empty()) {
        stream = p.stream;
      } else if (p.stream != stream) {
        return Fail(Result::kUnsupported, "a group's calls on one communicator must share a stream");
      }
      entries.push_back(p.entry);
    }
    Result r = c->Submit(entries, stream, /*grouped=*/true);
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
