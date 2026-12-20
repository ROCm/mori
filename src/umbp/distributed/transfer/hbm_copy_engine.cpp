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
#include "umbp/distributed/transfer/hbm_copy_engine.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/utils/hip_drain.hpp"
#include "mori/utils/mori_log.hpp"
#include "umbp/common/device_copy.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/distributed/transfer/restore_scheduler.h"

namespace mori::umbp {

namespace {

inline bool IsGpu(const TransferRef& r) { return r.loc == mori::io::MemoryLocationType::GPU; }

// The copy kind is a function of the PAIR, like engine selection itself.
// Spelled explicitly rather than relying on hipMemcpyDefault + unified
// addressing so a mis-registered endpoint (loc=GPU on host memory, say) fails
// loudly at the copy instead of silently taking a slower inferred path.
inline hipMemcpyKind KindFor(const TransferRef& src, const TransferRef& dst) {
  const bool s = IsGpu(src);
  const bool d = IsGpu(dst);
  if (s && d) return hipMemcpyDeviceToDevice;
  if (s) return hipMemcpyDeviceToHost;
  if (d) return hipMemcpyHostToDevice;
  return hipMemcpyHostToHost;  // unreachable: CanHandle requires one GPU side.
}

// ---------------------------------------------------------------------------
//  Gather fast path
//
//  A plan that decomposed into many small segments is the case hipMemcpy is
//  worst at: each call costs a fixed submission (~5.4 us with 8 ranks active)
//  that a 4 KiB copy cannot amortize.  One kernel doing all of them measures
//  ~0.57 us per fragment and is flat in fragment size — see the rationale on
//  LaunchDeviceGather.  Above roughly 128 KiB per fragment the copy engine wins
//  again, because one large hipMemcpyAsync already amortizes its own
//  submission.
//
//  This is what makes ranged I/O worth having on a GPU caller: reading one
//  layer out of page-granular objects is exactly "dozens of small strided
//  fragments", and it is why device_gather moved out of the DRAM tier into
//  common/ (upstream 93f2998a).
// ---------------------------------------------------------------------------

// Staging each prewarmed stream starts with.  A long prefix read across every
// layer reaches 8192 fragments; a bigger batch regrows its stream's staging.
constexpr size_t kPrewarmGatherFragments = 8192;
// Large enough that hipMemcpy uses a copy engine rather than a CPU write.
constexpr size_t kPrewarmCopyBytes = 4ULL << 20;

// Mirrors device_gather.hip's kVectorBytes.  Used ONLY to report, in debug
// mode, whether a segment would take the kernel's uint4 fast path or fall to
// its byte loop; it never affects a copy.  If the kernel's vector width ever
// changes, this becomes a reporting inaccuracy, not a correctness bug.
constexpr size_t kVectorBytes = 16;

// ---------------------------------------------------------------------------
//  Debug mode  (UMBP_HBM_COPY_DEBUG=1)
//
//  Turns this engine into an instrument.  For every batch it reports which of
//  the two paths carried it, why the other one declined, the exact segment
//  geometry needed to rebuild the case in a unit test, and the bandwidth
//  ACTUALLY achieved.
//
//  On measurement honesty: the per-fragment costs quoted in device_gather.h
//  (~0.57 us, "flat across fragment sizes from 8 KiB to 221 KiB") are host-side
//  submission costs, not data-movement costs -- a figure that is flat across a
//  27x size range cannot be a bandwidth.  So dividing bytes by it overstates
//  throughput badly.  What is timed here instead is launch-to-completion, and
//  both paths are already synchronous at this point -- the gather bucket does
//  its own hipStreamSynchronize, and the fallback loop uses blocking hipMemcpy
//  -- so enabling debug adds clock reads and logging but imposes NO extra
//  synchronization and does not itself change which path runs.
//
//  Knobs (all read once, on first use):
//    UMBP_HBM_COPY_DEBUG=1            enable
//    UMBP_HBM_COPY_DEBUG_SAMPLE=N     emit a per-call line every Nth call (1)
//    UMBP_HBM_COPY_DEBUG_FRAGMENTS=N  per-call segment detail lines (16; 0=off)
//    UMBP_HBM_COPY_DEBUG_SUMMARY_SEC=N cumulative rollup cadence (10; 0=off)
//
//  Sampling exists because a serving run calls this millions of times; the
//  rollup is what you read for a bandwidth answer, the per-call lines are what
//  you read to build the reproducer.
// ---------------------------------------------------------------------------

bool DebugEnvFlag(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  const std::string text(value);
  return text != "0" && text != "off" && text != "false";
}

size_t DebugEnvSize(const char* name, size_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || parsed > std::numeric_limits<size_t>::max()) return fallback;
  return static_cast<size_t>(parsed);
}

bool DebugEnabled() {
  static const bool enabled = DebugEnvFlag("UMBP_HBM_COPY_DEBUG", false);
  return enabled;
}

size_t DebugSampleEvery() {
  static const size_t n = std::max<size_t>(DebugEnvSize("UMBP_HBM_COPY_DEBUG_SAMPLE", 1), 1);
  return n;
}

size_t DebugMaxSegments() {
  static const size_t n = DebugEnvSize("UMBP_HBM_COPY_DEBUG_FRAGMENTS", 16);
  return n;
}

size_t DebugSummarySeconds() {
  static const size_t n = DebugEnvSize("UMBP_HBM_COPY_DEBUG_SUMMARY_SEC", 10);
  return n;
}

bool StripedRestoreEnabled() {
  static const bool enabled = [] {
    const char* policy = std::getenv("UMBP_HBM_RESTORE_SCHEDULER");
    if (policy == nullptr || std::string(policy) == "off") return false;
    if (std::string(policy) == "round_robin") return true;
    MORI_UMBP_WARN("Unsupported UMBP_HBM_RESTORE_SCHEDULER '{}'; using native restores", policy);
    return false;
  }();
  return enabled;
}

size_t RestoreChunkBytes() {
  static const size_t bytes = DebugEnvSize("UMBP_HBM_RESTORE_CHUNK_BYTES", 128ULL << 20);
  return bytes;
}

// One counter for the whole engine, so sampling thins the combined stream
// rather than letting a rarely-taken path go unseen behind a common one.
bool DebugSampleThisCall() {
  static std::atomic<uint64_t> counter{0};
  return (counter.fetch_add(1, std::memory_order_relaxed) % DebugSampleEvery()) == 0;
}

const char* KindName(hipMemcpyKind kind) {
  switch (kind) {
    case hipMemcpyHostToDevice:
      return "H2D";
    case hipMemcpyDeviceToHost:
      return "D2H";
    case hipMemcpyDeviceToDevice:
      return "D2D";
    case hipMemcpyHostToHost:
      return "H2H";
    default:
      return "?";
  }
}

inline double Seconds(std::chrono::steady_clock::time_point start,
                      std::chrono::steady_clock::time_point end) {
  return std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
}

inline double GiBps(double bytes, double seconds) {
  if (seconds <= 0.0) return 0.0;
  return (bytes / seconds) / static_cast<double>(1ULL << 30);
}

// The three ways a plan can be copied.
enum class CopyPath { kGather, kHsa, kHipMemcpy };

// Cumulative per-path totals.  A serving run's per-call numbers are noisy and
// bimodal (a cold page fault dwarfs a warm copy), so the aggregate is the one
// worth quoting.
class DebugStats {
 public:
  void Record(CopyPath path, uint64_t segments, double bytes, double seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    Totals& t = path == CopyPath::kGather ? gather_ : path == CopyPath::kHsa ? hsa_ : memcpy_;
    t.calls += 1;
    t.segments += segments;
    t.bytes += bytes;
    t.seconds += seconds;
    ReportIfDueLocked();
  }

 private:
  struct Totals {
    uint64_t calls = 0;
    uint64_t segments = 0;
    double bytes = 0.0;
    double seconds = 0.0;
  };

  void ReportIfDueLocked() {
    const size_t cadence = DebugSummarySeconds();
    if (cadence == 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (Seconds(last_report_, now) < static_cast<double>(cadence)) return;
    last_report_ = now;
    MORI_UMBP_INFO(
        "[HbmCopyEngine][dbg] SUMMARY gather[calls={} segs={} bytes={:.3f}GiB busy={:.3f}s "
        "mean_seg={}B agg={:.3f}GiB/s] hsa[calls={} segs={} bytes={:.3f}GiB busy={:.3f}s "
        "mean_seg={}B agg={:.3f}GiB/s] hipMemcpy[calls={} segs={} bytes={:.3f}GiB busy={:.3f}s "
        "mean_seg={}B agg={:.3f}GiB/s]",
        gather_.calls, gather_.segments, gather_.bytes / static_cast<double>(1ULL << 30),
        gather_.seconds, gather_.segments ? gather_.bytes / gather_.segments : 0.0,
        GiBps(gather_.bytes, gather_.seconds), hsa_.calls, hsa_.segments,
        hsa_.bytes / static_cast<double>(1ULL << 30), hsa_.seconds,
        hsa_.segments ? hsa_.bytes / hsa_.segments : 0.0, GiBps(hsa_.bytes, hsa_.seconds),
        memcpy_.calls, memcpy_.segments, memcpy_.bytes / static_cast<double>(1ULL << 30),
        memcpy_.seconds, memcpy_.segments ? memcpy_.bytes / memcpy_.segments : 0.0,
        GiBps(memcpy_.bytes, memcpy_.seconds));
  }

  std::mutex mutex_;
  Totals gather_;
  Totals hsa_;
  Totals memcpy_;
  std::chrono::steady_clock::time_point last_report_ = std::chrono::steady_clock::now();
};

DebugStats& Stats() {
  // Never destroyed: worker threads can still be copying during static
  // teardown, same reasoning as the gather streams.
  static DebugStats* stats = new DebugStats();
  return *stats;
}

// Everything a unit test needs to rebuild this exact copy: the direction, the
// device, the two base pointers (for alignment), and the segment geometry.
void LogPlanGeometry(const char* path, size_t plan_index, const TransferPlan& plan, int device_id) {
  const size_t limit = DebugMaxSegments();
  if (limit == 0) return;
  const auto src_addr = reinterpret_cast<uintptr_t>(plan.src.host_ptr);
  const auto dst_addr = reinterpret_cast<uintptr_t>(plan.dst.host_ptr);
  MORI_UMBP_INFO(
      "[HbmCopyEngine][dbg]   {} plan={} kind={} dev={} src_base={:#x} dst_base={:#x} "
      "src_loc={} dst_loc={} src_dev={} dst_dev={} src_size={} dst_size={} segs={} tags={}",
      path, plan_index, KindName(KindFor(plan.src, plan.dst)), device_id, src_addr, dst_addr,
      static_cast<int>(plan.src.loc), static_cast<int>(plan.dst.loc), plan.src.device,
      plan.dst.device, plan.src.size, plan.dst.size, plan.sizes.size(), plan.tags.size());
  const size_t shown = std::min(limit, plan.sizes.size());
  for (size_t i = 0; i < shown; ++i) {
    // vec16 reports whether the kernel's uint4 fast path applies to this
    // segment; a single unaligned segment drops it to the byte loop.
    const uintptr_t mask = (src_addr + plan.src_offsets[i]) | (dst_addr + plan.dst_offsets[i]) |
                           static_cast<uintptr_t>(plan.sizes[i]);
    MORI_UMBP_INFO("[HbmCopyEngine][dbg]     seg[{}] src_off={} dst_off={} bytes={} vec16={}", i,
                   plan.src_offsets[i], plan.dst_offsets[i], plan.sizes[i],
                   (mask & (kVectorBytes - 1)) == 0 ? 1 : 0);
  }
  if (plan.sizes.size() > shown) {
    MORI_UMBP_INFO("[HbmCopyEngine][dbg]     ... {} more segs", plan.sizes.size() - shown);
  }
}

// Non-blocking gather streams, pooled per device and lent to one gather at a
// time, so concurrent copies still run on separate streams.  They are not tied
// to the calling thread: the standalone server calls Submit from gRPC's sync
// pool, which retires and spawns threads under load, and every HIP stream holds
// ~6.4 MiB of device memory for its kernarg pool.  Kept per thread, they leaked
// until the GPU was full and stream creation failed (which HIP 7.2 turns into a
// segfault).  A device's pool grows only to its peak number of concurrent
// gathers, or, once a cap is set, to the cap: past it a gather waits for a
// stream instead of creating one, because creating one allocates device
// memory, and with the GPU full that can stall for seconds.  Never destroyed:
// worker threads can still be copying during static teardown.
class GatherStreamPool {
 public:
  static GatherStreamPool& Instance() {
    static GatherStreamPool* pool = new GatherStreamPool();
    return *pool;
  }

  // Streams per device; 0, the default, means no cap.
  void SetCap(size_t cap) {
    std::lock_guard<std::mutex> lock(mutex_);
    cap_ = cap;
  }

  // The current device must already be `device_id`.  nullptr if no stream is
  // free and a new one cannot be created.
  hipStream_t Acquire(int device_id) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      Device& device = devices_[device_id];
      device.returned.wait(lock,
                           [&] { return !device.idle.empty() || cap_ == 0 || device.live < cap_; });
      if (!device.idle.empty()) {
        hipStream_t stream = device.idle.back();
        device.idle.pop_back();
        return stream;
      }
      ++device.live;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
      (void)hipGetLastError();
      Discard(device_id);
      return nullptr;
    }
    created_.fetch_add(1, std::memory_order_relaxed);
    return stream;
  }

  void Release(int device_id, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    Device& device = devices_[device_id];
    device.idle.push_back(stream);
    device.returned.notify_one();
  }

  // For an acquired stream that will not be released.
  void Discard(int device_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    Device& device = devices_[device_id];
    --device.live;
    device.returned.notify_one();
  }

  uint64_t Created() const { return created_.load(std::memory_order_relaxed); }

 private:
  struct Device {
    std::vector<hipStream_t> idle;
    size_t live = 0;  // created and not discarded
    std::condition_variable returned;
  };
  std::mutex mutex_;
  std::map<int, Device> devices_;
  size_t cap_ = 0;
  std::atomic<uint64_t> created_{0};
};

// Latches on the first gather failure and never tries again.  A kernel that
// cannot launch here will not start working later, and the fallback is always
// available, so one failed launch should not cost every later batch a retry.
std::atomic<bool>& GatherDisabled() {
  static std::atomic<bool> disabled{false};
  return disabled;
}

// Whether work running on `kernel_device` (a kernel, or a copy on its engine)
// may dereference memory that lives on `other`. Peer access makes it so, for
// ordinary and VMM allocations alike and for a buffer another process shared
// over IPC. It has a direction: access from A to B is not access from B to A.
// It is enabled once per ordered pair, the first time a copy between the two
// GPUs comes up, and the answer is kept; a pair without it keeps hipMemcpy.
bool PeerAccessReady(int kernel_device, int other) {
  static std::mutex* mutex = new std::mutex();
  static auto* ready = new std::map<std::pair<int, int>, bool>();
  std::lock_guard<std::mutex> lock(*mutex);
  const auto key = std::make_pair(kernel_device, other);
  auto found = ready->find(key);
  if (found != ready->end()) return found->second;
  bool ok = false;
  int previous = -1;
  (void)hipGetDevice(&previous);
  if (hipSetDevice(kernel_device) == hipSuccess) {
    int can = 0;
    if (hipDeviceCanAccessPeer(&can, kernel_device, other) == hipSuccess && can != 0) {
      const hipError_t status = hipDeviceEnablePeerAccess(other, 0);
      ok = status == hipSuccess || status == hipErrorPeerAccessAlreadyEnabled;
    }
  }
  (void)hipGetLastError();
  if (previous >= 0) (void)hipSetDevice(previous);
  MORI_UMBP_INFO("[HbmCopyEngine] peer access from GPU {} to memory on GPU {}: {}", kernel_device,
                 other, ok ? "enabled" : "unavailable, keeping hipMemcpy");
  (*ready)[key] = ok;
  return ok;
}

// Which device a plan's copies should run on.  A D2D pair between two devices
// needs a current device with peer access to both; we pick the destination's,
// which is the one hipMemcpy attributes the copy to.
inline int DeviceFor(const TransferPlan& plan) {
  if (IsGpu(plan.dst) && plan.dst.device >= 0) return plan.dst.device;
  if (IsGpu(plan.src) && plan.src.device >= 0) return plan.src.device;
  return -1;
}

// Every plan this engine produces is executed before Submit returns, so the
// handle only has to replay the outcome.  (Same shape as LocalCopyEngine's;
// kept file-local in both because it is an implementation detail of "this
// engine completes inline", not a shared contract.)
class SettledHandle final : public TransferHandle {
 public:
  explicit SettledHandle(std::vector<TransferFailure> failures) : failures_(std::move(failures)) {}

  void Wait(std::vector<TransferFailure>* failures) override {
    if (reported_) return;
    reported_ = true;
    if (failures != nullptr) {
      for (auto& f : failures_) failures->push_back(std::move(f));
    }
    failures_.clear();
  }

 private:
  std::vector<TransferFailure> failures_;
  bool reported_ = false;
};

// A batch the SDMA copy cannot start for a pair of devices, such as a device
// without an HSA agent, will not start the next time either: say so once per
// pair, not once per Submit.
void WarnNotTakenOnce(int src_device, int dst_device, const std::string& error) {
  static std::mutex* mutex = new std::mutex();
  static auto* warned = new std::set<std::pair<int, int>>();
  {
    std::lock_guard<std::mutex> lock(*mutex);
    if (!warned->insert(std::make_pair(src_device, dst_device)).second) return;
  }
  MORI_UMBP_WARN(
      "[HbmCopyEngine] hsa batch copy not taken for device {} -> {} ({}), using the gather kernel "
      "and hipMemcpy",
      src_device, dst_device, error);
}

// With UMBP_HBM_COPY_HSA on, carries the plans the SDMA batch copy can take and
// hands back the rest for the gather kernel and hipMemcpy.  A plan is taken when
// it has two or more fragments averaging at least 8 KiB (HsaShapeEligible: below
// that the kernel is faster; there is no upper bound), a host side inside a
// registered region, and for GPU <-> GPU two different devices with peer access
// both ways (within one GPU a kernel is several times faster than the copy
// engine).  Unlike the kernel, this takes no compute units.
// UMBP_HBM_COPY_HSA_FORCE drops the size rule and nothing else: a plan of any
// shape is taken, also small fragments and a single one.
//
// The plans taken go out per (source device, destination device), all the plans
// of a pair as one batch, the way the gather pass makes one launch of all its
// plans.  A Submit has one plan for each pool region it touches, and a wait for
// the copy engine after each of them costs more than the kernel does.
//
// A batch the copy could not start comes back with the rest, to be copied the
// old way.  One that may still be in flight fails every plan in it: their
// destinations cannot be rewritten.
std::vector<TransferPlan> TakeHsaPlans(
    std::vector<TransferPlan> plans, const std::function<void*(const void*, size_t, int)>& map_host,
    std::vector<TransferFailure>* failures) {
  // Keyed by (source device, destination device); -1 is the host.
  struct Batch {
    std::vector<HsaCopyFragment> fragments;
    std::vector<size_t> plan_indices;
    size_t bytes = 0;
  };
  std::map<std::pair<int, int>, Batch> batches;
  const bool any_shape = HsaBatchCopyAnyShape();

  for (size_t p = 0; p < plans.size(); ++p) {
    const TransferPlan& plan = plans[p];
    const hipMemcpyKind kind = KindFor(plan.src, plan.dst);
    size_t bytes = 0;
    for (const size_t size : plan.sizes) bytes += size;
    const int src_device = IsGpu(plan.src) ? plan.src.device : -1;
    const int dst_device = IsGpu(plan.dst) ? plan.dst.device : -1;
    const char* src = static_cast<const char*>(plan.src.host_ptr);
    char* dst = static_cast<char*>(plan.dst.host_ptr);

    // The fragments as the copy engine will take them.  A host side is the GPU's
    // own address of the registered range, as for the gather kernel.  It is the
    // host address only when ROCr registers host memory as SVM; with
    // HSA_USE_SVM=0, or a driver without SVM, the host address faults the GPU.
    // Kept by the thread between calls: growing it from empty with push_back on every call
    // cost several nanoseconds a fragment.
    thread_local std::vector<HsaCopyFragment> fragments;
    fragments.clear();
    fragments.reserve(plan.sizes.size());
    bool eligible = kind != hipMemcpyHostToHost &&
                    (any_shape ? bytes > 0 : HsaShapeEligible(plan.sizes.size(), bytes));
    if (eligible && kind == hipMemcpyDeviceToDevice) {
      // The source's copy engine writes into the destination, and ROCr asks that
      // the agents of a copy reach both buffers: peer access both ways.  (The
      // gather kernel runs on the destination and needs only dst -> src.)
      eligible = src_device >= 0 && dst_device >= 0 && src_device != dst_device &&
                 PeerAccessReady(src_device, dst_device) && PeerAccessReady(dst_device, src_device);
      for (size_t i = 0; eligible && i < plan.sizes.size(); ++i) {
        fragments.push_back({src + plan.src_offsets[i], dst + plan.dst_offsets[i], plan.sizes[i]});
      }
    } else if (eligible) {
      const bool host_is_src = kind == hipMemcpyHostToDevice;
      const int device_id = DeviceFor(plan);
      for (size_t i = 0; eligible && i < plan.sizes.size(); ++i) {
        const void* host_side = host_is_src ? src + plan.src_offsets[i] : dst + plan.dst_offsets[i];
        void* const gpu_side =
            device_id >= 0 ? map_host(host_side, plan.sizes[i], device_id) : nullptr;
        eligible = gpu_side != nullptr;
        if (!eligible) break;
        fragments.push_back(
            host_is_src ? HsaCopyFragment{gpu_side, dst + plan.dst_offsets[i], plan.sizes[i]}
                        : HsaCopyFragment{src + plan.src_offsets[i], gpu_side, plan.sizes[i]});
      }
    }
    if (!eligible) continue;

    Batch& batch = batches[std::make_pair(src_device, dst_device)];
    batch.fragments.insert(batch.fragments.end(), fragments.begin(), fragments.end());
    batch.plan_indices.push_back(p);
    batch.bytes += bytes;
  }

  // A plan is settled when its batch is done or failed; the others go on.
  std::vector<char> settled(plans.size(), 0);
  const bool debug = DebugEnabled();
  for (auto& [devices, batch] : batches) {
    const int src_device = devices.first;
    const int dst_device = devices.second;
    const auto started = std::chrono::steady_clock::now();
    std::string error;
    switch (HsaBatchCopy(src_device, dst_device, batch.fragments.data(), batch.fragments.size(),
                         &error)) {
      case HsaCopyStatus::kDone:
        for (const size_t p : batch.plan_indices) settled[p] = 1;
        if (debug) {
          const double seconds = Seconds(started, std::chrono::steady_clock::now());
          const double bytes = static_cast<double>(batch.bytes);
          Stats().Record(CopyPath::kHsa, batch.fragments.size(), bytes, seconds);
          if (DebugSampleThisCall()) {
            const hipMemcpyKind kind = src_device < 0   ? hipMemcpyHostToDevice
                                       : dst_device < 0 ? hipMemcpyDeviceToHost
                                                        : hipMemcpyDeviceToDevice;
            MORI_UMBP_INFO(
                "[HbmCopyEngine][dbg] path=hsa src_dev={} dst_dev={} kind={} plans={} segs={} "
                "bytes={} seg_mean={} seconds={:.6f} GiBps={:.3f}",
                src_device, dst_device, KindName(kind), batch.plan_indices.size(),
                batch.fragments.size(), batch.bytes, batch.bytes / batch.fragments.size(), seconds,
                GiBps(bytes, seconds));
          }
        }
        break;
      case HsaCopyStatus::kNotTaken:
        WarnNotTakenOnce(src_device, dst_device, error);
        break;
      case HsaCopyStatus::kFailed:
        for (const size_t p : batch.plan_indices) {
          settled[p] = 1;
          failures->push_back(TransferFailure{plans[p].tags, 1, "hsa batch copy: " + error,
                                              std::string("hbm:hsa")});
        }
        break;
    }
  }

  std::vector<TransferPlan> rest;
  rest.reserve(plans.size());
  for (size_t p = 0; p < plans.size(); ++p) {
    if (settled[p] == 0) rest.push_back(std::move(plans[p]));
  }
  return rest;
}

}  // namespace

// ---------------------------------------------------------------------------
//  TransferEngine
// ---------------------------------------------------------------------------

bool HbmCopyEngine::CanHandle(const TransferRef& src, const TransferRef& dst) const {
  if (!src.HasHostPtr() || !dst.HasHostPtr()) return false;
  // At least one GPU endpoint.  The both-CPU case is LocalCopyEngine's and is
  // left to it: hipMemcpy would be correct but strictly slower than the
  // NT-AVX2 path, and overlapping the two engines would make composite
  // selection order load-bearing for performance.
  return IsGpu(src) || IsGpu(dst);
}

bool HbmCopyEngine::CanHandleSized(const TransferRef& src, const TransferRef& dst,
                                   uint64_t item_bytes) const {
  if (!CanHandle(src, dst)) return false;
  // Opt-in: a large item between a registered host buffer and a registered GPU
  // buffer belongs to MoriIoEngine's local loopback, which sits behind this
  // engine in the composite.  An empty item is never yielded: the RDMA planner
  // drops a zero-size item instead of carrying it, and with a floor of 0 that
  // would turn today's no-op copy into a tag that never completes.
  if (yield_registered_host_gpu_pairs_ && item_bytes > 0 && item_bytes >= yield_min_item_bytes_ &&
      IsGpu(src) != IsGpu(dst) && src.HasMemoryDesc() && dst.HasMemoryDesc()) {
    return false;
  }
  return true;
}

std::unique_ptr<TransferPlanBuilder> HbmCopyEngine::CreatePlanBuilder(
    size_t /*expected_items*/) const {
  const size_t piece = HostRegistrationChunkBytes();
  return MakePairPlanBuilder(*this, [piece](TransferPlan* plan, const TransferItem& item) {
    AppendWithinHostPieces(plan, item, piece);
  });
}

void HbmCopyEngine::AddHostGatherRegion(void* base, size_t bytes) {
  if (base == nullptr || bytes == 0) return;
  std::lock_guard<std::mutex> lock(host_regions_mutex_);
  host_regions_.push_back(std::make_unique<HostTierRegistration>(base, bytes));
}

void HbmCopyEngine::AddHostGatherRegion(void* base, size_t bytes, HostRegistrationBudget* budget) {
  if (base == nullptr || bytes == 0) return;
  std::lock_guard<std::mutex> lock(host_regions_mutex_);
  host_regions_.push_back(std::make_unique<HostTierRegistration>(base, bytes, budget));
}

void HbmCopyEngine::ClearHostGatherRegions() {
  std::lock_guard<std::mutex> lock(host_regions_mutex_);
  host_regions_.clear();
}

void HbmCopyEngine::RemoveHostGatherRegion(const void* base) {
  if (base == nullptr) return;
  std::unique_ptr<HostTierRegistration> removed;
  {
    std::lock_guard<std::mutex> lock(host_regions_mutex_);
    for (auto it = host_regions_.begin(); it != host_regions_.end(); ++it) {
      if (*it == nullptr || (*it)->Base() != base) continue;
      removed = std::move(*it);
      host_regions_.erase(it);
      break;
    }
  }
  // Unregistered outside the lock: it joins the registration worker.
}

bool HbmCopyEngine::HostRegionDevicePiece(const void* ptr, int device_id,
                                          HostDevicePiece* out) const {
  std::lock_guard<std::mutex> lock(host_regions_mutex_);
  for (const auto& region : host_regions_) {
    if (region != nullptr && region->DevicePiece(ptr, device_id, out)) return true;
  }
  return false;
}

void* HbmCopyEngine::HostRegionDeviceAddress(const void* ptr, size_t size, int device_id) const {
  std::lock_guard<std::mutex> lock(host_regions_mutex_);
  for (const auto& region : host_regions_) {
    if (region == nullptr) continue;
    if (void* alias = region->DeviceAddress(ptr, size, device_id)) return alias;
  }
  return nullptr;
}

uint64_t HbmCopyEngine::GatherStreamsCreated() { return GatherStreamPool::Instance().Created(); }

std::optional<bool> HbmCopyEngine::CopyPagedRanges(const MediumBackend& backend,
                                                   std::vector<size_t>& candidates,
                                                   const std::vector<ResolvedEntry>& resolved,
                                                   const std::vector<std::vector<void*>>& dsts,
                                                   const std::vector<std::vector<size_t>>& sizes,
                                                   const std::vector<std::vector<size_t>>& offsets,
                                                   int device, double* copy_seconds) {
  // TODO(Badr): Allow striped restores to use the PagedGather kernel!!
  if (GatherDisabled().load(std::memory_order_relaxed) || !DeviceGatherEnabled() ||
      StripedRestoreEnabled() || device < 0)
    return std::nullopt;
  const size_t page_size = backend.PageSize();
  // PoolClient already validated these resolved objects and holds their pages.
  // Build kernel metadata here, translating each page directly to a GPU address.
  std::vector<size_t> object_page_offsets;
  std::vector<DeviceGatherRange> ranges;
  std::vector<const void*> page_addresses;
  size_t page_count = 0, range_count = 0;
  for (size_t i : candidates) {
    const auto extent = ReadExtent(sizes[i], offsets[i]);
    if (extent.length != 0)
      page_count += (extent.offset + extent.length - 1) / page_size - extent.offset / page_size + 1;
    range_count += sizes[i].size();
  }
  object_page_offsets.reserve(candidates.size());
  ranges.reserve(range_count);
  page_addresses.reserve(page_count);
  size_t copied_count = 0;
  for (size_t i : candidates) {
    const size_t object_index = object_page_offsets.size();
    const size_t first_page = page_addresses.size();
    const auto& pages = resolved[i].pages;
    const auto extent = ReadExtent(sizes[i], offsets[i]);
    const size_t page_begin = extent.offset / page_size;
    const size_t page_end =
        extent.length != 0 ? (extent.offset + extent.length - 1) / page_size + 1 : page_begin;
    for (size_t p = page_begin; p < page_end; ++p) {
      const auto& page = pages[p];
      const auto buffer = backend.BufferRef(page.buffer_index);
      const auto* source = static_cast<const char*>(buffer.host_ptr) + page.page_index * page_size;
      const void* address = HostRegionDeviceAddress(source, page_size, device);
      if (!address || reinterpret_cast<uintptr_t>(address) % 16 != 0) break;
      page_addresses.push_back(address);
    }
    if (page_addresses.size() - first_page != page_end - page_begin) {
      page_addresses.resize(first_page);
      continue;
    }
    candidates[copied_count++] = i;
    object_page_offsets.push_back(first_page);
    for (size_t j = 0; j < sizes[i].size(); ++j) {
      if (sizes[i][j] != 0)
        ranges.push_back(
            {dsts[i][j], object_index, offsets[i][j] - page_begin * page_size, sizes[i][j]});
    }
  }
  candidates.resize(copied_count);
  if (ranges.empty()) return std::nullopt;
  ScopedHipDevice device_guard(device);
  if (!device_guard.IsValid()) return std::nullopt;
  const auto started =
      copy_seconds ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  hipStream_t stream = GatherStreamPool::Instance().Acquire(device);
  if (!stream) {
    if (copy_seconds) *copy_seconds += Seconds(started, std::chrono::steady_clock::now());
    return std::nullopt;
  }
  const bool launched = LaunchDevicePagedGather(
      object_page_offsets.data(), object_page_offsets.size(), page_size, page_addresses.data(),
      page_addresses.size(), ranges.data(), ranges.size(), device, stream);
  const auto status = hipStreamSynchronize(stream);
  if (copy_seconds) *copy_seconds += Seconds(started, std::chrono::steady_clock::now());
  if (status == hipSuccess) {
    GatherStreamPool::Instance().Release(device, stream);
  } else {
    // Match the existing gather path: a failed stream is not reused, and
    // subsequent restores take the fallback rather than retrying the kernel.
    (void)hipGetLastError();
    GatherStreamPool::Instance().Discard(device);
    GatherDisabled().store(true, std::memory_order_relaxed);
  }
  if (!launched || status != hipSuccess) {
    MORI_UMBP_ERROR("[PagedGather] launch_ok={} sync={}", launched, hipGetErrorString(status));
    return false;
  }
  MORI_UMBP_DEBUG("[PagedGather] objects={} pages={} ranges={}", object_page_offsets.size(),
                  page_addresses.size(), ranges.size());
  return true;
}

void HbmCopyEngine::Prewarm(size_t gather_streams_per_device) {
  if (gather_streams_per_device == 0) return;
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess) {
    (void)hipGetLastError();
    return;
  }
  // The null stream is warmed either way: with the kernel off, every copy
  // takes the hipMemcpy fallback.
  const bool gather = !GatherDisabled().load(std::memory_order_relaxed) && DeviceGatherEnabled();
  int previous_device = 0;
  (void)hipGetDevice(&previous_device);
  if (gather) GatherStreamPool::Instance().SetCap(gather_streams_per_device);
  size_t warmed = 0;
  for (int device_id = 0; device_id < devices; ++device_id) {
    if (hipSetDevice(device_id) != hipSuccess) {
      (void)hipGetLastError();
      continue;
    }
    // All of a device's streams are held until the null stream's copies are
    // done, so that each upload and each of those copies is given a copy engine
    // of its own: with the pool capped, these are the engines a copy can ever
    // be given, and their queues are the only SDMA queues created.
    std::vector<hipStream_t> streams;
    for (size_t i = 0; gather && i < gather_streams_per_device; ++i) {
      hipStream_t stream = GatherStreamPool::Instance().Acquire(device_id);
      if (stream == nullptr) break;
      streams.push_back(stream);
      (void)PrewarmDeviceGather(device_id, stream, kPrewarmGatherFragments);
    }
    void* host_bytes = nullptr;
    void* device_bytes = nullptr;
    if (hipHostMalloc(&host_bytes, kPrewarmCopyBytes, hipHostMallocDefault) == hipSuccess &&
        hipMalloc(&device_bytes, kPrewarmCopyBytes) == hipSuccess) {
      // The hipMemcpy fallback runs on the null stream.
      (void)hipMemcpy(device_bytes, host_bytes, kPrewarmCopyBytes, hipMemcpyHostToDevice);
      (void)hipMemcpy(host_bytes, device_bytes, kPrewarmCopyBytes, hipMemcpyDeviceToHost);
    }
    for (hipStream_t stream : streams) {
      if (hipStreamSynchronize(stream) == hipSuccess) {
        GatherStreamPool::Instance().Release(device_id, stream);
        ++warmed;
      } else {
        (void)hipGetLastError();
        GatherStreamPool::Instance().Discard(device_id);
      }
    }
    if (device_bytes != nullptr) (void)hipFree(device_bytes);
    if (host_bytes != nullptr) (void)hipHostFree(host_bytes);
    (void)hipGetLastError();
  }
  (void)hipSetDevice(previous_device);
  MORI_UMBP_INFO("[HbmCopyEngine] prewarmed {} gather streams on {} devices", warmed, devices);
}

// Run the gather kernel over every eligible segment in the batch, and report
// which plans it completed.
//
// Bucketing is per DEVICE, not per plan, and that is the whole point.  A plan
// is one (src base, dst base) pair, so a caller reading three ranges into three
// separate GPU allocations produces three single-segment plans — nothing to
// gather within any of them, while together they are exactly the scattered
// small-fragment batch the kernel wins on.  Direction does not partition the
// buckets either: once the host side is registered both endpoints are
// dereferenceable from the device, so one kernel can carry H2D and D2H
// fragments at once.  D2D joins the same bucket with nothing to register: both
// of its endpoints are device addresses already, and between two GPUs peer
// access lets the destination's kernel read the source's.
//
// Never reports a plan it did not fully complete.  Anything declined or failed
// is left for the hipMemcpy loop, which reaches the same result whether or not
// some fragments already landed.
const char* HbmCopyEngine::GatherSkipName(GatherSkip reason) {
  switch (reason) {
    case GatherSkip::kTaken:
      return "taken";
    case GatherSkip::kUnrecorded:
      return "unrecorded";
    case GatherSkip::kDisabled:
      return "gather-disabled";
    case GatherSkip::kHostToHost:
      return "kind-h2h";
    case GatherSkip::kAcrossDevices:
      return "d2d-across-devices";
    case GatherSkip::kEndpointsOverlap:
      return "d2d-endpoints-overlap";
    case GatherSkip::kNoDevice:
      return "no-device";
    case GatherSkip::kHostNotGatherable:
      return "host-not-gatherable";
    case GatherSkip::kNoFragments:
      return "no-fragments";
    case GatherSkip::kTooFewFragments:
      return "too-few-fragments";
    case GatherSkip::kFragmentAtOrAboveThreshold:
      return "mean-seg-at-or-above-threshold";
    case GatherSkip::kSetDeviceFailed:
      return "hipSetDevice-failed";
    case GatherSkip::kNoStream:
      return "no-stream";
    case GatherSkip::kLaunchFailed:
      return "launch-failed";
    case GatherSkip::kSyncFailed:
      return "sync-failed";
  }
  return "?";
}

std::vector<char> HbmCopyEngine::GatherEligiblePlans(const std::vector<TransferPlan>& plans,
                                                     std::vector<GatherSkip>* skip_reasons) {
  std::vector<char> done(plans.size(), 0);
  if (skip_reasons != nullptr) skip_reasons->assign(plans.size(), GatherSkip::kUnrecorded);
  // Submit passes nullptr unless debug mode is on, so the hot path pays one
  // predicted null check per verdict and stores nothing.
  auto note = [skip_reasons](size_t plan_index, GatherSkip reason) {
    if (skip_reasons != nullptr) (*skip_reasons)[plan_index] = reason;
  };
  if (GatherDisabled().load(std::memory_order_relaxed) || !DeviceGatherEnabled()) {
    for (size_t p = 0; p < plans.size(); ++p) note(p, GatherSkip::kDisabled);
    return done;
  }

  struct Bucket {
    std::vector<DeviceGatherFragment> fragments;
    std::vector<size_t> plan_indices;
    size_t total_bytes = 0;
    // Debug-only shape.  A bucket may legitimately mix directions: every
    // endpoint in it is device-dereferenceable, so one kernel can carry H2D,
    // D2H and D2D fragments at once.
    size_t min_fragment = std::numeric_limits<size_t>::max();
    size_t max_fragment = 0;
    size_t h2d_fragments = 0;
    size_t d2h_fragments = 0;
    size_t d2d_fragments = 0;
  };
  std::map<int, Bucket> buckets;

  for (size_t p = 0; p < plans.size(); ++p) {
    const auto& plan = plans[p];
    const hipMemcpyKind kind = KindFor(plan.src, plan.dst);
    if (kind == hipMemcpyHostToHost) {  // never reaches this engine
      note(p, GatherSkip::kHostToHost);
      continue;
    }
    const bool device_to_device = kind == hipMemcpyDeviceToDevice;
    if (device_to_device) {
      // Within one GPU both endpoints are addresses its kernel can use as they
      // are.  Between two GPUs the kernel runs on the destination's and reads
      // the source's memory, which peer access allows; without it those copies
      // stay with hipMemcpy.
      if (plan.src.device < 0 || plan.dst.device < 0 ||
          (plan.src.device != plan.dst.device &&
           !PeerAccessReady(plan.dst.device, plan.src.device))) {
        note(p, GatherSkip::kAcrossDevices);
        continue;
      }
      // The kernel copies every fragment at once, so a plan that reads what it
      // also writes has no defined result.  Different allocations never
      // overlap; a copy inside one allocation keeps hipMemcpy's ordering.
      const auto src_base = reinterpret_cast<uintptr_t>(plan.src.host_ptr);
      const auto dst_base = reinterpret_cast<uintptr_t>(plan.dst.host_ptr);
      if (src_base < dst_base + plan.dst.size && dst_base < src_base + plan.src.size) {
        note(p, GatherSkip::kEndpointsOverlap);
        continue;
      }
    }
    const int device_id = DeviceFor(plan);
    if (device_id < 0) {
      note(p, GatherSkip::kNoDevice);
      continue;
    }

    const char* src = static_cast<const char*>(plan.src.host_ptr);
    char* dst = static_cast<char*>(plan.dst.host_ptr);
    const bool host_is_src = kind == hipMemcpyHostToDevice;

    std::vector<DeviceGatherFragment> fragments;
    fragments.reserve(plan.sizes.size());
    size_t plan_bytes = 0;
    bool eligible = true;
    for (size_t i = 0; i < plan.sizes.size() && eligible; ++i) {
      const void* fragment_src = src + plan.src_offsets[i];
      void* fragment_dst = dst + plan.dst_offsets[i];
      if (device_to_device) {
        fragments.push_back({fragment_src, fragment_dst, plan.sizes[i]});
        plan_bytes += plan.sizes[i];
        continue;
      }
      const void* host_side = host_is_src ? fragment_src : fragment_dst;
      // A kernel cannot dereference plain mmap memory — it faults the GPU — so
      // an uncovered host side disqualifies the whole plan. Nor can it use the
      // host address: only the host side is replaced by its per-device alias.
      void* const host_alias = HostRegionDeviceAddress(host_side, plan.sizes[i], device_id);
      if (host_alias == nullptr) {
        eligible = false;
        break;
      }
      if (host_is_src) {
        fragments.push_back({host_alias, fragment_dst, plan.sizes[i]});
      } else {
        fragments.push_back({fragment_src, host_alias, plan.sizes[i]});
      }
      plan_bytes += plan.sizes[i];
    }
    if (!eligible) {
      note(p, GatherSkip::kHostNotGatherable);
      continue;
    }
    if (fragments.empty()) {
      note(p, GatherSkip::kNoFragments);
      continue;
    }

    auto& bucket = buckets[device_id];
    for (const auto& fragment : fragments) {
      bucket.min_fragment = std::min(bucket.min_fragment, fragment.bytes);
      bucket.max_fragment = std::max(bucket.max_fragment, fragment.bytes);
    }
    (device_to_device ? bucket.d2d_fragments
     : host_is_src    ? bucket.h2d_fragments
                      : bucket.d2h_fragments) += fragments.size();
    bucket.fragments.insert(bucket.fragments.end(), fragments.begin(), fragments.end());
    bucket.plan_indices.push_back(p);
    bucket.total_bytes += plan_bytes;
  }

  const bool debug = DebugEnabled();
  for (auto& [device_id, bucket] : buckets) {
    // Bound to a plain reference first: capturing the structured binding
    // `bucket` directly is a C++20 extension and warns under this build.
    auto& bucket_plans = bucket.plan_indices;
    auto note_bucket = [&bucket_plans, &note](GatherSkip reason) {
      for (size_t p : bucket_plans) note(p, reason);
    };
    // One fragment is a plain hipMemcpy's best case; above the threshold the
    // copy engine wins because a single large async copy amortizes its own
    // submission.
    if (bucket.fragments.size() < 2) {
      note_bucket(GatherSkip::kTooFewFragments);
      continue;
    }
    if (!GatherShapeEligible(bucket.fragments.size(), bucket.total_bytes)) {
      note_bucket(GatherSkip::kFragmentAtOrAboveThreshold);
      continue;
    }
    if (hipSetDevice(device_id) != hipSuccess) {
      (void)hipGetLastError();
      note_bucket(GatherSkip::kSetDeviceFailed);
      continue;
    }
    hipStream_t stream = GatherStreamPool::Instance().Acquire(device_id);
    if (stream == nullptr) {
      note_bucket(GatherSkip::kNoStream);
      continue;
    }
    // Timed launch-to-completion.  The synchronize below is NOT added by debug
    // mode -- it is what makes the gather path synchronous in the first place
    // -- so the interval is the kernel's real cost, and enabling debug does not
    // perturb what is being measured.
    const auto started = std::chrono::steady_clock::now();
    if (!LaunchDeviceGather(bucket.fragments.data(), bucket.fragments.size(), device_id, stream)) {
      // Descriptor upload may already be queued even when kernel launch fails.
      WaitForHipStreamDrain(stream, device_id, "HBM gather launch");
      GatherStreamPool::Instance().Release(device_id, stream);
      note_bucket(GatherSkip::kLaunchFailed);
      continue;
    }
    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess) {
      WaitForHipStreamDrain(stream, device_id, "HBM gather completion");
      // Latch off: a kernel that cannot complete here will not start working
      // later, and every caller still has the fallback.  The stream is dropped
      // rather than returned to the pool.
      (void)hipGetLastError();
      GatherStreamPool::Instance().Discard(device_id);
      GatherDisabled().store(true, std::memory_order_relaxed);
      MORI_UMBP_ERROR("[HbmCopyEngine] gather sync dev={} failed: {}", device_id,
                      hipGetErrorString(sync));
      note_bucket(GatherSkip::kSyncFailed);
      continue;
    }
    GatherStreamPool::Instance().Release(device_id, stream);
    for (size_t p : bucket.plan_indices) done[p] = 1;
    if (!debug) continue;

    const double seconds = Seconds(started, std::chrono::steady_clock::now());
    const double bytes = static_cast<double>(bucket.total_bytes);
    Stats().Record(CopyPath::kGather, bucket.fragments.size(), bytes, seconds);
    note_bucket(GatherSkip::kTaken);
    if (!DebugSampleThisCall()) continue;
    MORI_UMBP_INFO(
        "[HbmCopyEngine][dbg] path=gather dev={} plans={} segs={} h2d={} d2h={} d2d={} bytes={} "
        "seg_min={} seg_mean={} seg_max={} seconds={:.6f} GiBps={:.3f}",
        device_id, bucket.plan_indices.size(), bucket.fragments.size(), bucket.h2d_fragments,
        bucket.d2h_fragments, bucket.d2d_fragments, bucket.total_bytes, bucket.min_fragment,
        bucket.total_bytes / bucket.fragments.size(), bucket.max_fragment, seconds,
        GiBps(bytes, seconds));
    for (size_t p : bucket.plan_indices) LogPlanGeometry("gather", p, plans[p], device_id);
  }
  return done;
}

// ---------------------------------------------------------------------------
//  Per-thread async copy streams
//
//  One stream per thread per device.  hipMemcpy submits to the null (default)
//  stream, which is serialized across all threads on a device — multiple
//  threads calling hipMemcpy to the same device cannot overlap even when the
//  hardware has several SDMA channels.  Using per-thread non-blocking streams
//  lets each thread's copies proceed on an independent SDMA channel; with N
//  threads (UMBP_L1_DRAM_THREADS) each holding a stream, we can saturate up
//  to N SDMA channels at once instead of one.
//
//  Streams are created lazily on first use and are never destroyed (device
//  lifetimes outlast threads in the typical teardown order; leaking them avoids
//  a use-after-destroy race during static teardown).
//
//  UMBP_HBM_COPY_ASYNC=0 falls back to the original blocking hipMemcpy, for
//  debugging or platforms where the per-thread stream is slower.
// ---------------------------------------------------------------------------

namespace {

bool AsyncCopyEnabled() {
  static const bool enabled = [] {
    const char* val = std::getenv("UMBP_HBM_COPY_ASYNC");
    // On by default; opt out with =0, off, or false.
    if (val == nullptr) return true;
    const std::string s(val);
    return !s.empty() && s != "0" && s != "off" && s != "false";
  }();
  return enabled;
}

// Per-thread copy stream, one per device ordinal.  -1 means "not yet created"
// or "creation failed for this device".  Stored as raw handles because
// thread_local destructors race with the HIP runtime shutdown.
struct ThreadCopyStreams {
  static constexpr int kMaxDevices = 16;
  hipStream_t streams[kMaxDevices];
  ThreadCopyStreams() {
    for (auto& s : streams) s = reinterpret_cast<hipStream_t>(-1);
  }
};

thread_local ThreadCopyStreams tl_copy_streams;

// Returns the thread's stream for `device`, creating it on first call.
// Returns nullptr when stream creation fails.
hipStream_t GetAsyncStream(int device) {
  if (device < 0 || device >= ThreadCopyStreams::kMaxDevices) return nullptr;
  hipStream_t& ref = tl_copy_streams.streams[device];
  if (ref == reinterpret_cast<hipStream_t>(-1)) {
    // hipStreamNonBlocking: does not synchronize with the null stream, so
    // it is fully independent and can run on its own SDMA channel.
    hipStream_t s = nullptr;
    ref = (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess) ? s : nullptr;
  }
  return ref;
}

}  // namespace

std::unique_ptr<TransferHandle> HbmCopyEngine::Submit(std::vector<TransferPlan> plans) {
  if (plans.empty()) return nullptr;

  std::vector<TransferFailure> failures;

  // Restore the caller's current device on the way out.  Submit runs on
  // PoolClient's executor threads, which are not ours to leave re-pointed at
  // another device.
  int entry_device = -1;
  bool device_touched = false;
  int current_device = -1;

  // The gather pass sets the device itself, so the save has to happen before
  // it rather than at the first plan that needs one.
  if (hipGetDevice(&entry_device) != hipSuccess) {
    entry_device = -1;
  } else {
    device_touched = true;
  }
  auto map_host = [this](const void* ptr, size_t bytes, int device) {
    return HostRegionDeviceAddress(ptr, bytes, device);
  };
  if (StripedRestoreEnabled() && TryStripedRestore(plans, map_host, RestoreChunkBytes())) {
    if (device_touched && entry_device >= 0) (void)hipSetDevice(entry_device);
    return std::make_unique<SettledHandle>(std::move(failures));
  }

  if (HsaBatchCopyEnabled()) {
    plans = TakeHsaPlans(std::move(plans), map_host, &failures);
    if (plans.empty()) {
      if (device_touched && entry_device >= 0) (void)hipSetDevice(entry_device);
      return std::make_unique<SettledHandle>(std::move(failures));
    }
  }

  const bool debug = DebugEnabled();
  std::vector<GatherSkip> skips;
  const std::vector<char> gathered = GatherEligiblePlans(plans, debug ? &skips : nullptr);
  // The pass may have left the current device anywhere.
  current_device = -1;

  // Whether to use per-thread async streams (the default) or fall back to
  // blocking hipMemcpy (UMBP_HBM_COPY_ASYNC=0).  The async path pipelines all
  // of this thread's copies onto one SDMA channel; combined with
  // UMBP_L1_DRAM_THREADS > 1, threads run on independent channels.
  const bool use_async = AsyncCopyEnabled();
  hipStream_t async_stream = nullptr;  // current thread's stream for current_device
  int async_stream_device = -1;        // device the stream was acquired for
  int stream_failed_device = -2;       // device whose stream creation failed (mismatch = ok)

  for (size_t plan_index = 0; plan_index < plans.size(); ++plan_index) {
    const auto& plan = plans[plan_index];
    if (gathered[plan_index] != 0) continue;
    const int want_device = DeviceFor(plan);
    if (want_device >= 0 && want_device != current_device) {
      // Switching device: sync the previous device's stream before moving on.
      if (use_async && async_stream != nullptr && async_stream_device == current_device) {
        const hipError_t serr = hipStreamSynchronize(async_stream);
        if (serr != hipSuccess) {
          MORI_UMBP_ERROR("[HbmCopyEngine] hipStreamSynchronize dev={} failed: {}", current_device,
                          hipGetErrorString(serr));
          // Don't add a failure here: individual plan failures were already added.
        }
        async_stream = nullptr;
        async_stream_device = -1;
      }
      if (!device_touched) {
        if (hipGetDevice(&entry_device) != hipSuccess) entry_device = -1;
        device_touched = true;
      }
      const hipError_t derr = hipSetDevice(want_device);
      if (derr != hipSuccess) {
        failures.push_back(TransferFailure{plan.tags, static_cast<uint32_t>(derr),
                                           std::string("hipSetDevice(") +
                                               std::to_string(want_device) +
                                               "): " + hipGetErrorString(derr),
                                           std::string("hbm:dev") + std::to_string(want_device)});
        continue;
      }
      current_device = want_device;
      if (use_async && want_device != stream_failed_device) {
        async_stream = GetAsyncStream(want_device);
        if (async_stream == nullptr) {
          stream_failed_device = want_device;
          MORI_UMBP_WARN("[HbmCopyEngine] async stream unavailable for dev={}, using hipMemcpy",
                         want_device);
        }
        async_stream_device = want_device;
      }
    }

    const hipMemcpyKind kind = KindFor(plan.src, plan.dst);
    char* dst = static_cast<char*>(plan.dst.host_ptr);
    const char* src = static_cast<const char*>(plan.src.host_ptr);

    // One failure per PLAN, not per segment: the plan is the unit a tag set
    // maps back to, and a partially-copied key is failed wholesale anyway.
    //
    // Coalesce adjacent segments before issuing the copy call.  When DRAM
    // pages are sequential in both source and destination (the common case:
    // a key's pages occupy a contiguous run in both the DRAM pool buffer and
    // the caller's GPU buffer) each run merges into one large call.  This is
    // critical on the H2D pageable path: hipMemcpy without hipHostRegister
    // allocates a temporary pinned staging buffer per call, and the per-call
    // overhead dominates for small (e.g. 64 KiB) pages.
    size_t plan_bytes = 0;
    const auto started = std::chrono::steady_clock::now();
    hipError_t err = hipSuccess;
    const size_t piece = HostRegistrationChunkBytes();
    hipStream_t stream = (use_async && async_stream != nullptr) ? async_stream : nullptr;
    for (size_t i = 0; i < plan.sizes.size();) {
      // Never across a host registration piece: the builder split there, and a
      // merged call fails with "invalid argument" (CoalescedRunEnd).
      size_t coalesced = 0;
      const size_t j = CoalescedRunEnd(plan, i, piece, &coalesced);
      if (stream != nullptr) {
        // Async: submit to per-thread stream; sync happens after all plans for
        // this device (or at the end of Submit).  Multiple threads submit to
        // independent streams → independent SDMA channels run in parallel.
        err = hipMemcpyAsync(dst + plan.dst_offsets[i], src + plan.src_offsets[i], coalesced, kind,
                             stream);
      } else {
        // Fallback: blocking hipMemcpy (null stream, serialized across threads).
        err = hipMemcpy(dst + plan.dst_offsets[i], src + plan.src_offsets[i], coalesced, kind);
      }
      if (err != hipSuccess) break;
      plan_bytes += coalesced;
      i = j;
    }
    // Sync the per-plan stream only in the blocking fallback; in the async path
    // we batch the sync over all plans (after the loop).
    if (stream != nullptr && err == hipSuccess) {
      // No per-plan sync here: let all plans for this device pile onto the
      // stream and sync once at the end.  If a later plan fails, the stream
      // sync below will drain any in-flight copies for that device.
    } else if (stream != nullptr && err != hipSuccess) {
      // Drain the stream so none of the queued copies land on partially-failed
      // destinations.
      (void)hipStreamSynchronize(stream);
    }
    if (debug && err == hipSuccess) {
      // For the async path, started→now measures submission time, not
      // completion.  Completion time is not attributed per plan in the async
      // path; the aggregate is visible through UMBP_HBM_COPY_DEBUG_SUMMARY_SEC.
      const double seconds = Seconds(started, std::chrono::steady_clock::now());
      Stats().Record(CopyPath::kHipMemcpy, plan.sizes.size(), static_cast<double>(plan_bytes),
                     seconds);
      if (DebugSampleThisCall()) {
        const size_t mean = plan.sizes.empty() ? 0 : plan_bytes / plan.sizes.size();
        MORI_UMBP_INFO(
            "[HbmCopyEngine][dbg] path={} dev={} kind={} segs={} bytes={} seg_mean={} "
            "seconds={:.6f} GiBps={:.3f} why_not_gather={}",
            stream != nullptr ? "hipMemcpyAsync" : "hipMemcpy", want_device, KindName(kind),
            plan.sizes.size(), plan_bytes, mean, seconds,
            GiBps(static_cast<double>(plan_bytes), seconds),
            GatherSkipName(plan_index < skips.size() ? skips[plan_index]
                                                     : GatherSkip::kUnrecorded));
        LogPlanGeometry(stream != nullptr ? "hipMemcpyAsync" : "hipMemcpy", plan_index, plan,
                        want_device);
      }
    }
    if (err != hipSuccess) {
      MORI_UMBP_ERROR("[HbmCopyEngine] {} kind={} dev={} failed: {}",
                      stream != nullptr ? "hipMemcpyAsync" : "hipMemcpy", static_cast<int>(kind),
                      want_device, hipGetErrorString(err));
      failures.push_back(TransferFailure{plan.tags, static_cast<uint32_t>(err),
                                         std::string("hipMemcpy: ") + hipGetErrorString(err),
                                         std::string("hbm:dev") + std::to_string(want_device)});
    }
  }

  // Drain the per-thread stream for the last device: all async copies for
  // this Submit call must have landed before we return a SettledHandle.
  if (use_async && async_stream != nullptr) {
    const hipError_t serr = hipStreamSynchronize(async_stream);
    if (serr != hipSuccess) {
      MORI_UMBP_ERROR("[HbmCopyEngine] final hipStreamSynchronize dev={} failed: {}",
                      async_stream_device, hipGetErrorString(serr));
    }
  }

  if (device_touched && entry_device >= 0) {
    // Best effort: a failure here cannot be attributed to any one plan, and the
    // transfers themselves already settled.
    (void)hipSetDevice(entry_device);
  }

  return std::make_unique<SettledHandle>(std::move(failures));
}

}  // namespace mori::umbp
