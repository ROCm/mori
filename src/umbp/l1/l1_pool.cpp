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
#include "umbp/l1/l1_pool.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/env_time.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/l1/l1_fabric.h"

namespace mori::umbp::l1 {

namespace {

// How long Allocate waits for a slot that is free but pinned by a copy.
constexpr std::chrono::milliseconds kPinnedWait{2000};
// How long a fetch into held slots waits for their owner's writes to settle.
constexpr std::chrono::milliseconds kSettleWait{1000};

std::string HipError(const char* what, hipError_t err) {
  return std::string(what) + " failed: " + hipGetErrorString(err);
}

// Current device is per thread; these calls arrive on arbitrary RPC threads.
class ScopedDevice {
 public:
  explicit ScopedDevice(int device) {
    if (hipGetDevice(&previous_) != hipSuccess) previous_ = -1;
    if (device == previous_) {
      ok_ = true;
      return;
    }
    ok_ = hipSetDevice(device) == hipSuccess;
    restore_ = ok_ && previous_ >= 0;
  }
  ~ScopedDevice() {
    if (restore_) (void)hipSetDevice(previous_);
  }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;
  bool ok() const { return ok_; }

 private:
  int previous_ = -1;
  bool ok_ = false;
  bool restore_ = false;
};

// Allocation, import and their undoing are made under one exclusive lock.
// Attaches for several devices arrive at once on different RPC threads, and
// concurrent allocate / zero-fill / synchronize calls from those threads have
// been seen to park forever inside the runtime. Copies share that lock, so they
// never run beside an attach, and otherwise only serialize per destination
// device: fetches into different pools copy at once, each on its device's own
// stream, which is all they synchronize.
class HipMemoryApi final : public MemoryApi {
 public:
  bool Allocate(int device, uint64_t bytes, void** base, ExportedMemory* exported,
                std::string* error) override {
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(device);
    if (!scope.ok()) {
      *error = "hipSetDevice(" + std::to_string(device) + ") failed";
      return false;
    }
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, static_cast<size_t>(bytes));
    if (err != hipSuccess || ptr == nullptr) {
      *error = HipError("hipMalloc", err);
      return false;
    }
    err = hipMemset(ptr, 0, static_cast<size_t>(bytes));
    if (err == hipSuccess) err = hipDeviceSynchronize();
    if (err != hipSuccess) {
      *error = HipError("hipMemset", err);
      (void)hipFree(ptr);
      return false;
    }
    hipIpcMemHandle_t handle;
    err = hipIpcGetMemHandle(&handle, ptr);
    if (err != hipSuccess) {
      *error = HipError("hipIpcGetMemHandle", err);
      (void)hipFree(ptr);
      return false;
    }
    exported->kind = "hip_ipc";
    exported->handle.assign(handle.reserved, sizeof(handle.reserved));
    *base = ptr;
    return true;
  }

  void Free(int device, void* base, uint64_t /*bytes*/) override {
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(device);
    (void)hipFree(base);
  }

  bool Import(int device, const std::string& handle, uint64_t offset, void** base, void** mapped,
              std::string* error) override {
    hipIpcMemHandle_t ipc;
    if (handle.size() != sizeof(ipc.reserved)) {
      *error = "external handle is not a hip_ipc handle";
      return false;
    }
    std::memcpy(ipc.reserved, handle.data(), sizeof(ipc.reserved));
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(device);
    if (!scope.ok()) {
      *error = "hipSetDevice(" + std::to_string(device) + ") failed";
      return false;
    }
    void* ptr = nullptr;
    const hipError_t err = hipIpcOpenMemHandle(&ptr, ipc, hipIpcMemLazyEnablePeerAccess);
    if (err != hipSuccess || ptr == nullptr) {
      *error = HipError("hipIpcOpenMemHandle", err);
      return false;
    }
    *mapped = ptr;
    *base = static_cast<char*>(ptr) + offset;
    return true;
  }

  void Unimport(int device, void* mapped) override {
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(device);
    (void)hipIpcCloseMemHandle(mapped);
  }

  bool Copy(int dst_device, void* dst, int /*src_device*/, const void* src, uint64_t bytes,
            std::string* error) override {
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(dst_device);
    if (!scope.ok()) {
      *error = "hipSetDevice(" + std::to_string(dst_device) + ") failed";
      return false;
    }
    const hipError_t err = hipMemcpy(dst, src, static_cast<size_t>(bytes), hipMemcpyDeviceToDevice);
    if (err != hipSuccess) {
      *error = HipError("hipMemcpy", err);
      return false;
    }
    return true;
  }

  // Every fragment on the destination device's own stream, waited for once.
  // Raw SDMA batching is opt-in; ordinary HIP D2D remains the fallback.
  bool CopyBatch(int dst_device, const std::vector<Fragment>& fragments,
                 std::string* error) override {
    const CopyOutcome result = CopyBatchTracked(dst_device, fragments);
    if (!result.ok) *error = result.error;
    // A legacy bool caller must not mistake raw HSA work for HIP-stream work
    // that hipDeviceSynchronize can prove drained.
    if (!result.drained) throw std::runtime_error(result.error);
    return result.ok;
  }

  CopyOutcome CopyBatchTracked(int dst_device, const std::vector<Fragment>& fragments) override {
    if (fragments.empty()) return {true, true, {}};
    const bool hsa = mori::umbp::L1HsaBatchCopyRequested() && mori::umbp::HsaBatchCopyAvailable();
    std::map<int, std::vector<mori::umbp::HsaCopyFragment>> groups;
    std::set<int> eligible;
    if (hsa) {
      for (const Fragment& f : fragments) {
        if (f.bytes) groups[f.src_device].push_back({f.src, f.dst, static_cast<size_t>(f.bytes)});
      }
      // First-time peer enable can remap allocations. Finish it under the
      // exclusive runtime lock before taking any copy/device lock.
      for (const auto& [src_device, batch] : groups) {
        // The alternative here is one HIP call per fragment, not the gather
        // kernel whose crossover defines HsaShapeEligible for HbmCopyEngine.
        if (src_device >= 0 && src_device != dst_device && batch.size() >= 2 &&
            PeerAccess(src_device, dst_device) && PeerAccess(dst_device, src_device))
          eligible.insert(src_device);
      }
    }
    std::shared_lock<std::shared_mutex> shared(hip_mutex_);
    std::unique_lock<std::mutex> device_lock(DeviceMutex(dst_device));
    ScopedDevice scope(dst_device);
    if (!scope.ok()) {
      return {false, true, "hipSetDevice(" + std::to_string(dst_device) + ") failed"};
    }
    hipStream_t stream = StreamFor(dst_device);
    if (stream == nullptr) {
      return {false, true, "no copy stream on device " + std::to_string(dst_device)};
    }

    std::vector<Fragment> fallback;
    const auto started = std::chrono::steady_clock::now();
    size_t hsa_fragments = 0, hsa_batches = 0;
    // A preceding copy on this device may have timed out while we waited for
    // its lock. Do not submit another batch to the latched HSA path.
    if (hsa && mori::umbp::HsaBatchCopyAvailable()) {
      std::vector<mori::umbp::HsaCopyBatch> batches;
      for (const auto& [src_device, batch] : groups) {
        if (!eligible.count(src_device)) continue;
        mori::umbp::HsaCopyBatch plan;
        plan.src_device = src_device;
        plan.dst_device = dst_device;
        plan.fragments = batch.data();
        plan.count = batch.size();
        batches.push_back(plan);
      }
      // Post every source before waiting, so independent source engines can
      // work concurrently. The helper accounts for all submitted operations.
      if (!batches.empty()) mori::umbp::HsaBatchCopyMany(batches.data(), batches.size());
      size_t next_batch = 0;
      for (const auto& [src_device, batch] : groups) {
        bool taken = false;
        if (eligible.count(src_device)) {
          const auto& plan = batches[next_batch++];
          if (plan.status == mori::umbp::HsaCopyStatus::kFailed) {
            // PoolManager retains source pins/destination writers and quarantines
            // the pool when drained=false. Never turn this into a HIP fallback.
            return {false, false, "L1 HSA completion unknown: " + plan.error};
          }
          taken = plan.status == mori::umbp::HsaCopyStatus::kDone;
          if (taken) {
            hsa_fragments += batch.size();
            ++hsa_batches;
          } else {
            std::lock_guard<std::mutex> lock(warnings_mutex_);
            if (warned_pairs_.insert({src_device, dst_device}).second)
              MORI_UMBP_WARN("[L1HsaBatch] {} -> {} not taken: {}; using HIP D2D", src_device,
                             dst_device, plan.error);
          }
        }
        if (!taken) {
          for (const auto& f : batch) fallback.push_back({f.dst, f.src, f.bytes, src_device});
        }
      }
    } else {
      fallback = fragments;
    }

    // Every HSA group is already complete here. A HIP stream error alone
    // does not prove that its work is still outstanding: try the device drain
    // used by the original tracked-copy contract before quarantining a pool.
    const auto failed_hip = [&](std::string error) -> CopyOutcome {
      device_lock.unlock();
      shared.unlock();
      std::string drain_error;
      const bool drained = Synchronize(dst_device, &drain_error);
      if (!drained) error += "; " + drain_error;
      return {false, drained, std::move(error)};
    };
    for (const Fragment& f : fallback) {
      const hipError_t err = hipMemcpyAsync(f.dst, f.src, static_cast<size_t>(f.bytes),
                                            hipMemcpyDeviceToDevice, stream);
      if (err != hipSuccess) {
        const hipError_t drain = hipStreamSynchronize(stream);
        if (drain == hipSuccess) return {false, true, HipError("hipMemcpyAsync D2D", err)};
        return failed_hip(HipError("hipMemcpyAsync D2D", err));
      }
    }
    if (!fallback.empty()) {
      const hipError_t err = hipStreamSynchronize(stream);
      if (err != hipSuccess) return failed_hip(HipError("hipStreamSynchronize", err));
    }
    const char* trace = std::getenv("UMBP_L1_HSA_TRACE");
    if (trace != nullptr && std::strcmp(trace, "1") == 0) {
      const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      MORI_UMBP_INFO(
          "[L1HsaBatch] dst={} fragments={} hsa_fragments={} source_batches={} "
          "hip_fragments={} micros={}",
          dst_device, fragments.size(), hsa_fragments, hsa_batches, fallback.size(), micros);
    }
    return {true, true, {}};
  }

  // A device-to-device copy is not guaranteed to have landed when hipMemcpy
  // returns, and the caller hands these bytes to another process next.
  bool Synchronize(int device, std::string* error) override {
    std::unique_lock<std::shared_mutex> hip_lock(hip_mutex_);
    ScopedDevice scope(device);
    const hipError_t err = scope.ok() ? hipDeviceSynchronize() : hipErrorInvalidDevice;
    if (err != hipSuccess) {
      *error = HipError("hipDeviceSynchronize", err);
      return false;
    }
    return true;
  }

 private:
  std::mutex& DeviceMutex(int device) {
    std::lock_guard<std::mutex> lock(table_mutex_);
    return device_mutex_[device];
  }

  bool PeerAccess(int source, int target) {
    const auto key = std::make_pair(source, target);
    {
      std::shared_lock<std::shared_mutex> lock(hip_mutex_);
      const auto cached = peer_access_.find(key);
      if (cached != peer_access_.end()) return cached->second;
    }
    std::unique_lock<std::shared_mutex> lock(hip_mutex_);
    const auto cached = peer_access_.find(key);
    if (cached != peer_access_.end()) return cached->second;
    int capable = 0;
    if (hipDeviceCanAccessPeer(&capable, source, target) != hipSuccess) {
      (void)hipGetLastError();
      return false;  // Runtime errors can be transient; try again next time.
    }
    if (!capable) return peer_access_[key] = false;
    ScopedDevice source_scope(source);
    if (!source_scope.ok()) {
      (void)hipGetLastError();
      return false;
    }
    const hipError_t result = hipDeviceEnablePeerAccess(target, 0);
    if (result != hipSuccess) (void)hipGetLastError();
    if (result != hipSuccess && result != hipErrorPeerAccessAlreadyEnabled) return false;
    return peer_access_[key] = true;
  }

  // The device is current. Created once and kept: a pool's copies all go here.
  // A failed creation is not remembered, so the next copy tries again.
  hipStream_t StreamFor(int device) {
    std::lock_guard<std::mutex> lock(table_mutex_);
    auto found = streams_.find(device);
    if (found != streams_.end()) return found->second;
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) return nullptr;
    streams_[device] = stream;
    return stream;
  }

  std::shared_mutex hip_mutex_;
  std::mutex table_mutex_;
  std::mutex warnings_mutex_;
  std::set<std::pair<int, int>> warned_pairs_;
  std::map<std::pair<int, int>, bool> peer_access_;
  std::map<int, std::mutex> device_mutex_;
  std::map<int, hipStream_t> streams_;
};

class HostMemoryApi final : public MemoryApi {
 public:
  bool Allocate(int /*device*/, uint64_t bytes, void** base, ExportedMemory* exported,
                std::string* error) override {
    void* ptr = std::calloc(1, static_cast<size_t>(bytes));
    if (ptr == nullptr) {
      *error = "calloc failed";
      return false;
    }
    exported->kind = "host";
    exported->handle.clear();
    *base = ptr;
    return true;
  }
  void Free(int /*device*/, void* base, uint64_t /*bytes*/) override { std::free(base); }
  // In-process stand-in for an exported allocation: the handle carries the
  // allocation's address (8 bytes, little-endian).
  bool Import(int /*device*/, const std::string& handle, uint64_t offset, void** base,
              void** mapped, std::string* error) override {
    uint64_t address = 0;
    if (handle.size() != sizeof(address)) {
      *error = "a host handle is an 8-byte address";
      return false;
    }
    std::memcpy(&address, handle.data(), sizeof(address));
    *mapped = reinterpret_cast<void*>(address);
    *base = static_cast<char*>(*mapped) + offset;
    return true;
  }
  void Unimport(int /*device*/, void* /*mapped*/) override {}
  bool Copy(int /*dst_device*/, void* dst, int /*src_device*/, const void* src, uint64_t bytes,
            std::string* /*error*/) override {
    std::memcpy(dst, src, static_cast<size_t>(bytes));
    return true;
  }
  bool Synchronize(int /*device*/, std::string* /*error*/) override { return true; }
};

bool SameLayout(const Layout& a, const Layout& b) {
  if (a.num_slots != b.num_slots || a.regions.size() != b.regions.size()) return false;
  for (size_t i = 0; i < a.regions.size(); ++i) {
    if (a.regions[i].offset != b.regions[i].offset ||
        a.regions[i].unit_bytes != b.regions[i].unit_bytes ||
        a.regions[i].identity != b.regions[i].identity) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool MemoryApi::CopyBatch(int dst_device, const std::vector<Fragment>& fragments,
                          std::string* error) {
  for (const Fragment& f : fragments) {
    if (!Copy(dst_device, f.dst, f.src_device, f.src, f.bytes, error)) return false;
  }
  return fragments.empty() || Synchronize(dst_device, error);
}

std::shared_ptr<MemoryApi> MakeHipMemoryApi() { return std::make_shared<HipMemoryApi>(); }
std::shared_ptr<MemoryApi> MakeHostMemoryApi() { return std::make_shared<HostMemoryApi>(); }

CopyOutcome MemoryApi::CopyBatchTracked(int device, const std::vector<Fragment>& fragments) {
  std::string error;
  if (CopyBatch(device, fragments, &error)) return {true, true, {}};
  // CopyBatch can fail after earlier submissions. A successful drain, not the
  // error itself, is what authorizes the caller to release pins and reuse slots.
  std::string drain_error;
  const bool drained = Synchronize(device, &drain_error);
  if (!drained) error += "; drain failed: " + drain_error;
  return {false, drained, error};
}

namespace {

CopyOutcome TryCopyBatch(MemoryApi& api, int device,
                         const std::vector<MemoryApi::Fragment>& fragments) {
  try {
    return api.CopyBatchTracked(device, fragments);
  } catch (const std::exception& e) {
    return {false, false, e.what()};
  } catch (...) {
    return {false, false, "copy backend threw without a completion proof"};
  }
}

Status TryUnimport(MemoryApi& api, int device, void* mapped) {
  try {
    api.Unimport(device, mapped);
    return {};
  } catch (const std::exception& e) {
    return Status::Error(e.what());
  } catch (...) {
    return Status::Error("unmap failed without a completion acknowledgement");
  }
}

uint32_t EnvCount(const char* name, uint32_t fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char* end = nullptr;
  const unsigned long value = std::strtoul(raw, &end, 10);
  return (end == raw || *end != '\0') ? fallback : static_cast<uint32_t>(value);
}

double EnvFraction(const char* name, double fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char* end = nullptr;
  const double value = std::strtod(raw, &end);
  return end == raw ? fallback : std::min(1.0, std::max(0.0, value));
}

// One line per this many evictions of a pool: how much it evicts and how much
// of that another pool still holds.
constexpr uint64_t kEvictionLogEvery = 16384;
// One line per this many slots of a pool written to the backing store.
constexpr uint64_t kStoreLogEvery = 8192;
// Slots one round of writing ahead copies.
constexpr size_t kAheadBatch = 128;
// A store call carries at least this many slots before a write-back or a
// load is split over several.
constexpr size_t kStoreCallSlots = 16;
// How long the writer waits when it found nothing to write, and when the
// store took nothing of what it offered.
constexpr std::chrono::milliseconds kAheadIdle{20};
constexpr std::chrono::milliseconds kAheadRefused{500};
// Cached slots the writer ahead walks before it gives the lock up, and how
// much longer than a walk it then leaves the lock alone: a pool holds
// hundreds of thousands of slots, nearly all of them written already, and
// every call of every engine needs the lock the walk is made under.
constexpr size_t kAheadSlice = 2048;
constexpr int kAheadRest = 9;
// Published slots the writer looks at in one round for ones that have landed,
// and the run of ones that have not at which it stops looking.
constexpr size_t kFreshScan = 8192;
constexpr size_t kFreshUnsettledRun = 64;
// One line per this many keys the store said it dropped.
constexpr uint64_t kStoreDropLogEvery = 65536;
// Load and remove: keys per store call, tries per key, the wait between
// tries, and one log line per this many keys given up.
constexpr size_t kRemoveBatch = 1024;
constexpr uint8_t kRemoveTries = 3;
constexpr std::chrono::milliseconds kRemoveRetry{2500};
constexpr uint64_t kRemoveLogEvery = 65536;
// Reservations: one log line per this many victims reserved in a pool and per
// this many waits on it, and one for any single wait at least this long.
constexpr uint64_t kReservationLogEvery = 8192;
constexpr uint64_t kReservationWaitLogEvery = 1024;
constexpr int64_t kReservationSlowWaitMicros = 1000000;
// How long the report of a stuck call tries for the pool manager's lock.
constexpr int kLockProbes = 20;
constexpr std::chrono::milliseconds kLockProbeGap{10};

// What tells one cut of a slot from another in the store's key space.
uint64_t HashUnits(uint64_t hash, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    hash ^= (value >> (8 * i)) & 0xFF;
    hash *= 1099511628211ULL;  // FNV-1a
  }
  return hash;
}

std::string NewIncarnation() {
  std::random_device random;
  std::string id;
  for (int i = 0; i < 4; ++i) id += std::to_string(random()) + "-";
  return id;
}
constexpr size_t kPeerKeys = 128;
constexpr size_t kPeerRegions = 4096;
constexpr size_t kPeerRegionBudget = 8192;
// Bound concurrent receipts, not the lifetime number of reads. Admission epochs
// fence late Acquire calls before released tombstones are reclaimed.
constexpr size_t kPeerReceipts = 65536;
constexpr size_t kPendingReleases = 1024;
constexpr auto kReadEpochDuration = std::chrono::seconds(60);
// Peer last copy: how long a peer whose Holds call failed is not asked again.
constexpr auto kPeerHoldsRetry = std::chrono::seconds(30);
uint64_t OperationEpoch(const std::string& operation) {
  const size_t colon = operation.find(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 == operation.size()) return 0;
  uint64_t epoch = 0;
  const auto parsed = std::from_chars(operation.data(), operation.data() + colon, epoch);
  return parsed.ec == std::errc{} && parsed.ptr == operation.data() + colon ? epoch : 0;
}
PeerReleaseResult ReleaseDrained(PeerApi& peer, const std::string& operation,
                                 const std::string& incarnation) {
  try {
    return peer.ReleaseRead(operation, incarnation, true);
  } catch (const std::exception& error) {
    return {Status::Error(error.what()), {}};
  } catch (...) {
    return {Status::Error("release threw without an acknowledgement"), {}};
  }
}
bool ValidPeerShape(const std::vector<std::string>& keys, const std::vector<uint64_t>& units) {
  return keys.size() <= kPeerKeys && !units.empty() && units.size() <= kPeerRegions &&
         keys.size() <= kPeerRegionBudget / units.size() &&
         std::all_of(units.begin(), units.end(), [](uint64_t n) { return n != 0; }) &&
         std::all_of(keys.begin(), keys.end(),
                     [](const std::string& k) { return !k.empty() && k.size() <= 1024; });
}

// Keep the single-device spelling and list multipart devices in part order.
// Commas separate pools in the owner's log.
template <typename Parts>
std::string PeerDevices(const Parts& parts) {
  std::string devices;
  for (const auto& part : parts) {
    if (!devices.empty()) devices += '+';
    devices += std::to_string(part.device);
  }
  return devices;
}

}  // namespace

// A store call or a copy between pools, from its start to its return.
class PoolManager::Flight {
 public:
  Flight(PoolManager* manager, const char* what, const std::string& pool, size_t slots,
         uint64_t bytes)
      : manager_(manager), id_(manager->BeginFlight(what, pool, slots, bytes)) {}
  ~Flight() { manager_->EndFlight(id_); }
  Flight(const Flight&) = delete;
  Flight& operator=(const Flight&) = delete;

 private:
  PoolManager* const manager_;
  const uint64_t id_;
};

class PoolManager::CallScope {
 public:
  CallScope(PoolManager* manager, CallKind kind) : count_(manager->calls_[kind]) {
    count_.fetch_add(1, std::memory_order_relaxed);
  }
  ~CallScope() { count_.fetch_sub(1, std::memory_order_relaxed); }
  CallScope(const CallScope&) = delete;
  CallScope& operator=(const CallScope&) = delete;

 private:
  std::atomic<int>& count_;
};

PoolManager::PoolManager(std::shared_ptr<MemoryApi> api, std::function<Clock::time_point()> now)
    : api_(std::move(api)),
      incarnation_(NewIncarnation()),
      now_(std::move(now)),
      epoch_expires_(now_() + kReadEpochDuration) {
  next_reservation_ = std::hash<std::string>{}(incarnation_);
  // On by default: with ranks copying each other's prefixes, plain LRU evicts
  // a conversation's only up-to-date copy while older duplicates of it stay.
  SetEvictionPolicy(EnvCount("UMBP_L1_KEEP_COPIES", 1));
  settled_first_ = EnvCount("UMBP_L1_GRANT_SETTLED_FIRST", 1) != 0;
  MORI_UMBP_INFO("[L1Pool] grants take settled slots first: {}", settled_first_ ? "on" : "off");
  SetPeerSource(EnvCount("UMBP_L1_PEER_SOURCE", 1) != 0);
  watchdog_ = std::thread(&PoolManager::Watchdog, this);
}

uint64_t PoolManager::ReadEpochLocked() {
  const auto now = now_();
  if (now >= epoch_expires_) {
    ++read_epoch_;
    epoch_expires_ = now + kReadEpochDuration;
    for (auto it = read_grants_.begin(); it != read_grants_.end();) {
      if (it->second.released || it->second.sources.empty())
        it = read_grants_.erase(it);
      else
        ++it;  // An admission deadline is never permission to release a live pin.
    }
  }
  return read_epoch_;
}

bool PoolManager::ReserveRelease(const std::string& operation, std::shared_ptr<PeerApi> peer,
                                 const std::string& incarnation) {
  std::lock_guard<std::mutex> lock(releases_mutex_);
  if (stop_releases_ || pending_releases_.size() >= kPendingReleases) return false;
  pending_releases_.emplace(operation, PendingRelease{std::move(peer), incarnation});
  if (!release_thread_.joinable()) release_thread_ = std::thread(&PoolManager::RetryReleases, this);
  return true;
}

void PoolManager::FinishRelease(const std::string& operation, const PeerReleaseResult& result) {
  std::lock_guard<std::mutex> lock(releases_mutex_);
  auto found = pending_releases_.find(operation);
  if (found == pending_releases_.end()) return;
  auto& pending = found->second;
  if (result.status.ok ||
      (!result.incarnation.empty() && result.incarnation != pending.incarnation)) {
    pending_releases_.erase(found);
  } else {
    pending.ready = true;
    pending.retry_at =
        Clock::now() + std::chrono::milliseconds(10u << std::min(pending.attempts++, 7u));
  }
  releases_changed_.notify_all();
}

void PoolManager::RetryReleases() {
  std::unique_lock<std::mutex> lock(releases_mutex_);
  while (!stop_releases_) {
    auto next = pending_releases_.end();
    for (auto it = pending_releases_.begin(); it != pending_releases_.end(); ++it) {
      if (it->second.ready &&
          (next == pending_releases_.end() || it->second.retry_at < next->second.retry_at))
        next = it;
    }
    if (next == pending_releases_.end()) {
      releases_changed_.wait(lock);
      continue;
    }
    if (next->second.retry_at > Clock::now()) {
      const auto retry_at = next->second.retry_at;
      releases_changed_.wait_until(lock, retry_at);
      continue;
    }
    const std::string operation = next->first;
    const PendingRelease pending = next->second;
    next->second.ready = false;
    lock.unlock();
    const auto result = ReleaseDrained(*pending.peer, operation, pending.incarnation);
    FinishRelease(operation, result);
    lock.lock();
  }
}

BackingStoreOptions BackingStoreOptionsFromEnv() {
  BackingStoreOptions options;
  options.ahead = EnvFraction("UMBP_L1_DRAM_AHEAD", 0.0);
  options.write_at_eviction = EnvCount("UMBP_L1_DRAM_WRITE_AT_EVICTION", 1) != 0;
  options.threads = std::max<uint32_t>(1, EnvCount("UMBP_L1_DRAM_THREADS", options.threads));
  options.release_held = EnvCount("UMBP_L1_STORE_EVICT_HELD", 1) != 0;
  options.remove_on_load = EnvCount("UMBP_L1_DRAM_LOAD_REMOVE", 0) != 0;
  options.remove_delay_ms = EnvCount("UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS", options.remove_delay_ms);
  options.peer_last_copy = EnvCount("UMBP_L1_PEER_LAST_COPY", 0) != 0;
  // Bounds what a peer that died costs: a value that does not parse is
  // refused with a warning, not read as a very long time.
  options.peer_last_copy_ttl_ms =
      GetEnvUint32("UMBP_L1_PEER_LAST_COPY_TTL_MS", options.peer_last_copy_ttl_ms);
  options.owner_retain_hot = EnvCount("UMBP_L1_OWNER_RETAIN_HOT", 0) != 0;
  if (const char* role = std::getenv("UMBP_L1_OWNERSHIP")) {
    if (std::strcmp(role, "prefill") == 0) options.ownership_role = OwnershipRole::kPrefill;
    if (std::strcmp(role, "decode") == 0) options.ownership_role = OwnershipRole::kDecode;
  }
  auto& guard = options.guard;
  guard.mbps = EnvCount("UMBP_L1_OWNER_GUARD_MBPS", 0);
  guard.slots = std::clamp(EnvCount("UMBP_L1_OWNER_GUARD_SLOTS", guard.slots), 1u, 32u);
  guard.bytes = uint64_t{std::clamp(EnvCount("UMBP_L1_OWNER_GUARD_MIB", 64), 1u, 256u)} << 20;
  guard.refuse_ms = std::min(100u, EnvCount("UMBP_L1_OWNER_GUARD_REFUSE_MS", guard.refuse_ms));
  guard.wait_ms = std::min(60000u, EnvCount("UMBP_L1_OWNER_GUARD_WAIT_MS", 0));
  guard.route_floor_us = std::min(100000u, EnvCount("UMBP_L1_OWNER_GUARD_ROUTE_US", 0));
  options.owner_initial_low_pct = EnvCount("UMBP_L1_OWNER_INITIAL_LOW_PCT", 0);
  options.owner_initial_high_pct = EnvCount("UMBP_L1_OWNER_INITIAL_HIGH_PCT", 0);
  options.owner_pressure_slots = EnvCount("UMBP_L1_OWNER_PRESSURE_SLOTS", 0);
  options.owner_steady_pressure_slots = EnvCount("UMBP_L1_OWNER_STEADY_PRESSURE_SLOTS", 0);
  options.owner_max_pct = EnvCount("UMBP_L1_OWNER_MAX_PCT", options.owner_max_pct);
  options.owner_batch = EnvCount("UMBP_L1_OWNER_BATCH", options.owner_batch);
  options.owner_timeout_ms = EnvCount("UMBP_L1_OWNER_TIMEOUT_MS", options.owner_timeout_ms);
  options.owner_grace_ms = EnvCount("UMBP_L1_OWNER_GRACE_MS", options.owner_grace_ms);
  options.owner_lead_ms =
      std::min<uint32_t>(10000, EnvCount("UMBP_L1_OWNER_LEAD_MS", options.owner_lead_ms));
  options.owner_high_cap_pct =
      std::min<uint32_t>(100, EnvCount("UMBP_L1_OWNER_HIGH_CAP_PCT", options.owner_high_cap_pct));
  options.owner_low_pct = EnvCount("UMBP_L1_OWNER_LOW_PCT", options.owner_low_pct);
  options.owner_demote_batch = EnvCount("UMBP_L1_OWNER_DEMOTE_BATCH", options.owner_demote_batch);
  options.owner_mbps = EnvCount("UMBP_L1_OWNER_MBPS", options.owner_mbps);
  const char* write = std::getenv("UMBP_L1_DRAM_WRITE");
  if (write != nullptr && *write != '\0') {
    const std::string policy(write);
    if (policy == "publish") {
      options.write_at_publish = true;
    } else if (policy == "adaptive") {
      options.adaptive = true;
    } else if (policy != "ahead") {
      MORI_UMBP_WARN("[L1Pool] unknown UMBP_L1_DRAM_WRITE={}: using ahead", policy);
    }
  }
  return options;
}

void PoolManager::SetBackingStore(std::shared_ptr<BackingStore> store,
                                  const BackingStoreOptions& options) {
  std::lock_guard<std::mutex> lock(mutex_);
  store_ = std::move(store);
  store_on_ = store_ != nullptr;
  store_options_ = options;
  owner_initial_ = false;
  store_pressure_ = false;
  store_options_.threads = std::max<uint32_t>(1, options.threads);
  if (!store_on_) return;
  stopping_ = false;
  // If ownership validation below falls back to ordinary writes, an
  // explicitly guarded decode server must still throttle those writes.
  if (options.ownership_role != OwnershipRole::kDecode) store_options_.guard.mbps = 0;
  if (store_options_.guard.mbps) {
    const auto& g = store_options_.guard;
    MORI_UMBP_INFO(
        "[L1Guard] decode mbps={} slots={} bytes={} calls_in_flight=1 "
        "refuse_ms={} foreground_wait_ms={} route_floor_us={}",
        g.mbps, g.slots, g.bytes, g.refuse_ms, g.wait_ms, g.route_floor_us);
  }
  if (options.ownership_role != OwnershipRole::kOff) {
    const bool decode = options.ownership_role == OwnershipRole::kDecode;
    if (!options.store_shared || !options.write_at_eviction || options.remove_on_load ||
        options.adaptive || !api_->SupportsFabric() || !peer_source_ ||
        options.owner_max_pct > 100 || !options.owner_batch || options.owner_batch > 128 ||
        !options.owner_timeout_ms || !options.owner_low_pct || options.owner_low_pct > 100 ||
        !options.owner_demote_batch || options.owner_demote_batch > kAheadBatch ||
        options.owner_timeout_ms > 60000 || options.owner_grace_ms > options.owner_timeout_ms ||
        (decode && (options.write_at_publish || options.ahead <= 0))) {
      MORI_UMBP_WARN(
          "[L1Pool] ownership disabled: incompatible role, limits, fabric or write policy");
      store_options_.ownership_role = OwnershipRole::kOff;
    } else {
      // An implicit last-copy promise from a peer must never supersede a
      // claim or make prefill discard a declined handoff.
      store_options_.peer_last_copy = false;
      MORI_UMBP_INFO(
          "[L1Pool] ownership role={} owner_max_pct={} batch={} grace_ms={} timeout_ms={}",
          decode ? "decode" : "prefill", options.owner_max_pct, options.owner_batch,
          options.owner_grace_ms, options.owner_timeout_ms);
      if (decode) {
        if (options.owner_initial_low_pct || options.owner_initial_high_pct) {
          if (options.owner_initial_low_pct &&
              options.owner_initial_low_pct <= options.owner_initial_high_pct &&
              options.owner_initial_high_pct <= 100) {
            owner_initial_ = true;
            MORI_UMBP_INFO("[L1Owner] initial low_pct={} high_pct={} until=local_drop",
                           options.owner_initial_low_pct, options.owner_initial_high_pct);
          } else {
            store_options_.owner_initial_low_pct = 0;
            store_options_.owner_initial_high_pct = 0;
            MORI_UMBP_WARN("[L1Owner] invalid initial marks, using steady policy");
          }
        }
        MORI_UMBP_INFO(
            "[L1Owner] pressure low_pct={} high_fraction={} demote_batch={} mbps={} "
            "pressure_slots={}",
            options.owner_low_pct, options.ahead, options.owner_demote_batch, options.owner_mbps,
            options.owner_pressure_slots);
      }
      if (decode && !owner_worker_.joinable())
        owner_worker_ = std::thread(&PoolManager::OwnershipWorker, this);
    }
  }
  const char* initial_policy = "";
  if (store_options_.adaptive) {
    initial_policy =
        "publish and retain loaded copies until pressure (UMBP_L1_DRAM_WRITE=adaptive); ";
  } else if (store_options_.write_at_publish) {
    initial_policy =
        "every block is written once its publish has landed (UMBP_L1_DRAM_WRITE=publish); "
        "what that misses, ";
  }
  MORI_UMBP_INFO(
      "[L1Pool] backing store: {}a key's last L1 copy is written {}{}, over {} store calls at "
      "once",
      initial_policy,
      store_options_.write_at_eviction ? "at its eviction" : "only ahead of its eviction",
      store_options_.write_at_eviction && store_options_.ahead > 0 ? " and ahead of it" : "",
      store_options_.threads);
  MORI_UMBP_INFO(
      "[L1Pool] backing store eviction: a key the store drops while a pool holds it is written "
      "again before its last L1 copy goes; keys the pools hold are {} to a store that must evict "
      "(UMBP_L1_STORE_EVICT_HELD={})",
      store_options_.release_held ? "named first" : "not named",
      store_options_.release_held ? 1 : 0);
  if (store_options_.peer_last_copy && !store_options_.store_shared) {
    MORI_UMBP_WARN(
        "[L1Pool] peer last copy is switched off: this server's store is not one its peers "
        "write to (no master), so a block left to a peer could not be read back from here");
    store_options_.peer_last_copy = false;
  }
  if (store_options_.peer_last_copy) {
    MORI_UMBP_INFO(
        "[L1Pool] peer last copy: a last copy a peer said it holds less than {} ms ago is neither "
        "written ahead nor written at its eviction (UMBP_L1_PEER_LAST_COPY=1); the peer has to "
        "write it when its own copy goes",
        store_options_.peer_last_copy_ttl_ms);
    if (store_options_.ahead <= 0 || !PeerLastCopyLocked()) {
      MORI_UMBP_WARN(
          "[L1Pool] peer last copy changes nothing here: the peers are asked by the writer ahead "
          "(UMBP_L1_DRAM_AHEAD={}), and only peers that are fetch sources (peers={}, "
          "UMBP_L1_PEER_SOURCE={})",
          store_options_.ahead, peers_.size(), peer_source_ ? 1 : 0);
    }
  }
  if ((store_options_.ahead > 0 || WriteAtPublishLocked()) && !store_worker_.joinable()) {
    stopping_ = false;
    store_worker_ = std::thread(&PoolManager::StoreWorker, this);
  }
  if (store_options_.remove_on_load && !store_options_.write_at_eviction) {
    MORI_UMBP_WARN(
        "[L1Pool] load and remove is off: with UMBP_L1_DRAM_WRITE_AT_EVICTION=0 a block the store "
        "gave up would not be written again");
    store_options_.remove_on_load = false;
  }
  if (store_options_.adaptive && store_options_.ahead <= 0 && !store_options_.write_at_eviction) {
    MORI_UMBP_WARN(
        "[L1Pool] UMBP_L1_DRAM_WRITE=adaptive with UMBP_L1_DRAM_AHEAD=0 and "
        "UMBP_L1_DRAM_WRITE_AT_EVICTION=0: once the store asks for space no block is written any "
        "more, and a last L1 copy evicted after that is lost");
  }
  if (store_options_.remove_on_load) {
    MORI_UMBP_INFO(
        "[L1Pool] load and remove{}: the store gives up a block {} ms after a pool has loaded it "
        "(UMBP_L1_DRAM_LOAD_REMOVE=1); the block is written again when its last L1 copy goes",
        store_options_.adaptive ? " after pressure" : "", store_options_.remove_delay_ms);
    if (!remove_worker_.joinable()) {
      stopping_ = false;
      remove_worker_ = std::thread(&PoolManager::RemoveWorker, this);
    }
  }
}

void PoolManager::StopStoreWorker() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
    if (store_options_.ownership_role != OwnershipRole::kOff) {
      for (const auto& entry : pools_) OwnerStatsLocked(*entry.second);
    }
  }
  store_wake_.notify_all();
  remove_wake_.notify_all();
  reservation_wake_.notify_all();
  owner_wake_.notify_all();
  if (owner_worker_.joinable()) owner_worker_.join();
  if (store_worker_.joinable()) store_worker_.join();
  if (reservation_worker_.joinable()) reservation_worker_.join();
  {
    std::lock_guard<std::mutex> guard(guard_mutex_);
    if (guard_stats_.calls) LogGuardLocked();
  }
  if (remove_worker_.joinable()) {
    if (std::this_thread::get_id() == remove_worker_.get_id()) {
      // Destroyed from inside the remover's own store call: it cannot join
      // itself. It sees this once the call returns, and leaves.
      remove_alive_->store(false);
      remove_worker_.detach();
    } else {
      remove_worker_.join();
    }
  }
}

void PoolManager::StopBackingStore() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    store_on_ = false;
  }
  StopStoreWorker();
}

void PoolManager::SetEvictionPolicy(uint32_t keep_copies) {
  std::lock_guard<std::mutex> lock(mutex_);
  keep_copies_ = keep_copies;
  MORI_UMBP_INFO("[L1Pool] eviction policy: keep_copies={}", keep_copies_);
}

void PoolManager::Holders::push_back(const Holder& holder) {
  if (more_.empty() && size_ < kInline) {
    inline_[size_++] = holder;
    return;
  }
  if (more_.empty()) more_.assign(inline_, inline_ + size_);
  more_.push_back(holder);
  ++size_;
}

void PoolManager::Holders::erase(size_t i) {
  std::move(begin() + i + 1, end(), begin() + i);
  --size_;
  if (!more_.empty()) more_.pop_back();
}

void PoolManager::Holders::move_to_back(size_t i) {
  std::rotate(begin() + i, begin() + i + 1, end());
}

size_t PoolManager::Holders::find(const Pool* pool) const {
  for (size_t i = 0; i < size_; ++i) {
    if ((*this)[i].pool == pool) return i;
  }
  return size_;
}

void PoolManager::PushBack(Pool* pool, SlotList* list, uint32_t slot) {
  Slot& s = pool->slots[slot];
  s.prev = list->tail;
  s.next = kNoSlot;
  if (list->tail != kNoSlot) {
    pool->slots[list->tail].next = slot;
  } else {
    list->head = slot;
  }
  list->tail = slot;
  ++list->size;
}

void PoolManager::PushFront(Pool* pool, SlotList* list, uint32_t slot) {
  Slot& s = pool->slots[slot];
  s.prev = kNoSlot;
  s.next = list->head;
  if (list->head != kNoSlot) {
    pool->slots[list->head].prev = slot;
  } else {
    list->tail = slot;
  }
  list->head = slot;
  ++list->size;
}

void PoolManager::Unlink(Pool* pool, SlotList* list, uint32_t slot) {
  Slot& s = pool->slots[slot];
  if (s.prev != kNoSlot) {
    pool->slots[s.prev].next = s.next;
  } else {
    list->head = s.next;
  }
  if (s.next != kNoSlot) {
    pool->slots[s.next].prev = s.prev;
  } else {
    list->tail = s.prev;
  }
  s.prev = s.next = kNoSlot;
  --list->size;
}

void PoolManager::SetGrantSettledFirst(bool on) {
  std::lock_guard<std::mutex> lock(mutex_);
  settled_first_ = on;
}

void PoolManager::SetPeerSource(bool on) {
  std::lock_guard<std::mutex> lock(mutex_);
  peer_source_ = on;
  MORI_UMBP_INFO(
      "[L1Pool] pools as each other's fetch sources: {}",
      on ? "on"
         : "off (UMBP_L1_PEER_SOURCE=0): a key is fetched from the backing store or not at "
           "all, every copy is written there as a last copy, eviction is least recently released");
}

void PoolManager::UncacheLocked(Pool* pool, uint32_t slot) {
  Slot& s = pool->slots[slot];
  Unlink(pool, s.kept ? &pool->kept : &pool->lru, slot);
  s.kept = false;
}

bool PoolManager::IsSpareLocked(const Pool* pool, uint32_t slot) const {
  const Slot& s = pool->slots[slot];
  if (s.content == nullptr || (s.secondary && !store_options_.owner_retain_hot)) return true;
  // Holders stand oldest first (`HolderAddedLocked`, `HolderUsedLocked`): the
  // last `keep_copies_` are the copies worth keeping, every older one is spare.
  const Holders& list = s.content->second;
  const uint32_t keep = KeepCopiesLocked();
  if (list.size() <= keep) return false;
  for (size_t i = list.size() - keep; i < list.size(); ++i) {
    if (list[i].pool == pool && list[i].slot == slot) return false;
  }
  return true;
}

void PoolManager::HolderAddedLocked(Holders* holders) {
  if (holders->primary) RefreshIdleLocked((*holders)[0].pool->content_group, holders);
  const uint32_t keep = KeepCopiesLocked();
  if (keep == 0 || holders->size() <= keep) return;
  // The newest holder stands last. The one it pushed out of the newest
  // `keep_copies_` is spare from now on: if its pool had set it aside as a copy
  // to keep, it is that pool's coldest spare copy.
  const Holder& h = (*holders)[holders->size() - 1 - keep];
  Slot& s = h.pool->slots[h.slot];
  if (s.state == SlotState::kCached && s.kept) {
    Unlink(h.pool, &h.pool->kept, h.slot);
    PushFront(h.pool, &h.pool->lru, h.slot);
    s.kept = false;
  }
}

void PoolManager::HolderUsedLocked(Pool* pool, uint32_t slot) {
  if (KeepCopiesLocked() == 0) return;
  const Slot& s = pool->slots[slot];
  if (s.content == nullptr) return;
  Holders& list = s.content->second;
  if (list.size() < 2) return;
  size_t mine = 0;
  while (mine < list.size() && !(list[mine].pool == pool && list[mine].slot == slot)) ++mine;
  if (mine + 1 >= list.size()) return;
  // The copy an engine has just taken for a request is the newest one.
  list.move_to_back(mine);
  HolderAddedLocked(&list);
}

PoolManager::~PoolManager() {
  StopStoreWorker();
  {
    std::lock_guard<std::mutex> lock(flights_mutex_);
    watchdog_stop_ = true;
  }
  watchdog_wake_.notify_all();
  if (watchdog_.joinable()) watchdog_.join();
  {
    std::unique_lock<std::mutex> lock(releases_mutex_);
    // Give confirmed-drained releases a bounded final retry opportunity. Unknown
    // copies are never made ready and remain pinned on their owners.
    releases_changed_.wait_for(lock, std::chrono::seconds(2),
                               [&] { return pending_releases_.empty(); });
    stop_releases_ = true;
    releases_changed_.notify_all();
  }
  if (release_thread_.joinable()) release_thread_.join();
  if (!pending_releases_.empty()) {
    MORI_UMBP_WARN(
        "[L1Peer] shutdown with {} unconfirmed reads; owners retain pins until coordinated drain",
        pending_releases_.size());
  }
  std::vector<Part> parts;
  bool retained = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    retained = !retained_parts_.empty();
    for (auto& entry : pools_) {
      Pool& pool = *entry.second;
      if (pool.busy != 0 || pool.quarantined) {
        retained = true;
        continue;
      }
      for (Part& part : pool.parts) parts.push_back(std::move(part));
    }
    pools_.clear();
  }
  for (Part& part : parts) {
    const Status status = ReleasePart(part);
    if (!status.ok) {
      retained = true;
      MORI_UMBP_WARN("[L1Pool] shutdown retaining mapping: {}", status.error);
    }
  }
  if (retained) {
    (void)new std::shared_ptr<MemoryApi>(api_);
    (void)new std::shared_ptr<BackingStore>(store_);
  }
}

bool PoolManager::HasPendingCopies() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!retained_parts_.empty()) return true;
  return std::any_of(pools_.begin(), pools_.end(), [](const auto& entry) {
    return entry.second->busy != 0 || entry.second->quarantined;
  });
}

// ----------------------------- backing store ------------------------------ //

PoolManager::StoreCall PoolManager::StoreCallLocked(const Pool* pool) const {
  StoreCall call;
  if (!BackedLocked(pool) || pool->content_group == nullptr) return call;
  call.store = store_;
  call.generation = pool->content_group->generation;
  call.space = pool->space_prefix + "/" + std::to_string(call.generation);
  call.threads = store_options_.threads;
  call.guard = store_options_.guard;
  return call;
}

bool PoolManager::LastCopyLocked(const Slot& slot) const {
  return slot.content != nullptr && (!peer_source_ || slot.content->second.size() <= 1);
}

bool PoolManager::PeerHeldLocked(const Slot& slot) const {
  return store_options_.peer_last_copy && slot.peer_held &&
         now_() - slot.peer_held_at <
             std::chrono::milliseconds(store_options_.peer_last_copy_ttl_ms);
}

bool PoolManager::WithdrawPeerAnswerLocked(const Holders& holders, Clock::time_point at) {
  bool had = false;
  for (const Holder& holder : holders) {
    Slot& slot = holder.pool->slots[holder.slot];
    had = had || slot.peer_held;
    slot.peer_held = false;
    slot.peer_withdrawn_at = at;
  }
  return had;
}

bool PoolManager::WithdrawPeerAnswerLocked(const Holders& holders) {
  return store_options_.peer_last_copy && WithdrawPeerAnswerLocked(holders, now_());
}

bool PoolManager::WithdrawPeerAnswersLocked(Group* group) {
  if (!store_options_.peer_last_copy) return false;
  bool had = false;
  const auto at = now_();
  for (const auto& entry : group->content) had = WithdrawPeerAnswerLocked(entry.second, at) || had;
  return had;
}

bool PoolManager::NeedsWriteBackLocked(const Pool* pool, const Slot& slot) const {
  // `Holds` promises a peer what this and the eviction in `TakeFreeLocked`
  // write (`WritesLastCopyLocked`): keep the three in step.
  // A write in flight counts as done: the slot it reads is pinned, so this is
  // another holder's copy of a key about to be in the store.
  return BackedLocked(pool) && LastCopyLocked(slot) && ResponsibleLocked(slot) &&
         !slot.content->second.stored && !slot.content->second.writing;
}

void PoolManager::AppendFragments(const Pool& pool, uint32_t slot,
                                  std::vector<BackingStore::Fragment>* out) {
  for (const auto& [p, r] : pool.region_order) {
    const Part& part = pool.parts[p];
    const Region& region = part.layout.regions[r];
    out->push_back(BackingStore::Fragment{
        static_cast<char*>(part.base) + region.offset + uint64_t{slot} * region.unit_bytes,
        region.unit_bytes});
  }
}

// The store copies a call's blocks on the thread that makes the call, so a
// burst of slots goes out as a few calls side by side.
std::vector<bool> PoolManager::StoreBlocks(const StoreCall& call,
                                           std::vector<BackingStore::Block> blocks, bool write,
                                           size_t* duplicates) {
  const size_t count = blocks.size();
  const auto one_call = [&](const std::vector<BackingStore::Block>& part) {
    try {
      std::vector<bool> done;
      if (write && duplicates && call.threads == 1) {
        done = call.store->WriteAccounted(call.space, part, duplicates);
        if (done.size() != part.size()) *duplicates = 0;
      } else {
        done = write ? call.store->Write(call.space, part) : call.store->Read(call.space, part);
      }
      done.resize(part.size(), false);
      return done;
    } catch (const BackingStoreCompletionUnknown&) {
      throw;
    } catch (const std::exception& error) {
      throw BackingStoreCompletionUnknown(error.what());
    } catch (...) {
      throw BackingStoreCompletionUnknown("store threw without a completion proof");
    }
  };
  const size_t calls = std::min<size_t>(call.threads, std::max<size_t>(1, count / kStoreCallSlots));
  if (calls <= 1) return one_call(blocks);
  std::vector<std::vector<BackingStore::Block>> parts(calls);
  std::vector<size_t> first(calls + 1, 0);
  for (size_t c = 0; c < calls; ++c) {
    first[c + 1] = first[c] + count / calls + (c < count % calls ? 1 : 0);
    parts[c].assign(std::make_move_iterator(blocks.begin() + first[c]),
                    std::make_move_iterator(blocks.begin() + first[c + 1]));
  }
  std::vector<std::vector<bool>> done(calls);
  std::vector<std::exception_ptr> errors(calls);
  const auto run = [&](size_t c) {
    try {
      done[c] = one_call(parts[c]);
    } catch (...) {
      errors[c] = std::current_exception();
    }
  };
  std::vector<std::thread> workers;
  for (size_t c = 1; c < calls; ++c) workers.emplace_back(run, c);
  run(0);
  for (std::thread& worker : workers) worker.join();
  for (const auto& error : errors)
    if (error) std::rethrow_exception(error);
  std::vector<bool> all;
  all.reserve(count);
  for (const std::vector<bool>& part : done) all.insert(all.end(), part.begin(), part.end());
  return all;
}

// Each D manager has one permit for all pools and both write paths. The
// caller retains its own pins and busy reference. Queuing and I/O take
// neither the manager mutex nor a read permit. Requeue at the tail after
// each chunk so a large foreground batch cannot monopolize the writer.
bool PoolManager::AdmitWrite(const WriteGuardOptions& limit, uint64_t bytes, size_t count,
                             bool ahead, Clock::time_point deadline, size_t remaining) {
  const auto start = Clock::now();
  std::unique_lock<std::mutex> lock(guard_mutex_);
  const auto ticket = guard_queue_.insert(guard_queue_.end(), 0);
  auto& g = guard_stats_;
  g.waiting = guard_queue_.size();
  g.peak_waiting = std::max(g.peak_waiting, g.waiting);
  bool admitted = false;
  for (;;) {
    const auto now = Clock::now();
    if (g.unknown_slots || now >= deadline) break;
    const bool first = ticket == guard_queue_.begin() && g.active_slots == 0;
    if (first && now >= guard_next_) {
      // Reserve for all payload and for the minimum route interval. No later
      // caller can enter until the current result is reconciled under this lock.
      guard_next_ = now + std::chrono::microseconds(std::max<uint64_t>(
                              limit.route_floor_us, (bytes + limit.mbps - 1) / limit.mbps));
      g.active_slots = count;
      g.peak_slots = std::max(g.peak_slots, g.active_slots);
      g.peak_bytes = std::max(g.peak_bytes, bytes);
      ++g.calls;
      g.bytes += bytes;
      (ahead ? g.ahead_slots : g.foreground_slots) += count;
      admitted = true;
      break;
    }
    const auto wake = first ? std::min(deadline, guard_next_) : deadline;
    if (wake == Clock::time_point::max())
      guard_wake_.wait(lock);
    else
      guard_wake_.wait_until(lock, wake);
  }
  const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start);
  g.wait_us += waited.count();
  g.peak_wait_us = std::max<uint64_t>(g.peak_wait_us, waited.count());
  guard_queue_.erase(ticket);
  g.waiting = guard_queue_.size();
  if (!admitted) {
    // No operation was submitted for this tail. Unknown completion on
    // another call still owns the permit until the process is replaced.
    if (g.unknown_slots)
      g.stopped_slots += remaining;
    else
      g.shed_slots += remaining;
    if (!ahead) g.unissued_foreground += remaining;
    if (g.shed_slots + g.stopped_slots == remaining ||
        (g.shed_slots + g.stopped_slots) / kStoreLogEvery !=
            (g.shed_slots + g.stopped_slots - remaining) / kStoreLogEvery)
      LogGuardLocked();
    guard_wake_.notify_all();
  }
  return admitted;
}

void PoolManager::FinishWrite(const WriteGuardOptions& limit, size_t written, bool unknown,
                              size_t tail, size_t duplicates, uint64_t unit) {
  std::lock_guard<std::mutex> lock(guard_mutex_);
  auto& g = guard_stats_;
  const auto count = g.active_slots;
  if (unknown) {
    // Never replace a permit for DMA which may still read the source.
    // The caller also quarantines the owning pool and retains the pins.
    guard_stopped_ = true;
    g.unknown_slots += count;
    g.quarantined_tail += tail;
    MORI_UMBP_ERROR("[L1Guard] completion unknown, stopping D writes until restart");
  } else {
    g.active_slots = 0;
    g.accepted_slots += written;
    // One active batch of equally sized, complete PP blocks. A duplicate
    // saves payload time, never the metadata floor. Refusals pay full price.
    // Keep the issue origin at admission, so idle time cannot build credit.
    if (limit.route_floor_us && duplicates && duplicates <= written && written <= count) {
      const auto period = [&](uint64_t n) {
        return std::max<uint64_t>(limit.route_floor_us, (n * unit + limit.mbps - 1) / limit.mbps);
      };
      const auto saved = period(count) - period(count - duplicates);
      guard_next_ -= std::chrono::microseconds(saved);
      g.duplicate_slots += duplicates;
      g.duplicate_bytes += duplicates * unit;
      g.credited_us += saved;
    }
    g.refused_slots += count - written;
    if (!written && limit.refuse_ms) {
      ++g.backoffs;
      guard_next_ =
          std::max(guard_next_, Clock::now() + std::chrono::milliseconds(limit.refuse_ms));
    }
  }
  if (unknown || g.calls == 1 || (g.ahead_slots + g.foreground_slots) % kStoreLogEvery < count)
    LogGuardLocked();
  guard_wake_.notify_all();
}

WriteGuardStats PoolManager::GuardStats() const {
  std::lock_guard<std::mutex> lock(guard_mutex_);
  return guard_stats_;
}

void PoolManager::LogGuardLocked() const {
  const auto& g = guard_stats_;
  MORI_UMBP_INFO(
      "[L1Guard] calls={} fg={} ahead={} bytes={} accepted={} refused={} shed={} stopped={} "
      "unissued_fg={} unknown={} retained_tail={} active={} waiting={} peak_waiting={} "
      "peak_slots={} "
      "peak_bytes={} wait_us={} peak_wait_us={} backoffs={} duplicates={} duplicate_bytes={} "
      "credited_us={}",
      g.calls, g.foreground_slots, g.ahead_slots, g.bytes, g.accepted_slots, g.refused_slots,
      g.shed_slots, g.stopped_slots, g.unissued_foreground, g.unknown_slots, g.quarantined_tail,
      g.active_slots, g.waiting, g.peak_waiting, g.peak_slots, g.peak_bytes, g.wait_us,
      g.peak_wait_us, g.backoffs, g.duplicate_slots, g.duplicate_bytes, g.credited_us);
}

size_t PoolManager::WriteGuarded(Pool* pool, const std::vector<StoreSlot>& slots, StoreCall call,
                                 bool ahead, Clock::time_point started, std::vector<bool>& stored) {
  const auto& limit = call.guard;
  const auto deadline = !ahead && limit.wait_ms ? started + std::chrono::milliseconds(limit.wait_ms)
                                                : Clock::time_point::max();
  uint64_t unit = 0;
  for (const auto& [part, region] : pool->region_order)
    unit += pool->parts[part].layout.regions[region].unit_bytes;
  // A key is indivisible across its PP parts. If it is itself larger than
  // the target use a single complete key and account its actual byte size.
  const size_t batch = std::max<uint64_t>(1, std::min<uint64_t>(limit.slots, limit.bytes / unit));
  call.threads = 1;  // One permit is one synchronous backend batch.
  size_t first = 0;
  while (first < slots.size()) {
    const size_t count = std::min(batch, slots.size() - first);
    const uint64_t bytes = count * unit;
    std::vector<BackingStore::Block> blocks(count);
    for (size_t i = 0; i < count; ++i) {
      const auto& s = slots[first + i];
      blocks[i].key = s.key;
      AppendFragments(*pool, s.slot, &blocks[i].fragments);
    }
    if (!AdmitWrite(limit, bytes, count, ahead, deadline, slots.size() - first)) break;
    std::vector<bool> result;
    size_t duplicates = 0;
    try {
      Flight flight(this, ahead ? "guarded ahead" : "guarded eviction", pool->id, count, bytes);
      result = StoreBlocks(call, std::move(blocks), /*write=*/true,
                           limit.route_floor_us ? &duplicates : nullptr);
    } catch (...) {
      FinishWrite(limit, 0, /*unknown=*/true, slots.size() - first - count);
      throw;
    }
    FinishWrite(limit, std::count(result.begin(), result.end(), true), /*unknown=*/false, 0,
                duplicates, unit);
    std::copy(result.begin(), result.end(), stored.begin() + first);
    first += count;
  }
  return first;
}

std::vector<bool> PoolManager::WriteBack(Pool* pool, const std::vector<StoreSlot>& slots,
                                         const StoreCall& call, bool ahead) {
  std::vector<bool> stored(slots.size(), false);
  if (slots.empty()) return stored;
  const auto started = std::chrono::steady_clock::now();
  // Known as in flight from before the store is asked: a drop of one of these
  // keys the store reports from here on is a drop this write may have missed.
  std::vector<std::string> flight_keys;
  if (call.store != nullptr) {
    flight_keys.reserve(slots.size());
    for (const StoreSlot& slot : slots) flight_keys.push_back(slot.key);
    BeginStoreFlight(call, flight_keys);
  }
  size_t offered = slots.size();
  if (call.store != nullptr && call.guard.mbps) {
    offered = WriteGuarded(pool, slots, call, ahead, started, stored);
  } else if (call.store != nullptr) {
    std::vector<BackingStore::Block> blocks(slots.size());
    uint64_t bytes = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
      blocks[i].key = slots[i].key;
      AppendFragments(*pool, slots[i].slot, &blocks[i].fragments);
      for (const BackingStore::Fragment& fragment : blocks[i].fragments) bytes += fragment.bytes;
    }
    Flight flight(this, ahead ? "store write" : "store write at eviction", pool->id, slots.size(),
                  bytes);
    stored = StoreBlocks(call, std::move(blocks), /*write=*/true);
  }
  const size_t written = static_cast<size_t>(std::count(stored.begin(), stored.end(), true));
  std::lock_guard<std::mutex> lock(mutex_);
  if (store_options_.owner_lead_ms && store_options_.ownership_role == OwnershipRole::kDecode) {
    const auto now = Clock::now();
    pool->demand.Write(now,
                       std::chrono::duration_cast<std::chrono::microseconds>(now - started).count(),
                       written == slots.size());
  }
  const uint64_t before = pool->written_back_slots + pool->written_ahead_slots;
  (ahead ? pool->written_ahead_slots : pool->written_back_slots) += written;
  pool->offered_slots += offered;
  if (!ahead) {
    pool->lost_slots += slots.size() - written;
    pool->content_group->foreground -= slots.size();
  }
  pool->tier_micros += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now() - started)
                                                 .count());
  // Remembered with the key, for every pool that holds it: the one this slot
  // is in, when the write was ahead of its eviction; another pool, when pools
  // are not each other's sources and so every copy is written, or when one
  // published the key while the write ran. None of those copies needs a
  // write. Not after a Clear, which moved the group to another key space:
  // what was just written is not where a fetch would look.
  // Nor a key the store reported a drop of while the write ran: it may have
  // dropped what it had just taken, or answered for a key it was about to
  // drop. Such a key is offered again, which costs the store a lookup. A
  // drop of any other key changes nothing here.
  const std::vector<bool> dropped = EndStoreFlightLocked(call, flight_keys);
  if (pool->content_group != nullptr) {
    const bool current = pool->content_group->generation == call.generation;
    Content& content = pool->content_group->content;
    for (size_t i = 0; i < slots.size(); ++i) {
      const auto entry = content.find(slots[i].key);
      if (entry == content.end()) continue;
      // Only write-ahead sets writing. A new copy of an evicted key may
      // already have an independent write-ahead in progress.
      if (ahead) entry->second.writing = false;
      const bool kept = i >= dropped.size() || !dropped[i];
      if (stored[i] && current && kept) MarkStoredLocked(&entry->second);
    }
  }
  if (written != slots.size() && !ahead) {
    MORI_UMBP_WARN("[L1Pool] the backing store took {} of {} evicted slots of pool={}: {} lost",
                   written, slots.size(), pool->id, pool->lost_slots);
  }
  if ((before + written) / kStoreLogEvery != before / kStoreLogEvery) LogStoreLocked(pool);
  return stored;
}

void PoolManager::LogStoreLocked(const Pool* pool) const {
  // Peer last copy adds its counters at the end; without it the line is what
  // it always was.
  std::string peer;
  if (store_options_.peer_last_copy) {
    peer = " peer_held_ahead=" + std::to_string(pool->peer_held_ahead_slots) +
           " peer_held_evictions=" + std::to_string(pool->peer_held_evictions) +
           " peer_holds_calls=" + std::to_string(pool->peer_holds_calls) +
           " peer_holds_keys=" + std::to_string(pool->peer_holds_keys);
  }
  MORI_UMBP_INFO(
      "[L1Pool] backing store pool={} published={} offered={} written_at_eviction={} "
      "written_ahead={} unstored={} loaded={} lost={} micros={} named_to_store={} "
      "store_dropped_held={} store_dropped_keys={}{}",
      pool->id, pool->published_slots, pool->offered_slots, pool->written_back_slots,
      pool->written_ahead_slots, pool->unstored, pool->loaded_slots, pool->lost_slots,
      pool->tier_micros, pool->store_released_slots, pool->store_dropped_held_slots,
      pool->content_group == nullptr ? 0 : pool->content_group->store_dropped_keys, peer);
}

void PoolManager::HolderGainedLocked(Pool* pool, const Holders& holders) {
  if (!holders.stored) ++pool->unstored;
}

void PoolManager::HolderLostLocked(Pool* pool, const Holders& holders) {
  if (!holders.stored) --pool->unstored;
}

// Count at most one potential dirty victim per distinct key. Only the last
// cached copy can trigger a write. Held, already-backed or replicated blocks
// are excluded. A pinned last copy is counted until it is confirmed stored.
// This is an advisory pressure signal, never authority to release a pin.
void PoolManager::RefreshIdleLocked(Group* group, Holders* holders) {
  const bool idle = holders->primary && !holders->stored && holders->size() == 1 &&
                    (*holders)[0].pool->slots[(*holders)[0].slot].state == SlotState::kCached;
  if (holders->idle_dirty == idle) return;
  holders->idle_dirty = idle;
  if (idle)
    ++group->idle_dirty;
  else
    --group->idle_dirty;
}

void PoolManager::MarkStoredLocked(Holders* holders) {
  // Not a key the store is about to drop, whatever it has just answered.
  if (holders->stored || holders->dropping) return;
  for (const Holder& holder : *holders) --holder.pool->unstored;
  if (holders->primary && !holders->empty()) --(*holders)[0].pool->content_group->primary_debt;
  holders->stored = true;
  if (holders->primary && !holders->empty())
    RefreshIdleLocked((*holders)[0].pool->content_group, holders);
}

void PoolManager::ClearStoredLocked(Holders* holders) {
  if (!holders->stored) return;
  for (const Holder& holder : *holders) ++holder.pool->unstored;
  if (holders->primary && !holders->empty()) ++(*holders)[0].pool->content_group->primary_debt;
  holders->stored = false;
  if (holders->primary && !holders->empty())
    RefreshIdleLocked((*holders)[0].pool->content_group, holders);
}

void PoolManager::ForgetStoredLocked(Group* group) {
  for (auto& entry : group->content) {
    entry.second.dropping = 0;
    entry.second.drop_gone = false;
    ClearStoredLocked(&entry.second);
  }
}

namespace {

std::string StoreFlightKey(const std::string& space, const std::string& key) {
  std::string name;
  name.reserve(space.size() + 1 + key.size());
  name.append(space).push_back('\0');
  name.append(key);
  return name;
}

}  // namespace

void PoolManager::BeginStoreFlight(const StoreCall& call, const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const std::string& key : keys) ++store_flights_[StoreFlightKey(call.space, key)].flights;
}

std::vector<bool> PoolManager::EndStoreFlightLocked(const StoreCall& call,
                                                    const std::vector<std::string>& keys) {
  std::vector<bool> dropped(keys.size(), false);
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto flight = store_flights_.find(StoreFlightKey(call.space, keys[i]));
    if (flight == store_flights_.end()) continue;
    dropped[i] = flight->second.dropped;
    // The mark stays for a second flight of the same key still under way.
    if (--flight->second.flights == 0) store_flights_.erase(flight);
  }
  return dropped;
}

void PoolManager::NoteStoreDropLocked(const std::string& space, const std::string* key) {
  if (store_flights_.empty()) return;
  if (key == nullptr) {
    for (auto& flight : store_flights_) flight.second.dropped = true;
    return;
  }
  const auto flight = store_flights_.find(StoreFlightKey(space, *key));
  if (flight != store_flights_.end()) flight->second.dropped = true;
}

namespace {

// The pools in the order they were attached, starting after `serial`: each
// writer serves them in turn.
template <typename Pools>
auto PoolsAfter(Pools& pools, uint64_t serial) {
  std::vector<decltype(pools.begin()->second.get())> order;
  order.reserve(pools.size());
  for (auto& entry : pools) order.push_back(entry.second.get());
  std::sort(order.begin(), order.end(),
            [](const auto* a, const auto* b) { return a->serial < b->serial; });
  const auto next = std::find_if(order.begin(), order.end(),
                                 [&](const auto* pool) { return pool->serial > serial; });
  std::rotate(order.begin(), next, order.end());
  return order;
}

}  // namespace

// --------------------------- the store's eviction -------------------------- //

PoolManager::Group* PoolManager::GroupOfSpaceLocked(const std::string& space) {
  for (auto& entry : pools_) {
    const Pool* pool = entry.second.get();
    if (!pool->bound || !BackedLocked(pool) || pool->content_group == nullptr) continue;
    // The space is the prefix, a slash, the generation: compared in pieces,
    // so that nothing is built for a pool of another space.
    const std::string& prefix = pool->space_prefix;
    if (space.size() <= prefix.size() + 1 || space[prefix.size()] != '/' ||
        space.compare(0, prefix.size(), prefix) != 0) {
      continue;
    }
    if (space.compare(prefix.size() + 1, std::string::npos,
                      std::to_string(pool->content_group->generation)) == 0) {
      return pool->content_group;
    }
  }
  return nullptr;
}

std::vector<std::string> PoolManager::StoreSpaces() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> spaces;
  for (const auto& entry : pools_) {
    const StoreCall call = StoreCallLocked(entry.second.get());
    if (call.store == nullptr || !entry.second->bound) continue;
    if (std::find(spaces.begin(), spaces.end(), call.space) == spaces.end()) {
      spaces.push_back(call.space);
    }
  }
  return spaces;
}

void PoolManager::NoteStorePressureLocked() {
  if (!store_on_ || !store_options_.adaptive || store_pressure_) return;
  // Change only future offers and loads. The workers drain previously queued
  // work normally, including any store calls that already hold pins.
  store_pressure_ = true;
  MORI_UMBP_INFO(
      "[L1Pool] adaptive: store requested space, switching to ahead "
      "(remove_on_load={})",
      store_options_.remove_on_load);
}

void PoolManager::StoreWillDrop(const std::string& space, const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mutex_);
  // A write or a load of one of these keys in flight has an answer from
  // before the drop: it is not to be believed, held by a pool or not.
  for (const std::string& key : keys) NoteStoreDropLocked(space, &key);
  Group* group = GroupOfSpaceLocked(space);
  if (group == nullptr) return;
  if (!keys.empty()) NoteStorePressureLocked();
  const bool peer_last_copy = store_options_.peer_last_copy;
  const auto at = peer_last_copy ? now_() : Clock::time_point{};
  for (const std::string& key : keys) {
    const auto entry = group->content.find(key);
    if (entry == group->content.end()) continue;
    Holders& holders = entry->second;
    ClearStoredLocked(&holders);
    // Two evictions of the store may name one key: it is being dropped until
    // each has said what became of it.
    if (holders.dropping == 0) holders.drop_gone = false;
    if (holders.dropping != UINT8_MAX) ++holders.dropping;
    // Peer last copy: a peer may have had its write of this key answered
    // with the copy that is going. What it said before does not stand. The
    // writer is woken by StoreDropped: until then the key is not offered.
    if (peer_last_copy) WithdrawPeerAnswerLocked(holders, at);
  }
}

void PoolManager::StoreDropped(const std::string& space, const std::vector<std::string>& keys,
                               const std::vector<bool>& gone) {
  bool unstored = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < keys.size(); ++i) {
      if (i >= gone.size() || gone[i]) NoteStoreDropLocked(space, &keys[i]);
    }
    Group* group = GroupOfSpaceLocked(space);
    if (group == nullptr) return;
    const bool peer_last_copy = store_options_.peer_last_copy;
    const auto at = peer_last_copy ? now_() : Clock::time_point{};
    const uint64_t before = group->store_dropped_keys;
    for (size_t i = 0; i < keys.size(); ++i) {
      const bool dropped = i >= gone.size() || gone[i];
      if (dropped) ++group->store_dropped_keys;
      // Unlike conservative invalidation on a short reply, the policy
      // transition needs an explicit outcome in the current key space.
      if (owner_initial_ && i < gone.size() && gone[i]) {
        owner_initial_ = false;
        for (auto& entry : pools_) entry.second->ahead.active = false;
        MORI_UMBP_INFO(
            "[L1Owner] first confirmed local drop, steady low_pct={} high_fraction={}"
            " lead_ms={} cap_pct={} pressure_slots={}",
            store_options_.owner_low_pct, store_options_.ahead, store_options_.owner_lead_ms,
            store_options_.owner_high_cap_pct, OwnerPressureLimitLocked());
        store_wake_.notify_one();
      }
      const auto entry = group->content.find(keys[i]);
      if (entry == group->content.end()) continue;
      Holders& holders = entry->second;
      if (holders.dropping != 0) --holders.dropping;
      if (!dropped) {
        // The store kept it after all (a reader held it): it is there. Not
        // while another of its evictions is still dropping the key, and not
        // when one has dropped it since this one looked.
        if (holders.dropping == 0) {
          if (!holders.drop_gone) MarkStoredLocked(&holders);
          holders.drop_gone = false;
        }
        continue;
      }
      holders.drop_gone = holders.dropping != 0;
      ClearStoredLocked(&holders);
      unstored = true;
      // Peer last copy: as in StoreWillDrop, for an answer given since.
      if (peer_last_copy) WithdrawPeerAnswerLocked(holders, at);
      // Held in L1: nothing is lost with it. Counted once, for the pool whose
      // copy is the newest.
      if (!holders.empty()) {
        ++holders[holders.size() - 1].pool->store_dropped_held_slots;
        ++group->store_dropped_held_keys;
      }
    }
    if (group->store_dropped_keys / kStoreDropLogEvery != before / kStoreDropLogEvery) {
      MORI_UMBP_INFO(
          "[L1Pool] the backing store has dropped {} keys of space {}: {} of them a pool still "
          "held (nothing lost; written again before their last L1 copy goes)",
          group->store_dropped_keys, space, group->store_dropped_held_keys);
    }
  }
  // What a pool holds unwritten again may be in the share the writer keeps
  // written.
  if (unstored) store_wake_.notify_one();
}

void PoolManager::StoreCleared() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (store_options_.ownership_role == OwnershipRole::kDecode &&
        store_options_.owner_initial_low_pct) {
      owner_initial_ = true;
      for (auto& entry : pools_) entry.second->ahead.active = false;
    }
    NoteStoreDropLocked(std::string(), nullptr);
    if (store_options_.adaptive) {
      store_pressure_ = false;
      pending_removes_.clear();
    }
    for (auto& entry : groups_) {
      ForgetStoredLocked(&entry.second);
      // Peer last copy: whatever a peer wrote for a key it held is gone too.
      WithdrawPeerAnswersLocked(&entry.second);
    }
  }
  MORI_UMBP_INFO("[L1Pool] the backing store was cleared: nothing the pools hold counts as stored");
  store_wake_.notify_one();
}

void PoolManager::SetReleaseRest(std::chrono::milliseconds rest) {
  std::lock_guard<std::mutex> lock(mutex_);
  release_rest_ = rest;
}

void PoolManager::SetReleaseWalkLimits(size_t slice_slots, size_t call_slices) {
  std::lock_guard<std::mutex> lock(mutex_);
  release_slice_ = std::max<size_t>(1, slice_slots);
  release_call_slices_ = std::max<size_t>(1, call_slices);
}

PoolManager::ReleaseWalk PoolManager::ReleaseWalked() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return ReleaseWalk{release_walked_slots_, release_longest_hold_};
}

// One slice of the walk of `pool` from its most recently used slot on: `lru`
// backwards, then the copies set aside in `kept`, down to the share the writer
// ahead keeps written (the coldest slots of the pool, twice the writer's
// fraction of it to leave the writer room): what is evicted from L1 next is
// what the store must go on holding.
//
// The walk is kept between calls. Its budget is the slots that stood before
// that share when it began, less those it has looked at and those evicted
// since (an eviction takes from the cold end, so the share moves up by one).
// A walk whose place was lost -- the slot it stopped at was used, or taken --
// goes back to the most recently used slot of the list it was in with the
// budget it has left: what it passes twice is named twice, which costs the
// store a lookup. A walk not asked for longer than the rest a finished one is
// given belongs to an eviction of the store long over: the next one starts
// anew, at the slots used since.
size_t PoolManager::ReleaseSliceLocked(Pool* pool, size_t want,
                                       std::chrono::steady_clock::time_point now,
                                       std::vector<std::string>* keys, bool* more) {
  Pool::ReleasePass& pass = pool->release;
  const auto end_walk = [&] {
    pass.active = false;
    pool->release_not_before = now + release_rest_;
    *more = false;
  };
  *more = true;
  pass.at = now;
  if (!pass.active) {
    const size_t cached = pool->lru.size + pool->kept.size;
    const size_t reserve =
        static_cast<size_t>(std::ceil(2.0 * store_options_.ahead * pool->num_slots));
    pass.active = true;
    pass.in_kept = false;
    pass.cursor = pool->lru.tail;
    pass.last = kNoSlot;
    pass.budget = cached > reserve ? cached - reserve : 0;
    pass.evicted_seen = pool->evicted;
  } else {
    const uint64_t gone = pool->evicted - pass.evicted_seen;
    pass.evicted_seen = pool->evicted;
    pass.budget -= static_cast<size_t>(std::min<uint64_t>(pass.budget, gone));
    const SlotList& list = pass.in_kept ? pool->kept : pool->lru;
    const auto in_place = [&](uint32_t slot) {
      const Slot& at = pool->slots[slot];
      return at.state == SlotState::kCached && at.kept == pass.in_kept;
    };
    bool here = false;
    if (pass.last == kNoSlot) {
      // Nothing of this list looked at yet: from its newest, whichever that is now.
    } else if (!in_place(pass.last)) {
      // The slot last looked at was used or taken.
    } else if (pass.cursor == kNoSlot) {
      here = pool->slots[pass.last].prev == kNoSlot;
    } else {
      here = in_place(pass.cursor) && pool->slots[pass.last].prev == pass.cursor;
    }
    if (!here) {
      pass.cursor = list.tail;
      pass.last = kNoSlot;
    }
  }
  const bool newest_only = KeepCopiesLocked() != 0;
  size_t walked = 0;
  while (walked < release_slice_ && keys->size() < want) {
    if (pass.budget == 0) {
      end_walk();
      break;
    }
    if (pass.cursor == kNoSlot) {
      if (pass.in_kept) {
        end_walk();
        break;
      }
      pass.in_kept = true;
      pass.cursor = pool->kept.tail;
      pass.last = kNoSlot;
      continue;
    }
    const uint32_t slot = pass.cursor;
    const Slot& s = pool->slots[slot];
    pass.last = slot;
    pass.cursor = s.prev;
    ++walked;
    --pass.budget;
    if (s.content == nullptr || s.pins != 0 || !ResponsibleLocked(s)) continue;
    const Holders& holders = s.content->second;
    if (!holders.stored || holders.writing || holders.dropping != 0) continue;
    // Where copies stand in order of use, a key is named through its newest
    // copy alone: once however many pools hold it, and by how recently it was
    // used anywhere.
    if (newest_only) {
      const Holder& newest = holders[holders.size() - 1];
      if (newest.pool != pool || newest.slot != slot) continue;
    }
    ++pool->store_released_slots;
    keys->push_back(s.content->first);
  }
  release_walked_slots_ += walked;
  release_longest_hold_ = std::max<uint64_t>(release_longest_hold_, walked);
  return walked;
}

// Prefer recently used keys because their L1 copies are likely to survive longest.
// The pools take turns, a slice each, with the lock given up after every
// slice and left alone for several times as long as the slice took: every
// call of every engine needs it. One call looks at no more than
// `release_call_slices_` slices, a store that wants more asks again; only a
// call that has found nothing yet goes on, up to eight times as far, since a
// store answered with nothing evicts in its own order meanwhile.
std::vector<PoolManager::StoreKeys> PoolManager::ReleaseToStore(uint64_t bytes, size_t max_keys) {
  std::vector<StoreKeys> out;
  std::unique_lock<std::mutex> lock(mutex_);
  if (!store_on_ || !store_options_.release_held || bytes == 0 || max_keys == 0) return out;
  NoteStorePressureLocked();
  uint64_t wanted_bytes = bytes;
  size_t wanted_keys = max_keys;
  struct Source {
    std::string id;
    uint64_t serial = 0;
    uint64_t slot_bytes = 0;
    bool more = true;
  };
  std::vector<Source> sources;
  {
    const auto now = std::chrono::steady_clock::now();
    for (Pool* pool : PoolsAfter(pools_, release_last_serial_)) {
      if (!pool->bound || !BackedLocked(pool) || pool->content_group == nullptr) continue;
      if (now < pool->release_not_before) continue;
      // A walk left where an earlier eviction of the store stopped asking.
      if (pool->release.active && now - pool->release.at >= release_rest_) {
        pool->release.active = false;
      }
      uint64_t slot_bytes = 0;
      for (const Part& part : pool->parts) {
        for (const Region& region : part.layout.regions) slot_bytes += region.unit_bytes;
      }
      if (slot_bytes != 0) sources.push_back(Source{pool->id, pool->serial, slot_bytes, true});
    }
  }
  size_t slices = 0;
  const auto may_go_on = [&] {
    return slices < release_call_slices_ || (out.empty() && slices < 8 * release_call_slices_);
  };
  size_t live = sources.size();
  for (size_t turn = 0; live != 0 && may_go_on() && wanted_bytes != 0 && wanted_keys != 0; ++turn) {
    Source& source = sources[turn % sources.size()];
    if (!source.more) continue;
    Pool* pool = FindLocked(source.id);
    if (pool == nullptr || pool->serial != source.serial || !pool->bound || !BackedLocked(pool) ||
        pool->content_group == nullptr || !store_on_) {
      source.more = false;
      --live;
      continue;
    }
    // An even share of what is still wanted for each pool that has more to
    // give; what one cannot supply the next turns ask of the others.
    const uint64_t need =
        std::min<uint64_t>((wanted_bytes + source.slot_bytes - 1) / source.slot_bytes, wanted_keys);
    const size_t share = static_cast<size_t>((need + live - 1) / live);
    const auto started = std::chrono::steady_clock::now();
    StoreKeys keys;
    keys.space = StoreCallLocked(pool).space;
    keys.key_bytes = source.slot_bytes;
    release_last_serial_ = pool->serial;
    ++slices;
    ReleaseSliceLocked(pool, share, started, &keys.keys, &source.more);
    if (!source.more) --live;
    if (!keys.keys.empty()) {
      const uint64_t freed = keys.keys.size() * source.slot_bytes;
      wanted_bytes -= std::min(wanted_bytes, freed);
      wanted_keys -= std::min(wanted_keys, keys.keys.size());
      auto same = std::find_if(out.begin(), out.end(), [&](const StoreKeys& other) {
        return other.space == keys.space && other.key_bytes == keys.key_bytes;
      });
      if (same == out.end()) {
        out.push_back(std::move(keys));
      } else {
        same->keys.insert(same->keys.end(), std::make_move_iterator(keys.keys.begin()),
                          std::make_move_iterator(keys.keys.end()));
      }
    }
    if (live == 0 || !may_go_on() || wanted_bytes == 0 || wanted_keys == 0) break;
    // Every call of every engine takes this lock: given up after each slice,
    // and left alone for several times as long as the slice held it.
    const auto held = std::chrono::steady_clock::now() - started;
    lock.unlock();
    std::this_thread::sleep_for(kAheadRest * held);
    lock.lock();
  }
  return out;
}

int PoolManager::WritePinnedLocked(std::unique_lock<std::mutex>& lock, Pool* pool,
                                   const std::vector<StoreSlot>& slots) {
  // Pinned: an eviction leaves them alone until the copy is out. A held slot
  // is read as a fetch from another pool reads it: its content has landed,
  // and its owner does not write a block it has published.
  for (const StoreSlot& slot : slots) {
    Slot& s = pool->slots[slot.slot];
    ++s.pins;
    s.content->second.writing = true;
  }
  ++pool->busy;
  const StoreCall call = StoreCallLocked(pool);
  lock.unlock();
  std::vector<bool> stored;
  try {
    stored = WriteBack(pool, slots, call, /*ahead=*/true);
  } catch (const BackingStoreCompletionUnknown& error) {
    lock.lock();
    pool->quarantined = true;
    idle_.notify_all();
    MORI_UMBP_ERROR("[L1Pool] writeback completion unknown pool={}: {}; retain source pins",
                    pool->id, error.what());
    return 0;
  }
  lock.lock();
  for (const StoreSlot& slot : slots) --pool->slots[slot.slot].pins;
  --pool->busy;
  idle_.notify_all();
  return static_cast<int>(std::count(stored.begin(), stored.end(), true));
}

// ----------------------------- P/D ownership ------------------------------- //

// A P secondary is still a valid source while cached, but owes no writeback.
// D starts with no writeback duty (as in a read-only D). Ownership follows
// the key across its local DP holders, not the slot on which D received it.
bool PoolManager::ResponsibleLocked(const Slot& s) const {
  return !s.secondary && (store_options_.ownership_role != OwnershipRole::kDecode ||
                          (s.content != nullptr && s.content->second.primary));
}

void PoolManager::QueuePublicationLocked(Pool* pool, uint32_t slot) {
  if (store_options_.ownership_role == OwnershipRole::kPrefill && store_options_.owner_grace_ms) {
    // Hold off background traffic briefly to let a successful CLAIM arrive.
    // No pin: foreground allocation still writes an unconfirmed last copy.
    const auto ready = now_() + std::chrono::milliseconds(store_options_.owner_grace_ms);
    auto& s = pool->slots[slot];
    s.defer_until = ready;
    pool->delayed.push_back({ready, slot, s.owner_version});
    if (pool->delayed.size() <= pool->num_slots) return;
    const auto oldest = pool->delayed.front();
    pool->delayed.pop_front();
    if (pool->slots[oldest.slot].owner_version != oldest.version) return;
    slot = oldest.slot;
  }
  if (pool->fresh.size() >= pool->num_slots) pool->fresh.pop_front();
  pool->fresh.push_back(slot);
}

void PoolManager::OwnerStatsLocked(const Pool& p) const {
  MORI_UMBP_INFO(
      "[L1Owner] pool={} notices={} granted={} denied={} uncertain={} quota={} "
      "secondary_evicted={} secondary_resident={} group_primary={} group_debt={} "
      "pending={} retries={} refills={} ahead={} foreground={} lost={} "
      "remap_waits={} remap_us={} idle_dirty={} fg_pending={} pressure_denied={}",
      p.id, p.ownership_notices, p.ownership_granted, p.ownership_denied, p.ownership_uncertain,
      p.ownership_quota, p.ownership_skipped, p.ownership_resident,
      p.content_group ? p.content_group->primary_keys : 0,
      p.content_group ? p.content_group->primary_debt : 0, pending_claims_.size(),
      p.ownership_retries, p.ownership_refills, p.written_ahead_slots, p.written_back_slots,
      p.lost_slots, p.ownership_remap_waits, p.ownership_remap_us,
      p.content_group ? p.content_group->idle_dirty : 0,
      p.content_group ? p.content_group->foreground : 0, p.ownership_pressure_denied);
}

void PoolManager::NoticeLocked(Pool* pool, const OwnershipNotice& notice, uint64_t stamp) {
  const auto role = store_options_.ownership_role;
  if (role == OwnershipRole::kOff || stopping_) return;
  const size_t count = notice.keys.size();
  ++pool->ownership_notices;
  if (pool->ownership_notices == 1 || pool->ownership_notices % 256 == 0) OwnerStatsLocked(*pool);
  const auto deny = [&]() {
    pool->ownership_denied += count;
    if ((pool->ownership_denied & 16383) < count) OwnerStatsLocked(*pool);
  };
  if (notice.decode != (role == OwnershipRole::kDecode) || !BackedLocked(pool) || !peer_source_ ||
      peers_.size() != 1 || pool->peer_layout.empty() || notice.transfer_id.empty() ||
      notice.transfer_id.size() > 256 || count == 0 || count > 16384 || count > pool->num_slots)
    return deny();
  for (const auto& part : pool->parts)
    if (part.external_kind != "hip_fabric") return deny();

  const auto now = now_();
  // No P worker. Reap unmatched notices and short-lived idempotency receipts
  // on insertion. Limits bound memory even if the peer stops sending claims.
  for (auto it = pending_claims_.begin(); it != pending_claims_.end();) {
    if (now < it->second.expires) {
      ++it;
      continue;
    }
    pending_keys_ -= it->second.keys.size();
    it = pending_claims_.erase(it);
  }
  const auto found = pending_claims_.find(notice.transfer_id);
  if (found != pending_claims_.end()) {
    if (found->second.serial != pool->serial || found->second.keys != notice.keys) deny();
    return;
  }
  if (pending_claims_.size() >= 4096 || pending_keys_ + count > (1u << 20)) return deny();
  Prefix prefix;
  prefix.pool = pool->id;
  prefix.serial = pool->serial;
  prefix.generation = pool->content_group->generation;
  prefix.stamp = stamp;
  prefix.expires = now + std::chrono::milliseconds(store_options_.owner_timeout_ms);
  prefix.retry = now;
  prefix.versions.reserve(count);
  std::unordered_set<uint32_t> distinct;
  distinct.reserve(count);
  for (const auto& key : notice.keys) {
    if (key.empty() || key.size() > 64) return deny();
    auto& content = pool->content_group->content;
    const auto it = content.find(key);
    if (it == content.end()) return deny();
    const auto& holders = it->second;
    const auto index = holders.find(pool);
    if (index == holders.size()) return deny();
    const uint32_t slot = holders[index].slot;
    auto& s = pool->slots[slot];
    // Only visible, complete publications, never reserved or invisible slots.
    if (!distinct.insert(slot).second || s.content != &*it || s.writeback_pending || s.writers ||
        (s.state != SlotState::kHeld && s.state != SlotState::kCached))
      return deny();
    // Fetch can install content directly, without kPublish.
    if (!s.owner_version) s.owner_version = ++next_owner_version_;
    prefix.versions.emplace_back(slot, s.owner_version);
  }
  prefix.keys = notice.keys;
  pending_claims_.emplace(notice.transfer_id, std::move(prefix));
  pending_keys_ += count;
  if (notice.decode) owner_wake_.notify_one();
}

PoolManager::PrefixState PoolManager::PrefixStateLocked(const Pool* pool,
                                                        const Prefix& prefix) const {
  if (!pool || !pool->bound || pool->serial != prefix.serial || !BackedLocked(pool) ||
      !peer_source_ || peers_.size() != 1 || pool->content_group->generation != prefix.generation)
    return PrefixState::kStale;
  // committed is the minimum of all the attached device parts. Release
  // never proves completion, and a single part cannot authorize a transfer.
  if (pool->committed < prefix.stamp) return PrefixState::kWaiting;
  for (size_t i = 0; i < prefix.keys.size(); ++i) {
    const auto [slot, version] = prefix.versions[i];
    const auto& s = pool->slots[slot];
    if (!s.content || s.owner_version != version || s.content->first != prefix.keys[i] ||
        s.writeback_pending || (s.state != SlotState::kHeld && s.state != SlotState::kCached))
      return PrefixState::kStale;
    if (!Readable(*pool, s)) return PrefixState::kWaiting;
  }
  return PrefixState::kReady;
}

// P is the rendezvous point for its PREFILL and the corresponding D CLAIM.
// Validate the entire snapshot first. The grant is atomic with respect to
// allocation, all DP holders, and the background writers on this server.
PeerClaimResult PoolManager::ClaimPrefix(const PeerClaimRequest& request,
                                         const std::function<bool()>& cancelled) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_ || !store_on_ || store_options_.ownership_role != OwnershipRole::kPrefill ||
      request.owner.empty() || request.owner.size() > 256 || request.keys.empty() ||
      request.transfer_id.empty() || request.transfer_id.size() > 256)
    return {};
  auto it = pending_claims_.find(request.transfer_id);
  if (it == pending_claims_.end()) return {{}, false, true};
  auto& prefix = it->second;
  Pool* pool = FindLocked(prefix.pool);
  if (now_() >= prefix.expires || !pool || pool->serial != prefix.serial ||
      request.group != pool->group || request.layout != pool->peer_layout || !pool->bound ||
      pool->quarantined || pool->content_group->generation != prefix.generation ||
      request.generation != prefix.generation || request.keys != prefix.keys)
    return {};
  if (!prefix.accepted_owner.empty()) return {{}, prefix.accepted_owner == request.owner};
  const auto state = PrefixStateLocked(pool, prefix);
  if (state == PrefixState::kWaiting) return {{}, false, true};
  if (state == PrefixState::kStale) return {};
  // The RPC may already have expired while waiting for the manager lock
  // or validating a long prefix. A cancelled claim cannot surrender P.
  if (now_() >= prefix.expires || (cancelled && cancelled())) return {};
  prefix.accepted_owner = request.owner;
  for (const auto& publication : prefix.versions) {
    const uint32_t slot = publication.first;
    Slot& s = pool->slots[slot];
    if (!s.secondary) ++pool->ownership_resident;
    s.secondary = true;
    // A committed, unpinned P copy remains readable for a repeat hit. This
    // knob controls eviction priority, never the owner of the last write.
    if (!store_options_.owner_retain_hot && s.state == SlotState::kCached) {
      UncacheLocked(pool, slot);
      PushFront(pool, &pool->lru, slot);
    }
  }
  pool->ownership_granted += prefix.keys.size();
  if ((pool->ownership_granted & 16383) < prefix.keys.size() ||
      pool->ownership_granted == prefix.keys.size())
    OwnerStatsLocked(*pool);
  return {{}, true};
}

// D performs only metadata RPCs. Never hold mutex_ over the network. A D
// publication is pinned from validation through the receipt or timeout. A
// lost acknowledgement may mean P already surrendered: take duty locally
// even if that can yield a redundant write. No stored bit is ever forged.
void PoolManager::OwnershipWorker() {
  std::unique_lock<std::mutex> lock(mutex_);
  uint32_t rounds = 0;
  while (!stopping_) {
    // Let a blocked publisher finish before admitting another claim.
    if (claim_waiters_ || pending_claims_.empty() ||
        store_options_.ownership_role != OwnershipRole::kDecode) {
      owner_wake_.wait(lock);
      continue;
    }
    if (rounds >= store_options_.owner_batch) {
      rounds = 0;
      owner_wake_.wait_for(lock, std::chrono::milliseconds(1));
      continue;
    }
    auto next = pending_claims_.end();
    const auto now = now_();
    for (auto it = pending_claims_.begin(); it != pending_claims_.end(); ++it) {
      if (it->second.retry <= now &&
          (next == pending_claims_.end() || it->second.retry < next->second.retry))
        next = it;
    }
    if (next == pending_claims_.end()) {
      owner_wake_.wait_for(lock, std::chrono::milliseconds(2));
      continue;
    }
    ++rounds;
    const std::string id = next->first;
    Prefix prefix = std::move(next->second);
    pending_claims_.erase(next);
    const auto count = prefix.keys.size();
    pending_keys_ -= count;
    Pool* pool = FindLocked(prefix.pool);
    if (!pool || pool->serial != prefix.serial) continue;
    auto deny = [&]() {
      pool->ownership_denied += count;
      if ((pool->ownership_denied & 16383) < count || pool->ownership_denied == count)
        OwnerStatsLocked(*pool);
    };
    auto requeue = [&](uint32_t ms) {
      prefix.retry = now_() + std::chrono::milliseconds(ms);
      if (prefix.retry >= prefix.expires || pending_claims_.size() >= 4096 ||
          pending_keys_ + count > (1u << 20) ||
          !pending_claims_.try_emplace(id, std::move(prefix)).second)
        return deny();
      pending_keys_ += count;
    };
    const auto state = PrefixStateLocked(pool, prefix);
    if (now >= prefix.expires || state == PrefixState::kStale) {
      deny();
      continue;
    }
    if (state == PrefixState::kWaiting) {
      requeue(2);
      continue;
    }

    auto& group = *pool->content_group;
    uint64_t online = 0, extra = 0;
    for (const auto& item : pools_) {
      const auto& peer = item.second;
      if (peer->content_group == &group && BackedLocked(peer.get())) online += peer->num_slots;
    }
    for (const auto& item : prefix.versions) {
      const auto& holders = pool->slots[item.first].content->second;
      if (!holders.primary && !holders.stored) ++extra;
    }
    // Foreground victims have already left the index. Do not mistake
    // their disappearance for spare bandwidth. No RPC has been sent yet,
    // so rejection preserves P as the writer. D can still serve reads.
    // The initial write target drains much more of the idle set. After a
    // terminal drop the lower target intentionally retains dirty HBM. Count
    // it against a separately calibrated bound, preserving the foreground veto.
    const auto pressure = OwnerPressureLimitLocked();
    if (extra && pressure && (group.foreground || group.idle_dirty >= pressure)) {
      pool->ownership_pressure_denied += count;
      deny();
      continue;
    }
    if (!store_options_.owner_max_pct ||
        group.primary_debt + extra > online * store_options_.owner_max_pct / 100) {
      pool->ownership_quota += count;
      deny();
      continue;
    }

    // An unknown write disables this manager's only D writer, including
    // healthy sibling ranks. Keep new keys on P. A claim already issued
    // must still honor any accepted or ambiguous handoff below.
    if (guard_stopped_) {
      deny();
      continue;
    }
    PeerClaimRequest request{
        id, prefix.keys, pool->group, pool->peer_layout, prefix.generation, incarnation_};
    const auto peer = peers_.front();
    ++pool->busy;
    claiming_pool_ = pool;
    for (const auto& item : prefix.versions) {
      auto& slot = pool->slots[item.first];
      ++slot.pins;
      slot.claiming = true;
    }
    lock.unlock();
    PeerClaimResult result;
    try {
      result = peer->ClaimPrefix(request);
    } catch (...) {
      result.status = Status::Error("claim acknowledgement unknown");
    }
    lock.lock();
    for (const auto& item : prefix.versions) {
      auto& slot = pool->slots[item.first];
      --slot.pins;
      slot.claiming = false;
    }
    claiming_pool_ = nullptr;
    --pool->busy;
    idle_.notify_all();
    if (group.generation != prefix.generation) {
      // Never carry ownership into a new namespace.
      deny();
    } else if (result.accepted || !result.status.ok) {
      // A sibling rank can still gain or release a duplicate during RPC.
      // Account once per group, under the same lock that removes the pins.
      for (const auto& key : prefix.keys) {
        auto it = group.content.find(key);
        if (it == group.content.end() || it->second.primary) continue;
        it->second.primary = true;
        ++group.primary_keys;
        if (!it->second.stored) ++group.primary_debt;
        RefreshIdleLocked(&group, &it->second);
      }
      auto& total = result.status.ok ? pool->ownership_granted : pool->ownership_uncertain;
      total += count;
      if ((total & 16383) < count || total == count) OwnerStatsLocked(*pool);
      store_wake_.notify_one();
    } else if (result.retry && ++prefix.attempts < 16) {
      ++pool->ownership_retries;
      requeue(1u << std::min<uint32_t>(prefix.attempts, 6));
    } else {
      deny();
    }
  }
}

// Write-through. A published slot waits in `fresh` until its owner's device
// has got past its stamp, then in `ready` until the writer takes it: the
// newest first, since the block another rank asks for next is the one a
// request has just produced. What is still waiting when the queue overflows,
// and what the store refuses, is left to the writer ahead and to eviction.
PoolManager::WriterRound PoolManager::WriteFresh() {
  WriterRound round;
  std::unique_lock<std::mutex> lock(mutex_);
  if (!store_on_ || (!store_options_.write_at_publish && !store_options_.adaptive)) return round;
  const auto worth_writing = [](const Pool& pool, uint32_t slot) {
    if (slot >= pool.slots.size()) return false;
    const Slot& s = pool.slots[slot];
    return !s.secondary && s.content != nullptr &&
           (s.state == SlotState::kHeld || s.state == SlotState::kCached) &&
           OfferableLocked(s.content->second);
  };
  for (Pool* pool : PoolsAfter(pools_, fresh_last_serial_)) {
    if (!pool->bound || !BackedLocked(pool)) {
      pool->fresh.clear();
      pool->ready.clear();
      continue;
    }
    if (!pool->delayed.empty()) {
      const auto now = now_();
      for (size_t n = 0; n < kFreshScan && !pool->delayed.empty(); ++n) {
        const auto item = pool->delayed.front();
        if (item.ready > now) break;
        pool->delayed.pop_front();
        if (item.version == pool->slots[item.slot].owner_version && worth_writing(*pool, item.slot))
          pool->fresh.push_back(item.slot);
      }
    }
    // What has landed since the last round. The rest keeps its place; slots
    // settle in the order they were published, so a run of them that has not
    // is the end of what has.
    std::vector<uint32_t> waiting;
    size_t unsettled_run = 0;
    for (size_t looked = 0;
         !pool->fresh.empty() && looked < kFreshScan && unsettled_run < kFreshUnsettledRun;
         ++looked) {
      const uint32_t slot = pool->fresh.front();
      pool->fresh.pop_front();
      if (!worth_writing(*pool, slot)) continue;
      if (Readable(*pool, pool->slots[slot])) {
        pool->ready.push_back(slot);
        unsettled_run = 0;
      } else {
        waiting.push_back(slot);
        ++unsettled_run;
      }
    }
    pool->fresh.insert(pool->fresh.begin(), waiting.begin(), waiting.end());
    while (pool->ready.size() > pool->num_slots) pool->ready.pop_front();

    std::vector<StoreSlot> slots;
    while (!pool->ready.empty() && slots.size() < kAheadBatch) {
      const uint32_t slot = pool->ready.back();
      pool->ready.pop_back();
      if (!worth_writing(*pool, slot) || !Readable(*pool, pool->slots[slot])) continue;
      Slot& s = pool->slots[slot];
      s.content->second.writing = true;  // a slot queued twice is taken once
      slots.push_back(StoreSlot{slot, s.content->first});
    }
    if (slots.empty()) continue;
    fresh_last_serial_ = pool->serial;
    round.written = WritePinnedLocked(lock, pool, slots);
    return round;
  }
  return round;
}

// Write the coldest last copies ahead of eviction. Resume after each bounded slice so scanning
// already-written slots cannot monopolize the mutex needed by Commit. Back off after empty slices.
PoolManager::WriterRound PoolManager::WriteAhead() {
  WriterRound round;
  std::unique_lock<std::mutex> lock(mutex_);
  if (!store_on_ || store_options_.ahead <= 0) return round;
  const bool decode = store_options_.ownership_role == OwnershipRole::kDecode;
  size_t batch = decode ? store_options_.owner_demote_batch : kAheadBatch;
  if (decode && store_options_.guard.mbps)
    batch = std::min<size_t>(batch, std::max(1u, store_options_.guard.slots));
  const auto started = std::chrono::steady_clock::now();
  if (started < ahead_not_before_) {
    round.sweep_done = false;
    return round;
  }
  // Peer last copy: a slot a peer was found to hold is passed over until that
  // answer is half as old as an eviction would still believe, then asked
  // about again, so the answer an eviction finds is rarely too old.
  const bool ask_peers = PeerLastCopyLocked();
  const auto peer_now = ask_peers ? now_() : Clock::time_point{};
  const auto peer_fresh = std::chrono::milliseconds(store_options_.peer_last_copy_ttl_ms) / 2;
  for (Pool* pool : PoolsAfter(pools_, ahead_last_serial_)) {
    if (!pool->bound || !BackedLocked(pool)) continue;
    Pool::AheadPass& pass = pool->ahead;
    if (pass.sweep == ahead_sweep_ && !pass.active) continue;  // walked to its end already
    ahead_last_serial_ = pool->serial;
    round.sweep_done = false;
    if (pass.sweep != ahead_sweep_) {
      // In the order an eviction takes last copies: those it has passed over
      // first, then the coldest of the rest.
      pass.sweep = ahead_sweep_;
      pass.active = true;
      pass.in_lru = false;
      pass.cursor = pool->kept.head;
      pass.budget = static_cast<size_t>(store_options_.ahead * pool->num_slots);
      if (decode) {
        // Estimate immediately reclaimable headroom in eviction order:
        // vacant slots first, then the cold window until its first dirty
        // primary. If that point is below low, clean through high in this
        // pass. Otherwise do not copy. No D private reserve or payload move
        // just to measure pressure, and held slots never enter the walk.
        size_t low = std::min<size_t>(
            pass.budget, (uint64_t{pool->num_slots} * store_options_.owner_low_pct + 99) / 100);
        if (owner_initial_) {
          pass.budget =
              (uint64_t{pool->num_slots} * store_options_.owner_initial_high_pct + 99) / 100;
          low = (uint64_t{pool->num_slots} * store_options_.owner_initial_low_pct + 99) / 100;
        } else if (store_options_.owner_lead_ms) {
          const auto target =
              pool->demand.Desired(started, pool->num_slots, low, pass.budget,
                                   store_options_.owner_lead_ms, store_options_.owner_high_cap_pct);
          low = target.low;
          pass.budget = target.high;
          if (started >= pool->next_demand_log) {
            MORI_UMBP_INFO("[L1Demand] pool={} low={} high={} rate={} burst={} p99_us={} debt={}",
                           pool->id, low, pass.budget, target.rate, target.burst, target.p99_us,
                           pool->content_group->primary_debt);
            pool->next_demand_log = started + std::chrono::seconds(5);
          }
        }
        const size_t vacant = pool->vacant.size();
        pass.stop = pass.budget - low;
        pass.refilling = false;
        if (vacant >= low || pool->content_group->primary_debt == 0) {
          pass.active = false;
          continue;
        }
        pass.budget -= vacant;
      }
    } else if (pass.cursor != kNoSlot) {
      // The slot the walk stopped at was taken meanwhile: this pool's walk
      // ends here, and the next sweep starts it again.
      const Slot& at = pool->slots[pass.cursor];
      if (at.state != SlotState::kCached || at.kept == pass.in_lru) {
        pass.active = false;
        continue;
      }
    }
    std::vector<StoreSlot> slots;
    size_t walked = 0;
    while (walked < kAheadSlice && slots.size() < batch) {
      if (decode && (pass.budget == 0 || (!pass.refilling && pass.budget <= pass.stop))) {
        pass.active = false;
        break;
      }
      if (pass.cursor == kNoSlot) {
        if (pass.in_lru) {
          pass.active = false;
          break;
        }
        pass.in_lru = true;
        pass.cursor = pool->lru.head;
        continue;
      }
      const uint32_t slot = pass.cursor;
      const Slot& s = pool->slots[slot];
      pass.cursor = s.next;
      ++walked;
      // A copy another pool also holds, and can be fetched from, is dropped
      // at eviction, not written.
      if (decode) {
        // Unowned or already backed slots contribute to clean headroom.
        --pass.budget;
        if (!LastCopyLocked(s) || !ResponsibleLocked(s)) continue;
        if (!s.content->second.stored && !pass.refilling) {
          ++pool->ownership_refills;
          pass.refilling = true;
        }
      } else {
        if (!LastCopyLocked(s) || !ResponsibleLocked(s)) continue;
        if (pass.budget == 0) {
          pass.active = false;
          break;
        }
        --pass.budget;
        if (s.defer_until > started) continue;
      }
      if (s.pins != 0 || s.writers != 0 || !Readable(*pool, s) ||
          !OfferableLocked(s.content->second))
        continue;
      if (ask_peers && s.peer_held && peer_now - s.peer_held_at < peer_fresh) continue;
      slots.push_back(StoreSlot{slot, s.content->first});
    }
    const auto walked_for = std::chrono::steady_clock::now() - started;
    if (ask_peers && !slots.empty()) {
      // What a peer holds is the peer's to write. The lock is given up for
      // the calls: what comes back is what may still be written.
      AskPeersLocked(lock, pool, &slots);
      if (!store_on_ || !BackedLocked(pool)) return round;
    }
    if (!slots.empty()) {
      uint64_t bytes = 0;
      if (decode && store_options_.owner_mbps) {
        for (const auto& region : pool->region_order) {
          bytes += pool->parts[region.first].layout.regions[region.second].unit_bytes;
        }
      }
      round.written = WritePinnedLocked(lock, pool, slots);
      if (bytes && round.written > 0) {
        // One background writer per server. Include time spent in the copy,
        // carry no idle credits and never throttle synchronous eviction.
        ahead_not_before_ =
            started + std::chrono::microseconds(bytes * static_cast<uint64_t>(round.written) /
                                                store_options_.owner_mbps);
      }
    } else {
      ahead_not_before_ = std::chrono::steady_clock::now() + kAheadRest * walked_for;
    }
    return round;
  }
  // Every pool has been walked to its end: the next call starts over.
  ++ahead_sweep_;
  if (decode) round.sweep_done = true;
  return round;
}

// Peer last copy. The peers are asked without the lock and with nothing
// pinned: only `busy` keeps the pool from being destroyed meanwhile. So a slot
// may have been evicted, republished or taken by its owner by the time the
// answers are in. Each answer is for the key it was asked for: it is kept only
// by a slot that still holds that key, and a slot is written only if it still
// passes what the walk checked before it was asked about.
void PoolManager::AskPeersLocked(std::unique_lock<std::mutex>& lock, Pool* pool,
                                 std::vector<StoreSlot>* slots) {
  // Snapshot configuration under the same lock as ConfigurePeers.
  const auto peers = peers_;
  const std::string group = pool->group;
  const std::string layout = pool->peer_layout;
  const std::vector<uint64_t> units = Units(*pool);
  // The key space this server reads the store in: a peer in another one
  // writes where a fetch here does not look.
  const Group* asked_group = pool->content_group;
  const uint64_t generation = asked_group == nullptr ? 0 : asked_group->generation;
  // A Clear gave this group a key space of its own (a time stamp no other
  // server has): no peer can answer for it, so none is asked and every last
  // copy is written here, until this server restarts.
  if (generation != 0) return;
  // An answer is as old as its question: stamped with the time before it.
  const auto asked_at = now_();
  peer_holds_retry_.resize(peers.size());
  std::vector<bool> ask(peers.size(), false);
  for (size_t p = 0; p < peers.size(); ++p) ask[p] = asked_at >= peer_holds_retry_[p];
  const size_t window = units.empty() ? 0 : std::min(kPeerKeys, kPeerRegionBudget / units.size());
  if (window == 0 || std::find(ask.begin(), ask.end(), true) == ask.end()) return;
  ++pool->busy;  // Open, a re-bind and Detach wait for the calls
  lock.unlock();
  std::vector<bool> held(slots->size(), false);
  std::vector<std::string> failed(peers.size());
  uint64_t calls = 0;
  uint64_t asked = 0;
  for (size_t p = 0; p < peers.size(); ++p) {
    if (!ask[p]) continue;
    for (size_t first = 0; first < slots->size() && failed[p].empty(); first += window) {
      // Only what no peer asked before this one holds.
      std::vector<std::string> keys;
      std::vector<size_t> index;
      for (size_t i = first; i < std::min(first + window, slots->size()); ++i) {
        if (held[i]) continue;
        keys.push_back((*slots)[i].key);
        index.push_back(i);
      }
      if (keys.empty() || !ValidPeerShape(keys, units)) continue;
      PeerHoldsResult answer;
      try {
        answer = peers[p]->Holds(group, keys, units, layout, generation);
      } catch (const std::exception& error) {
        answer.status = Status::Error(error.what());
      } catch (...) {
        answer.status = Status::Error("Holds threw");
      }
      ++calls;
      asked += keys.size();
      // A peer that does not know the call, cannot be reached, or answers for
      // another number of keys holds nothing as far as this server can tell.
      if (answer.status.ok && answer.held.size() != keys.size())
        answer.status = Status::Error("answer for another number of keys");
      if (!answer.status.ok) {
        failed[p] = answer.status.error.empty() ? "failed" : answer.status.error;
        break;
      }
      for (size_t i = 0; i < index.size(); ++i) {
        if (answer.held[i]) held[index[i]] = true;
      }
    }
  }
  lock.lock();
  --pool->busy;
  idle_.notify_all();
  for (size_t p = 0; p < peers.size(); ++p) {
    if (failed[p].empty()) continue;
    if (p < peer_holds_retry_.size()) peer_holds_retry_[p] = now_() + kPeerHoldsRetry;
    MORI_UMBP_WARN(
        "[L1Pool] peer last copy: peer {} did not answer Holds ({}); it counts as holding "
        "nothing, and is asked again in {} s",
        p, failed[p], std::chrono::seconds(kPeerHoldsRetry).count());
  }
  pool->peer_holds_calls += calls;
  pool->peer_holds_keys += asked;
  // A Clear meanwhile: the answers were for a key space this group has left.
  if (pool->content_group != asked_group ||
      (asked_group != nullptr && asked_group->generation != generation)) {
    std::fill(held.begin(), held.end(), false);
  }
  const uint64_t before = pool->peer_held_ahead_slots;
  std::vector<StoreSlot> write;
  for (size_t i = 0; i < slots->size(); ++i) {
    StoreSlot& candidate = (*slots)[i];
    if (candidate.slot >= pool->slots.size()) continue;
    Slot& s = pool->slots[candidate.slot];
    // Another key by now, or none: the answer was not about this content.
    if (s.content == nullptr || s.content->first != candidate.key) continue;
    // The store gave the key up, or the group changed key space, after the
    // peer was asked (`WithdrawPeerAnswerLocked`): the answer may rest on a
    // write the store answered with that copy. Neither believed nor written
    // now; asked about again.
    if (held[i] && s.peer_withdrawn_at >= asked_at) continue;
    if (held[i]) {
      if (!s.peer_held) ++pool->peer_held_ahead_slots;
      s.peer_held = true;
      s.peer_held_at = asked_at;
      continue;
    }
    s.peer_held = false;
    if (s.state != SlotState::kCached || !LastCopyLocked(s) || s.pins != 0 || s.writers != 0 ||
        !Readable(*pool, s) || !OfferableLocked(s.content->second))
      continue;
    write.push_back(std::move(candidate));
  }
  slots->swap(write);
  if (pool->peer_held_ahead_slots / kStoreLogEvery != before / kStoreLogEvery) LogStoreLocked(pool);
}

// Load and remove. A key a pool loaded from the store is given up there once
// the store's lease on it is over, while a pool still holds it and counts it
// as stored: the holder's slot is pinned across the call, so the copy the
// store frees is never the last one. A freed key is no longer marked stored
// and is written again before its last L1 copy goes, as content never written
// is; a key the store keeps (a reader leases it, or it is on a node that does
// not answer) stays marked stored, which is what it was before this.
void PoolManager::RemoveWorker() {
  const std::shared_ptr<std::atomic<bool>> alive = remove_alive_;
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stopping_) {
    if (pending_removes_.empty()) {
      remove_wake_.wait_for(lock, std::chrono::seconds(1));
      continue;
    }
    const auto now = std::chrono::steady_clock::now();
    // A store clear can release the queue while the wait drops the lock.
    const auto ready = pending_removes_.front().ready;
    if (ready > now) {
      remove_wake_.wait_until(lock, ready);
      continue;
    }
    if (!store_on_ || store_ == nullptr) {
      pending_removes_.clear();
      continue;
    }
    const std::string space = pending_removes_.front().space;
    std::vector<PendingRemove> batch;
    while (!pending_removes_.empty() && batch.size() < kRemoveBatch &&
           pending_removes_.front().ready <= now && pending_removes_.front().space == space) {
      batch.push_back(std::move(pending_removes_.front()));
      pending_removes_.pop_front();
    }
    struct Pinned {
      Pool* pool;
      uint32_t slot;
      uint8_t tries;
    };
    std::vector<std::string> keys;
    std::vector<Pinned> pinned;
    Group* group = GroupOfSpaceLocked(space);
    for (PendingRemove& item : batch) {
      if (group == nullptr) {
        ++removes_skipped_;
        continue;
      }
      const auto entry = group->content.find(item.key);
      // No pool holds it: not published yet (an engine publishes what it
      // loaded a moment later), or evicted already -- then the store's copy
      // is the only one. Tried again, and left alone if still not held.
      if (entry == group->content.end() || entry->second.empty()) {
        if (item.tries + 1 < kRemoveTries) {
          pending_removes_.push_back(PendingRemove{space, std::move(item.key), now + kRemoveRetry,
                                                   static_cast<uint8_t>(item.tries + 1)});
        } else {
          ++removes_skipped_;
        }
        continue;
      }
      // Being written or dropped right now: left to that.
      if (entry->second.writing || entry->second.dropping != 0) {
        ++removes_skipped_;
        continue;
      }
      const Holder& holder = entry->second[entry->second.size() - 1];
      ++holder.pool->slots[holder.slot].pins;
      ++holder.pool->busy;
      pinned.push_back(Pinned{holder.pool, holder.slot, item.tries});
      keys.push_back(std::move(item.key));
    }
    if (keys.empty()) continue;
    const std::shared_ptr<BackingStore> store = store_;
    lock.unlock();
    std::vector<bool> removed;
    try {
      removed = store->Remove(space, keys);
    } catch (const std::exception& error) {
      MORI_UMBP_WARN("[L1Pool] load and remove: the store call failed: {}", error.what());
    }
    if (!alive->load()) {
      lock.release();  // the manager, and this mutex, are gone
      return;
    }
    lock.lock();
    const uint64_t before = removes_done_;
    bool unstored = false;
    group = GroupOfSpaceLocked(space);
    const auto retry_at = std::chrono::steady_clock::now() + kRemoveRetry;
    for (size_t i = 0; i < keys.size(); ++i) {
      --pinned[i].pool->slots[pinned[i].slot].pins;
      --pinned[i].pool->busy;
      if (i < removed.size() && removed[i]) {
        ++removes_done_;
        NoteStoreDropLocked(space, &keys[i]);
        if (group != nullptr) {
          const auto entry = group->content.find(keys[i]);
          if (entry != group->content.end() && entry->second.stored) {
            ClearStoredLocked(&entry->second);
            unstored = true;
          }
          // Peer last copy: a peer may have had its write of this key answered
          // with the copy the store has just freed, and dropped its own. What
          // it said before does not stand: the slots are asked about again.
          // Only a slot that had an answer has the writer woken for it.
          if (entry != group->content.end() && WithdrawPeerAnswerLocked(entry->second)) {
            unstored = true;
          }
        }
      } else if (RemoveOnLoadLocked() && pinned[i].tries + 1 < kRemoveTries) {
        pending_removes_.push_back(PendingRemove{space, std::move(keys[i]), retry_at,
                                                 static_cast<uint8_t>(pinned[i].tries + 1)});
      } else {
        ++removes_kept_;
      }
    }
    idle_.notify_all();
    if (unstored) store_wake_.notify_one();
    if (removes_done_ / kRemoveLogEvery != before / kRemoveLogEvery) {
      MORI_UMBP_INFO(
          "[L1Pool] load and remove: the store gave up {} loaded keys, kept {}, {} were no longer "
          "held or were in flight; {} waiting",
          removes_done_, removes_kept_, removes_skipped_, pending_removes_.size());
    }
  }
  MORI_UMBP_INFO(
      "[L1Pool] load and remove, at stop: the store gave up {} loaded keys, kept {}, {} were no "
      "longer held or were in flight; {} waiting",
      removes_done_, removes_kept_, removes_skipped_, pending_removes_.size());
}

void PoolManager::StoreWorker() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stopping_) {
    lock.unlock();
    const WriterRound fresh = WriteFresh();
    // Write-through comes first; the walk ahead of eviction only runs when it
    // has nothing to do.
    const WriterRound ahead = fresh.written < 0 ? WriteAhead() : WriterRound{};
    lock.lock();
    if (stopping_) break;
    if (fresh.written > 0 || ahead.written > 0) continue;
    if (fresh.written == 0 || ahead.written == 0) {
      // A store that took none of what it was offered: full of content it may
      // not drop, or closing. Offered again, but not at once.
      store_wake_.wait_for(lock, kAheadRefused);
    } else if (ahead.sweep_done) {
      // Nothing to write anywhere. A publish or a commit wakes the writer.
      store_wake_.wait_for(lock, kAheadIdle);
    } else if (std::chrono::steady_clock::now() < ahead_not_before_) {
      store_wake_.wait_until(lock, ahead_not_before_);
    }
  }
}

// ------------------------------- diagnostics ------------------------------ //

namespace {

double SecondsSince(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

}  // namespace

uint64_t PoolManager::BeginFlight(const char* what, const std::string& pool, size_t slots,
                                  uint64_t bytes) {
  FlightRecord record;
  record.what = what;
  record.pool = pool;
  record.slots = slots;
  record.bytes = bytes;
  record.since = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(flights_mutex_);
  const uint64_t id = next_flight_++;
  flights_.emplace(id, std::move(record));
  return id;
}

void PoolManager::EndFlight(uint64_t id) {
  std::string line;
  {
    std::lock_guard<std::mutex> lock(flights_mutex_);
    const auto found = flights_.find(id);
    if (found == flights_.end()) return;
    const FlightRecord record = std::move(found->second);
    flights_.erase(found);
    const double seconds = SecondsSince(record.since);
    if (seconds < std::chrono::duration<double>(slow_call_).count()) return;
    char took[32];
    std::snprintf(took, sizeof(took), "%.3f", seconds);
    line = std::string("slow call: ") + record.what + " pool=" + record.pool +
           " slots=" + std::to_string(record.slots) + " bytes=" + std::to_string(record.bytes) +
           " took " + took + " s";
    ++diagnostics_.slow_calls;
    diagnostics_.last = line;
  }
  MORI_UMBP_WARN("[L1Pool] {}", line);
}

// Reports, once, a store call or a copy between pools that has not come back,
// with what a stall is told apart by: what else is in flight, which calls
// are inside the pool manager, whether its lock can be had, and what the
// store says its own calls are waiting for.
void PoolManager::Watchdog() {
  static const char* const kNames[kCallKinds] = {
      "Attach", "BindLayout", "Open", "Allocate", "Apply", "Commit", "Fetch", "Clear", "Detach"};
  std::unique_lock<std::mutex> lock(flights_mutex_);
  while (!watchdog_stop_) {
    const auto period = std::min<std::chrono::milliseconds>(
        std::chrono::milliseconds(1000),
        std::max<std::chrono::milliseconds>(std::chrono::milliseconds(5), stuck_call_ / 4));
    watchdog_wake_.wait_for(lock, period);
    if (watchdog_stop_) break;
    const auto now = std::chrono::steady_clock::now();
    std::vector<FlightRecord> stuck;
    std::map<std::string, std::pair<int, double>> in_flight;  // what -> how many, the oldest
    for (auto& entry : flights_) {
      FlightRecord& record = entry.second;
      const double age = std::chrono::duration<double>(now - record.since).count();
      std::pair<int, double>& kind = in_flight[record.what];
      ++kind.first;
      kind.second = std::max(kind.second, age);
      if (record.reported || now - record.since < stuck_call_) continue;
      record.reported = true;
      stuck.push_back(record);
    }
    if (stuck.empty()) continue;
    lock.unlock();

    std::string others;
    char number[32];
    for (const auto& kind : in_flight) {
      std::snprintf(number, sizeof(number), "%.1f", kind.second.second);
      others += (others.empty() ? "" : ", ") + std::to_string(kind.second.first) + " " +
                kind.first + " (oldest " + number + " s)";
    }
    std::string calls;
    for (int kind = 0; kind < kCallKinds; ++kind) {
      const int count = calls_[kind].load(std::memory_order_relaxed);
      if (count == 0) continue;
      calls +=
          (calls.empty() ? "" : ", ") + std::string(kNames[kind]) + " " + std::to_string(count);
    }
    // Never waited for: this thread must be able to say that the lock is the
    // thing that is stuck. Held for well under a millisecond at a time when
    // all is well, so a try that fails twenty times over is a finding.
    bool lock_free = false;
    std::shared_ptr<BackingStore> store;
    for (int probe = 0; probe < kLockProbes && !lock_free; ++probe) {
      if (mutex_.try_lock()) {
        store = store_;
        mutex_.unlock();
        lock_free = true;
      } else {
        std::this_thread::sleep_for(kLockProbeGap);
      }
    }
    const std::string describes = store != nullptr ? store->Describe() : std::string();
    std::vector<std::string> lines;
    for (const FlightRecord& record : stuck) {
      std::snprintf(number, sizeof(number), "%.1f", SecondsSince(record.since));
      lines.push_back(std::string("call in flight for ") + number + " s: " + record.what +
                      " pool=" + record.pool + " slots=" + std::to_string(record.slots) +
                      " bytes=" + std::to_string(record.bytes) + "; in flight now: " + others +
                      "; calls inside the pool manager: " + (calls.empty() ? "none" : calls) +
                      "; the pool manager's lock " +
                      (lock_free
                           ? "can be had"
                           : "could not be had in " +
                                 std::to_string(kLockProbes * kLockProbeGap.count()) + " ms") +
                      (describes.empty() ? "" : "; store: " + describes));
    }
    for (const std::string& line : lines) MORI_UMBP_WARN("[L1Pool] {}", line);
    lock.lock();
    diagnostics_.stuck_calls += lines.size();
    diagnostics_.last = lines.back();
  }
}

void PoolManager::SetStallThresholds(std::chrono::milliseconds slow,
                                     std::chrono::milliseconds stuck) {
  {
    std::lock_guard<std::mutex> lock(flights_mutex_);
    slow_call_ = slow;
    stuck_call_ = stuck;
  }
  watchdog_wake_.notify_all();
}

StallDiagnostics PoolManager::Diagnostics() const {
  std::lock_guard<std::mutex> lock(flights_mutex_);
  return diagnostics_;
}

Status PoolManager::ReleasePart(Part& part) {
  if (!part.attached) return {};
  try {
    if (part.registered) {
      std::shared_ptr<BackingStore> store;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        store = store_;
      }
      if (store != nullptr) store->RemoveMemory(part.base);
      part.registered = false;
    }
    if (part.external) {
      Status status = TryUnimport(*api_, part.device, part.mapped);
      if (!status.ok) return status;
    } else {
      api_->Free(part.device, part.base, part.bytes);
    }
    // Stats reads attached under mutex_ while the other parts are unmapping.
    std::lock_guard<std::mutex> lock(mutex_);
    part.attached = false;
    return {};
  } catch (const std::exception& error) {
    return Status::Error(error.what());
  } catch (...) {
    return Status::Error("part cleanup completion unknown");
  }
}

// Pools of one group declare the same slot sizes part by part (`BindLayout`),
// so two of them differ in shape only by how many parts they have.
bool PoolManager::SameShape(const Pool& src, const Pool& dst) {
  if (!src.schema.empty() || !dst.schema.empty()) return src.schema == dst.schema;
  return src.parts.size() == dst.parts.size();
}

PoolManager::Pool* PoolManager::FindLocked(const std::string& pool_id) {
  auto it = pools_.find(pool_id);
  return it == pools_.end() ? nullptr : it->second.get();
}

void PoolManager::UnindexLocked(Pool* pool, uint32_t slot) {
  Slot& s = pool->slots[slot];
  if (s.content == nullptr) return;
  Holders& list = s.content->second;
  if (s.secondary) --pool->ownership_resident;
  s.secondary = false;
  s.owner_version = 0;
  s.defer_until = {};
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i].pool == pool && list[i].slot == slot) {
      HolderLostLocked(pool, list);
      list.erase(i);
      if (list.primary) RefreshIdleLocked(pool->content_group, &list);
      break;
    }
  }
  if (list.empty()) {
    if (list.primary) {
      --pool->content_group->primary_keys;
      if (!list.stored) --pool->content_group->primary_debt;
    }
    // By iterator: the key passed to a lookup must outlive it.
    Content& content = pool->content_group->content;
    content.erase(content.find(s.content->first));
  }
  s.content = nullptr;
  s.peer_held = false;
}

void PoolManager::ResetSlotsLocked(Pool* pool) {
  pool->probe_hint = {};
  for (uint32_t slot = 0; slot < pool->slots.size(); ++slot) UnindexLocked(pool, slot);
  pool->lru = SlotList{};
  pool->kept = SlotList{};
  pool->vacant.clear();
  pool->unsettled.clear();
  for (uint32_t slot = 0; slot < pool->slots.size(); ++slot) {
    pool->slots[slot] = Slot{};
    pool->vacant.insert(slot);
  }
  pool->held = 0;
  pool->committed = 0;
  for (Part& part : pool->parts) part.committed = 0;
  pool->delayed.clear();
  pool->fresh.clear();
  pool->ready.clear();
  pool->ahead = Pool::AheadPass{};
}

void PoolManager::VacateLocked(Pool* pool, uint32_t slot) {
  Slot& s = pool->slots[slot];
  s.state = SlotState::kVacant;
  // A pool whose owner has never reported progress has no settled slots at
  // all: nothing in it can be filled from outside, so nothing is held back.
  if (settled_first_ && pool->committed != 0 && !Fillable(*pool, s)) {
    pool->unsettled.emplace(std::max(s.released, s.written), slot);
  } else {
    pool->vacant.insert(slot);
  }
}

void PoolManager::UnvacateLocked(Pool* pool, uint32_t slot) {
  if (pool->vacant.erase(slot) != 0) return;
  const Slot& s = pool->slots[slot];
  pool->unsettled.erase({std::max(s.released, s.written), slot});
}

bool PoolManager::TakeFreeLocked(Pool* pool, uint32_t* slot, std::vector<std::string>* evicted,
                                 bool settled_only, std::vector<StoreSlot>* victims) {
  // Vacant slots whose owner's writes have landed since they were released.
  while (!pool->unsettled.empty() && pool->unsettled.begin()->first <= pool->committed) {
    pool->vacant.insert(pool->unsettled.begin()->second);
    pool->unsettled.erase(pool->unsettled.begin());
  }
  for (auto it = pool->vacant.begin(); it != pool->vacant.end(); ++it) {
    if (pool->slots[*it].pins != 0 || pool->slots[*it].writers != 0) continue;
    if (settled_only && !Fillable(*pool, pool->slots[*it])) continue;
    *slot = *it;
    pool->vacant.erase(it);
    return true;
  }
  // Use unsettled vacancies last because fetching into one can delay the entire batch.
  const auto take_unsettled = [&]() {
    if (settled_only) return false;
    for (auto it = pool->unsettled.begin(); it != pool->unsettled.end(); ++it) {
      if (pool->slots[it->second].pins != 0 || pool->slots[it->second].writers != 0) continue;
      *slot = it->second;
      pool->unsettled.erase(it);
      return true;
    }
    return false;
  };
  // Asked ahead of need: nothing is evicted, and nothing unsettled given.
  if (evicted == nullptr) return false;
  const auto takeable = [&](const Slot& s) {
    return s.pins == 0 && s.writers == 0 && (!settled_only || Fillable(*pool, s));
  };
  // How many pools of the group hold `s`'s key, this one included.
  const auto copies = [&](const Slot& s) -> size_t {
    return s.content == nullptr ? 0 : s.content->second.size();
  };
  // Move protected slots to kept in age order to avoid rescanning long prefixes. Use them only
  // after exhausting eligible LRU slots.
  bool found = false;
  uint32_t victim = 0;
  for (uint32_t it = pool->lru.head; it != kNoSlot;) {
    Slot& s = pool->slots[it];
    const uint32_t next = s.next;
    if (!takeable(s)) {
      it = next;
      continue;
    }
    if (KeepCopiesLocked() == 0 || IsSpareLocked(pool, it)) {
      victim = it;
      found = true;
      break;
    }
    Unlink(pool, &pool->lru, it);
    PushBack(pool, &pool->kept, it);
    s.kept = true;
    it = next;
  }
  if (!found) {
    for (uint32_t candidate = pool->kept.head; candidate != kNoSlot;
         candidate = pool->slots[candidate].next) {
      if (takeable(pool->slots[candidate])) {
        victim = candidate;
        found = true;
        break;
      }
    }
  }
  if (!found) return take_unsettled();
  Slot& s = pool->slots[victim];
  *slot = victim;
  UncacheLocked(pool, victim);
  if (s.content != nullptr) {
    if (copies(s) > 1) ++pool->evicted_spare;
    if (s.secondary) ++pool->ownership_skipped;
    if (victims != nullptr && NeedsWriteBackLocked(pool, s)) {
      // Content its owner is still writing cannot be read out: it is lost. So
      // is content not written ahead when evictions do not wait for the store,
      // and content the store is dropping right now: it would answer that it
      // has the key, and then not have it.
      // Peer last copy comes first: content a peer lately said it holds is
      // the peer's to write, and is neither written nor counted lost here.
      // Nobody is asked now: only the answer the writer ahead left counts.
      // The other way round, what this branch writes is what `Holds` promises
      // a peer (`WritesLastCopyLocked`): a change here has to change that.
      if (PeerHeldLocked(s)) {
        if (++pool->peer_held_evictions % kStoreLogEvery == 0) LogStoreLocked(pool);
      } else if (store_options_.write_at_eviction && Readable(*pool, s) &&
                 !s.content->second.dropping) {
        victims->push_back(StoreSlot{victim, s.content->first});
        ++pool->content_group->foreground;
      } else {
        ++pool->lost_slots;
      }
    }
    evicted->push_back(s.content->first);
    UnindexLocked(pool, *slot);
    if (++pool->evicted % kEvictionLogEvery == 0) {
      MORI_UMBP_INFO(
          "[L1Pool] evictions pool={} total={} spare_copy={} cached={} last_copies_kept={} "
          "vacant={}",
          pool->id, pool->evicted, pool->evicted_spare, pool->lru.size + pool->kept.size,
          pool->kept.size, pool->vacant.size() + pool->unsettled.size());
    }
  }
  return true;
}

bool PoolManager::HasPinnedFreeLocked(const Pool* pool) const {
  for (uint32_t slot : pool->vacant) {
    if (pool->slots[slot].pins != 0 || pool->slots[slot].writers != 0) return true;
  }
  for (const auto& entry : pool->unsettled) {
    if (pool->slots[entry.second].pins != 0 || pool->slots[entry.second].writers != 0) return true;
  }
  for (const SlotList* list : {&pool->lru, &pool->kept}) {
    for (uint32_t slot = list->head; slot != kNoSlot; slot = pool->slots[slot].next) {
      if (pool->slots[slot].pins != 0 || pool->slots[slot].writers != 0) return true;
    }
  }
  return false;
}

Status PoolManager::WaitIdleLocked(std::unique_lock<std::mutex>& lock, const std::string& pool_id,
                                   const char* operation, bool detaching, bool group_clear) {
  // A peer may disappear while holding a read grant. Never strand a control
  // RPC indefinitely and never interpret a timeout as permission to unmap.
  Pool* original = FindLocked(pool_id);
  const uint64_t serial = original != nullptr ? original->serial : 0;
  const bool fabric = original != nullptr && api_->SupportsFabric();
  // All parts detach the same pool. Only the first caller unmaps it.
  const bool join_unmap = detaching && original != nullptr && original->parts.size() > 1;
  const auto idle = [&] {
    Pool* p = FindLocked(pool_id);
    if (p == nullptr || p->serial != serial) return true;
    if (join_unmap && p->unmapping) return false;
    // Clear rotates the namespace for every rank of the group.
    return p->quarantined || (!p->busy && (!group_clear || !claiming_pool_ ||
                                           p->content_group != claiming_pool_->content_group));
  };
  bool ready = true;
  if (fabric)
    ready = idle_.wait_for(lock, kPinnedWait, idle);
  else
    idle_.wait(lock, idle);  // Preserve the default IPC path's wait-for-idle contract.
  Pool* pool = FindLocked(pool_id);
  if (pool != nullptr && pool->serial != serial) {
    return Status::Error(std::string(operation) + ": pool " + pool_id +
                         " was replaced while waiting; the replacement was not modified");
  }
  if (pool != nullptr && pool->quarantined) {
    return Status::Error(std::string(operation) + ": pool " + pool_id +
                         " is quarantined; retain the allocation until coordinated peer drain");
  }
  if (!ready) {
    return Status::Error(std::string(operation) + ": pool " + pool_id +
                         " still has in-flight reads or writes; retain its allocation and retry "
                         "only after the peer completes and releases its read");
  }
  return {};
}

Status PoolManager::DestroyLocked(std::unique_lock<std::mutex>& lock, Pool* pool) {
  const std::string pool_id = pool->id;
  Status status = WaitIdleLocked(lock, pool_id, "detach", /*detaching=*/true);
  if (!status.ok) return status;
  pool = FindLocked(pool_id);
  if (pool == nullptr) return {};
  for (uint32_t slot = 0; slot < pool->slots.size(); ++slot) UnindexLocked(pool, slot);
  // Keep the pool and its allocation unavailable until every unmap is confirmed.
  pool->quarantined = true;
  pool->unmapping = true;
  idle_.notify_all();
  lock.unlock();
  uint64_t bytes = 0;
  for (Part& part : pool->parts) {
    bytes += part.bytes;
    status = ReleasePart(part);
    if (!status.ok) break;
  }
  lock.lock();
  pool->unmapping = false;
  idle_.notify_all();
  if (!status.ok) return Status::Error("detach: " + status.error + "; retain allocation");
  // Retire the layout, but preserve the group's backing-store generation.
  if (auto it = groups_.find(pool->group); it != groups_.end()) {
    Group& group = it->second;
    group.slots -= pool->num_slots;
    if (!group.slots) group.schema.clear();
    for (const Part& part : pool->parts) {
      if (part.Positional()) --group.positional_parts;
    }
    if (!group.positional_parts) group.unit_bytes.clear();
  }
  pools_.erase(pool_id);
  MORI_UMBP_INFO("[L1Pool] destroyed pool={} bytes={}", pool_id, bytes);
  return {};
}

bool PoolManager::HasPendingAttachLocked(const std::string& pool_id) const {
  const std::string part_prefix = pool_id + "#";
  return attaching_.count(pool_id) != 0 ||
         std::any_of(attaching_.begin(), attaching_.end(), [&](const std::string& key) {
           return key.compare(0, part_prefix.size(), part_prefix) == 0;
         });
}

AttachResult PoolManager::Attach(const std::string& pool_id, const std::string& group, int device,
                                 uint64_t bytes, const ExternalMemory& external,
                                 const PartSpec& spec) {
  CallScope in_call(this, kAttach);
  const bool adopt = !external.handle.empty();
  AttachResult result;
  result.incarnation = incarnation_;
  if (external.kind == "hip_fabric") {
    std::string error;
    if (!api_->SupportsFabric() || !IsFabricHandle(external.handle) ||
        !ValidateFabricRange(external.handle, external.offset, bytes, &error)) {
      result.status = Status::Error("invalid FABRIC attachment: " + error);
      return result;
    }
  } else if (!external.kind.empty() && external.kind != "hip_ipc") {
    result.status = Status::Error("unknown external memory kind");
    return result;
  }
  if (api_->SupportsFabric() && external.kind != "hip_fabric") {
    result.status = Status::Error("FABRIC L1 only adopts exported native HBM");
    return result;
  }
  if (pool_id.empty() || bytes == 0 || device < 0) {
    result.status = Status::Error("attach needs a pool id, a device and a non-zero size");
    return result;
  }
  if (spec.count == 0 || spec.count > kMaxParts || spec.index >= spec.count) {
    result.status = Status::Error("attach of pool " + pool_id + " names part " +
                                  std::to_string(spec.index) + " of " + std::to_string(spec.count));
    return result;
  }
  const uint64_t offset = adopt ? external.offset : 0;
  const std::string attach_key = pool_id + "#" + std::to_string(spec.index);
  std::unique_lock<std::mutex> lock(mutex_);
  // DestroyLocked gives up the lock while the pool's copies finish, so another
  // Attach of this id may have replaced the pool, or be allocating it, by the
  // time it returns: look again each time round.
  for (;;) {
    if (attaching_.count(attach_key) != 0 || attaching_.count(pool_id) != 0) {
      result.status = Status::Error("pool " + pool_id + " is already being attached");
      return result;
    }
    Pool* existing = FindLocked(pool_id);
    if (existing == nullptr) break;
    if (existing->quarantined) {
      result.status = Status::Error("pool is quarantined; retain its allocation");
      return result;
    }
    if (existing->group == group && existing->parts.size() == spec.count) {
      const Part& have = existing->parts[spec.index];
      if (!have.attached) break;
      if (have.device == device && have.bytes == bytes && have.external == adopt &&
          have.external_handle == external.handle && have.external_kind == external.kind &&
          have.external_offset == offset) {
        result.memory = have.exported;
        result.bytes = have.bytes;
        result.created = false;
        return result;
      }
    }
    // Another shape under this id: the pool goes, every part of it. Its owner
    // restarted, and the other parts' memory went with the old process too.
    if (HasPendingAttachLocked(pool_id)) {
      result.status = Status::Error("cannot replace pool " + pool_id + " during attachment");
      return result;
    }
    attaching_.insert(pool_id);
    result.status = DestroyLocked(lock, existing);
    attaching_.erase(pool_id);
    if (!result.status.ok) return result;
  }
  // The allocation zero-fills hundreds of GB; do it without the lock so pools
  // already serving are not stalled behind it.
  attaching_.insert(attach_key);
  const std::shared_ptr<BackingStore> store = store_on_ ? store_ : nullptr;
  lock.unlock();
  Part part;
  std::string error;
  const bool ok = adopt ? api_->Import(device, external.handle, external.offset, &part.base,
                                       &part.mapped, &error)
                        : api_->Allocate(device, bytes, &part.base, &part.exported, &error);
  // Here, once, and not when a slot is copied: the store learns where this
  // memory is and on which device, so that its copies are planned against the
  // allocation rather than fragment by fragment.
  if (ok && store != nullptr) {
    std::string why;
    part.registered = store->AddMemory(part.base, bytes, device, &why, adopt ? &external : nullptr);
    if (!part.registered && api_->SupportsFabric()) {
      result.status = Status::Error(
          "FABRIC backing-store registration failed (requires UMBP_TRANSFER_MODE=fabric_strict)");
      if (!why.empty()) result.status.error += ": " + why;
    } else if (!part.registered) {
      MORI_UMBP_WARN(
          "[L1Pool] the backing store did not take pool={} part={}: {}; the pool's evicted "
          "content is not kept",
          pool_id, spec.index, why);
    }
  }
  lock.lock();
  if (!ok) {
    attaching_.erase(attach_key);
    MORI_UMBP_ERROR("[L1Pool] attach pool={} part={} device={} bytes={} failed: {}", pool_id,
                    spec.index, device, bytes, error);
    result.status = Status::Error(error);
    return result;
  }
  part.attached = true;
  part.device = device;
  part.bytes = bytes;
  part.external = adopt;
  part.external_handle = external.handle;
  part.external_kind = external.kind;
  part.external_offset = offset;
  // Another part may have created the pool while this one was importing.
  Pool* pool = FindLocked(pool_id);
  const auto conflicts = [&] {
    return pool && (pool->quarantined || pool->group != group || pool->parts.size() != spec.count ||
                    pool->parts[spec.index].attached);
  };
  if (result.status.ok && conflicts()) {
    result.status = Status::Error("pool " + pool_id + " changed while part " +
                                  std::to_string(spec.index) + " was attaching");
  }
  if (!result.status.ok) {
    // Detach and replacement must also wait for cleanup of a rejected part.
    lock.unlock();
    const Status cleanup = ReleasePart(part);
    lock.lock();
    attaching_.erase(attach_key);
    if (cleanup.ok) return result;
    result.status.error += "; " + cleanup.error + "; retain allocation";
    pool = FindLocked(pool_id);
    // Only a matching sibling can quarantine the pool, in its own slot.
    if (conflicts()) {
      retained_parts_.push_back(std::move(part));
      return result;
    }
  } else {
    attaching_.erase(attach_key);
  }
  if (pool == nullptr) {
    auto created = std::make_unique<Pool>();
    created->id = pool_id;
    created->serial = next_serial_++;
    created->group = group;
    created->parts.resize(spec.count);
    pool = created.get();
    pools_[pool_id] = std::move(created);
  }
  pool->parts[spec.index] = std::move(part);
  if (!result.status.ok) {
    pool->quarantined = true;
    return result;
  }
  MORI_UMBP_INFO("[L1Pool] attached pool={} part={}/{} group={} device={} bytes={}{}", pool_id,
                 spec.index, spec.count, group, device, bytes,
                 adopt ? " (adopted from its owner)" : "");
  result.memory = pool->parts[spec.index].exported;
  result.bytes = bytes;
  result.created = true;
  return result;
}

Status PoolManager::BindLayout(const std::string& pool_id, const Layout& layout,
                               uint32_t part_index) {
  CallScope in_call(this, kBindLayout);
  if (layout.num_slots == 0 || layout.regions.empty()) {
    return Status::Error("a layout needs slots and at least one region");
  }
  std::unique_lock<std::mutex> lock(mutex_);
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr) return Status::Error("unknown pool " + pool_id);
  if (pool->quarantined) return Status::Error("pool is quarantined");
  const auto part_of = [&](Pool* p) -> Part* {
    return part_index < p->parts.size() && p->parts[part_index].attached ? &p->parts[part_index]
                                                                         : nullptr;
  };
  Part* part = part_of(pool);
  if (part == nullptr) {
    return Status::Error("pool " + pool_id + " has no part " + std::to_string(part_index) +
                         " attached");
  }
  if (part->bound && SameLayout(part->layout, layout)) return Status{};
  if (pool->bound) {
    Status idle = WaitIdleLocked(lock, pool_id, "bind layout");
    if (!idle.ok) return idle;
    pool = FindLocked(pool_id);
    part = pool == nullptr ? nullptr : part_of(pool);
    if (part == nullptr) return Status::Error("pool " + pool_id + " was detached");
  }
  std::vector<uint64_t> units;
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (const Region& region : layout.regions) {
    // Divided rather than multiplied out: offset + slots * unit can wrap.
    if (region.unit_bytes == 0 || region.offset > part->bytes ||
        region.unit_bytes > (part->bytes - region.offset) / layout.num_slots) {
      return Status::Error("a region does not fit in pool " + pool_id);
    }
    units.push_back(region.unit_bytes);
    spans.emplace_back(region.offset,
                       region.offset + uint64_t{layout.num_slots} * region.unit_bytes);
  }
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].second)
      return Status::Error("layout regions overlap in pool " + pool_id);
  if (part->bound && SameLayout(part->layout, layout)) return Status{};
  // One slot table for every part: slot i is the same slot on each of them.
  for (size_t i = 0; i < pool->parts.size(); ++i) {
    const Part& other = pool->parts[i];
    if (i != part_index && other.bound && other.layout.num_slots != layout.num_slots) {
      return Status::Error("part " + std::to_string(part_index) + " of pool " + pool_id +
                           " declares " + std::to_string(layout.num_slots) + " slots, part " +
                           std::to_string(i) + " " + std::to_string(other.layout.num_slots));
    }
  }

  // Validate the proposed complete logical layout before changing any part or
  // resetting slots. A failed final Bind must leave the prior layout intact.
  const bool named = !layout.regions.front().identity.empty();
  std::vector<std::pair<uint32_t, uint32_t>> order;
  std::vector<std::pair<std::string, uint64_t>> schema;
  bool complete = true;
  std::unordered_set<std::string> identities;
  for (uint32_t p = 0; p < pool->parts.size(); ++p) {
    const Part& candidate = pool->parts[p];
    if (p != part_index && (!candidate.attached || !candidate.bound)) {
      complete = false;
      continue;
    }
    const Layout& proposed = p == part_index ? layout : candidate.layout;
    for (uint32_t r = 0; r < proposed.regions.size(); ++r) {
      const Region& region = proposed.regions[r];
      if (named != !region.identity.empty() || region.identity.size() > 1024)
        return Status::Error("all regions must have bounded identities, or all be unnamed");
      if (named && !identities.insert(region.identity).second)
        return Status::Error("duplicate region identity in pool " + pool_id);
      order.emplace_back(p, r);
    }
  }
  if (named) {
    const auto region_at = [&](const auto& ref) -> const Region& {
      return (ref.first == part_index ? layout : pool->parts[ref.first].layout).regions[ref.second];
    };
    std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
      return region_at(a).identity < region_at(b).identity;
    });
    for (const auto& ref : order) {
      const Region& region = region_at(ref);
      schema.emplace_back(region.identity, region.unit_bytes);
    }
  }
  Group& group = groups_[pool->group];
  if (named) {
    if (!group.unit_bytes.empty() || (complete && !group.schema.empty() && group.schema != schema))
      return Status::Error("named slot schema differs from group " + pool->group);
  } else if (!group.schema.empty()) {
    return Status::Error("unnamed layout cannot join a named group");
  }
  if (!named && part_index < group.unit_bytes.size() && !group.unit_bytes[part_index].empty() &&
      group.unit_bytes[part_index] != units) {
    for (const auto& entry : pools_) {
      const Pool* other = entry.second.get();
      if (other != pool && other->group == pool->group && part_index < other->parts.size() &&
          other->parts[part_index].bound) {
        return Status::Error("pool " + pool_id + " declares slot sizes that differ from group " +
                             pool->group);
      }
    }
  }
  if (pool->bound) {
    ResetSlotsLocked(pool);
  }
  Group& current = groups_[pool->group];
  if (!named) {
    if (!part->Positional()) ++current.positional_parts;
    if (current.unit_bytes.size() <= part_index) current.unit_bytes.resize(part_index + 1);
    current.unit_bytes[part_index] = std::move(units);
  }
  const bool was_bound = pool->bound;
  part->layout = layout;
  part->bound = true;
  pool->bound = std::all_of(pool->parts.begin(), pool->parts.end(),
                            [](const Part& p) { return p.attached && p.bound; });
  MORI_UMBP_INFO("[L1Pool] bound pool={} part={}/{} slots={} regions={}{}", pool_id, part_index,
                 pool->parts.size(), layout.num_slots, layout.regions.size(),
                 pool->bound ? "" : " (waiting for the other parts)");
  if (!pool->bound) return Status{};
  pool->region_order = std::move(order);
  pool->schema = std::move(schema);
  if (named) current.schema = pool->schema;
  // Room for every slot's key now, so the index never rehashes -- a pause of
  // tens of milliseconds at this size -- while engines are being served.
  if (was_bound) current.slots -= pool->num_slots;
  current.slots += layout.num_slots;
  current.content.reserve(current.slots);
  pool->content_group = &current;
  pool->num_slots = layout.num_slots;
  // Named layouts serialize one slot in canonical identity order. The same
  // key therefore describes the same bytes on PP/DP, with no staging buffer.
  uint64_t shape = 14695981039346656037ULL;
  if (named) {
    for (const auto& [identity, unit] : pool->schema) {
      shape = HashUnits(shape, identity.size());
      for (unsigned char c : identity) shape = HashUnits(shape, c);
      shape = HashUnits(shape, unit);
    }
  } else {
    for (const Part& p : pool->parts) {
      shape = HashUnits(shape, p.layout.regions.size());
      for (const Region& region : p.layout.regions) shape = HashUnits(shape, region.unit_bytes);
    }
  }
  char shape_text[17];
  std::snprintf(shape_text, sizeof(shape_text), "%016llx", static_cast<unsigned long long>(shape));
  pool->space_prefix = pool->group + "/" +
                       (named ? "named-v1-" : std::to_string(pool->parts.size()) + "x") +
                       shape_text;
  pool->peer_layout.clear();
  if (named) {
    pool->peer_layout = "named-v1:";
    for (const auto& [identity, unit] : pool->schema)
      pool->peer_layout +=
          std::to_string(identity.size()) + ":" + identity + ":" + std::to_string(unit) + ";";
  } else if (pool->parts.size() > 1) {
    pool->peer_layout = "parts-v1:";
    for (const Part& p : pool->parts) {
      pool->peer_layout += "[";
      for (const Region& r : p.layout.regions)
        pool->peer_layout += std::to_string(r.unit_bytes) + ",";
      pool->peer_layout += "]";
    }
  }
  pool->backed = std::all_of(pool->parts.begin(), pool->parts.end(),
                             [](const Part& p) { return p.registered; });
  pool->slots.assign(layout.num_slots, Slot{});
  ResetSlotsLocked(pool);
  return Status{};
}

OpenResult PoolManager::Open(const std::string& pool_id) {
  CallScope in_call(this, kOpen);
  OpenResult result;
  std::unique_lock<std::mutex> lock(mutex_);
  result.status = WaitIdleLocked(lock, pool_id, "open");
  if (!result.status.ok) return result;
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    result.status = Status::Error("pool " + pool_id + " is not attached and bound");
    return result;
  }
  ResetSlotsLocked(pool);
  result.num_slots = pool->num_slots;
  result.incarnation = incarnation_;
  const Part& part = pool->parts[0];
  result.memory_kind = part.external ? (part.external_kind.empty() ? "hip_ipc" : part.external_kind)
                                     : part.exported.kind;
  MORI_UMBP_INFO("[L1Pool] opened pool={} slots={}", pool_id, result.num_slots);
  return result;
}

AllocateResult PoolManager::Allocate(const std::string& pool_id, uint32_t count,
                                     uint32_t min_count) {
  return Grant(pool_id, count, min_count, false);
}

AllocateResult PoolManager::Reserve(const std::string& pool_id, uint32_t count,
                                    uint32_t min_count) {
  return Grant(pool_id, count, min_count, true);
}

AllocateResult PoolManager::Grant(const std::string& pool_id, uint32_t count, uint32_t min_count,
                                  bool defer_writeback) {
  CallScope in_call(this, kAllocate);
  AllocateResult result;
  std::unique_lock<std::mutex> lock(mutex_);
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    result.status = Status::Error("pool " + pool_id + " is not attached and bound");
    return result;
  }
  ++pool->busy;  // Retain partial grants and writeback victims across waits.
  const auto deadline = std::chrono::steady_clock::now() + kPinnedWait;
  // A victim is unindexed and held immediately. Its old bytes must survive
  // until the write completes, even if we return the slot ID early.
  std::vector<StoreSlot> victims;
  while (result.slots.size() < count) {
    uint32_t slot = 0;
    const bool required = result.slots.size() < min_count;
    if (TakeFreeLocked(pool, &slot, required ? &result.evicted_keys : nullptr,
                       /*settled_only=*/false, &victims)) {
      pool->slots[slot].state = SlotState::kHeld;
      ++pool->held;
      result.slots.push_back(slot);
      continue;
    }
    if (!required) break;
    // Every remaining free slot is being read by a copy; those finish quickly.
    if (!HasPinnedFreeLocked(pool)) break;
    if (idle_.wait_until(lock, deadline) == std::cv_status::timeout) break;
    pool = FindLocked(pool_id);
    if (pool == nullptr || !pool->bound || pool->quarantined) {
      result.status = Status::Error("pool " + pool_id + " was detached");
      if (pool != nullptr) --pool->busy;
      idle_.notify_all();
      return result;
    }
  }
  if (store_options_.owner_lead_ms && store_options_.ownership_role == OwnershipRole::kDecode &&
      !result.slots.empty()) {
    pool->demand.Grant(Clock::now(), static_cast<uint32_t>(result.slots.size()));
    store_wake_.notify_one();
  }
  if (!victims.empty()) {
    const StoreCall call = StoreCallLocked(pool);
    if (defer_writeback && !stopping_ && call.store != nullptr) {
      if (!reservation_worker_.joinable()) {
        try {
          reservation_worker_ = std::thread(&PoolManager::ReservationWorker, this);
        } catch (const std::exception& error) {
          MORI_UMBP_WARN("[L1Pool] cannot start reservation worker, writing inline: {}",
                         error.what());
        }
      }
      if (reservation_worker_.joinable()) {
        if (++next_reservation_ == 0) ++next_reservation_;
        result.reservation = next_reservation_;
        result.pending_slots.reserve(victims.size());
        // One pin per pending ID bounds the queue by the total slot count.
        // Retain the pool separately for each batch, including queued work.
        for (size_t first = 0; first < victims.size(); first += kAheadBatch) {
          const size_t end = std::min(first + kAheadBatch, victims.size());
          auto batch = pending_writes_.insert(pending_writes_.end(),
                                              PendingWrite{pool, call, {}, end - first});
          batch->slots.reserve(end - first);
          for (size_t i = first; i < end; ++i) {
            Slot& slot = pool->slots[victims[i].slot];
            ++slot.pins;
            slot.writeback_pending = true;
            slot.queued_batch = batch;
            slot.queued_index = static_cast<uint32_t>(i - first);
            slot.reservation = result.reservation;
            result.pending_slots.push_back(victims[i].slot);
            batch->slots.push_back(std::move(victims[i]));
          }
          ++pool->busy;
        }
        const uint64_t reserved_before = pool->reserved_victims;
        pool->reserved_victims += victims.size();
        --pool->busy;
        // The pool's first reservation, then one line per kReservationLogEvery
        // victims: a burst reserves on every grant.
        const bool crossed =
            pool->reserved_victims / kReservationLogEvery != reserved_before / kReservationLogEvery;
        if (reserved_before == 0 || crossed) {
          MORI_UMBP_INFO(
              "[L1Pool] reserve pool={} reservation={} granted={} pending={} "
              "reserved_total={} drained_total={}",
              pool_id, result.reservation, result.slots.size(), victims.size(),
              pool->reserved_victims, pool->drained_victims);
        }
        reservation_wake_.notify_one();
        return result;
      }
    }
    ++pool->busy;  // Open, a re-bind and Detach wait for the copy
    for (const auto& victim : victims) ++pool->slots[victim.slot].pins;
    lock.unlock();
    try {
      WriteBack(pool, victims, call, /*ahead=*/false);
    } catch (const BackingStoreCompletionUnknown& error) {
      lock.lock();
      pool->quarantined = true;
      result.status = Status::Error(error.what());
      result.slots.clear();
      idle_.notify_all();
      return result;
    }
    lock.lock();
    for (const auto& victim : victims) --pool->slots[victim.slot].pins;
    --pool->busy;
    idle_.notify_all();
  }
  --pool->busy;
  idle_.notify_all();
  if (pool->quarantined) {
    result.status = Status::Error("pool " + pool_id + " was quarantined during allocation");
  }
  return result;
}

void PoolManager::DropQueuedLocked(Pool* pool, Slot& slot) {
  // The old key was unindexed at reservation time. Invalidate the queue
  // entry itself before releasing its pin. The same physical ID may be
  // reserved again before this batch reaches the front of the queue.
  auto batch = slot.queued_batch;
  batch->slots[slot.queued_index].slot = kNoSlot;
  slot.queued_index = kNoSlot;
  slot.queued_batch = {};
  if (--batch->remaining == 0) {
    pending_writes_.erase(batch);
    --pool->busy;
  }
  --slot.pins;
  slot.writeback_pending = false;
  ++pool->drained_victims;
  ++pool->dropped_queued_slots;
  --pool->content_group->foreground;
  ++pool->lost_slots;
}

void PoolManager::ReservationWorker() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    reservation_wake_.wait(lock, [&] { return stopping_ || !pending_writes_.empty(); });
    if (pending_writes_.empty()) return;  // drain accepted work before shutdown
    PendingWrite work = std::move(pending_writes_.front());
    Pool* pool = work.pool;
    // Claim the entire batch under the same lock as DropQueuedLocked.
    // Never consult a cancelled source: its ID may already have a new owner.
    if (work.remaining != work.slots.size()) {
      work.slots.erase(std::remove_if(work.slots.begin(), work.slots.end(),
                                      [](const StoreSlot& s) { return s.slot == kNoSlot; }),
                       work.slots.end());
    }
    for (const StoreSlot& source : work.slots) {
      Slot& slot = pool->slots[source.slot];
      slot.queued_index = kNoSlot;
      slot.queued_batch = {};
    }
    pending_writes_.pop_front();
    if (pool->quarantined) continue;
    lock.unlock();
    try {
      WriteBack(pool, work.slots, work.call, /*ahead=*/false);
    } catch (...) {
      // Unknown completion may leave DMA reading the old bytes indefinitely.
      // Keep the pins and retained allocation even on teardown.
      lock.lock();
      pool->quarantined = true;
      MORI_UMBP_ERROR("[L1Pool] reservation writeback failed, quarantining pool={}", pool->id);
      idle_.notify_all();
      continue;
    }
    lock.lock();
    for (const StoreSlot& source : work.slots) {
      Slot& slot = pool->slots[source.slot];
      --slot.pins;
      slot.writeback_pending = false;
    }
    pool->drained_victims += work.slots.size();
    --pool->busy;
    idle_.notify_all();
  }
}

Status PoolManager::WaitWritable(const std::string& pool_id, uint64_t reservation,
                                 const std::vector<uint32_t>& slots, bool drop_queued) {
  if (reservation == 0 || slots.empty()) return Status::Error("empty reservation or slot list");
  const auto started = std::chrono::steady_clock::now();
  // End the server-side wait before the 90 s RPC deadline. A timeout
  // does not release the reservation or cancel an outstanding DMA.
  const auto deadline = started + std::chrono::seconds(85);
  size_t dropped = 0;
  bool waited_for_copy = false;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    // A release, reset or detach may run between completion and wakeup.
    Pool* pool = FindLocked(pool_id);
    if (pool == nullptr || !pool->bound || pool->quarantined)
      return Status::Error("reservation pool unavailable or quarantined: " + pool_id);
    // Validate the whole request before cancelling even one write.
    for (uint32_t id : slots) {
      if (id >= pool->slots.size() || pool->slots[id].state != SlotState::kHeld ||
          pool->slots[id].reservation != reservation)
        return Status::Error("stale or invalid slot reservation: " + pool_id);
    }
    bool pending = false;
    for (uint32_t id : slots) {
      Slot& slot = pool->slots[id];
      if (drop_queued && slot.queued_index != kNoSlot) {
        DropQueuedLocked(pool, slot);
        ++dropped;
      }
      pending |= slot.writeback_pending;
    }
    if (drop_queued) {
      if (dropped) idle_.notify_all();  // also wake other waiters on this subset
      waited_for_copy = pending;
      drop_queued = false;  // any remaining reads are already owned by the worker
    }
    if (!pending) {
      const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      ++pool->reservation_waits;
      pool->reservation_wait_micros += micros;
      // An owner waits before every chunk it computes: the totals in one line
      // per kReservationWaitLogEvery waits, and any single slow wait.
      if (micros >= kReservationSlowWaitMicros ||
          pool->reservation_waits % kReservationWaitLogEvery == 1)
        MORI_UMBP_INFO(
            "[L1Pool] wait writable pool={} reservation={} slots={} micros={} "
            "outstanding={} waits={} wait_micros_total={} dropped_queued={} "
            "dropped_queued_total={} waited_for_copy={}",
            pool_id, reservation, slots.size(), micros,
            pool->reserved_victims - pool->drained_victims, pool->reservation_waits,
            pool->reservation_wait_micros, dropped, pool->dropped_queued_slots, waited_for_copy);
      return {};
    }
    if (idle_.wait_until(lock, deadline) == std::cv_status::timeout)
      return Status::Error("reservation wait timed out with slots still held: " + pool_id);
  }
}

Status PoolManager::Commit(const std::string& pool_id, uint64_t committed, uint32_t part) {
  CallScope in_call(this, kCommit);
  std::lock_guard<std::mutex> lock(mutex_);
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr) return Status::Error("unknown pool " + pool_id);
  if (part >= pool->parts.size()) {
    return Status::Error("pool " + pool_id + " has no part " + std::to_string(part));
  }
  if (pool->quarantined) return Status::Error("pool is quarantined");
  pool->parts[part].committed = std::max(pool->parts[part].committed, committed);
  // A slot is one slot on every part: it has landed when the slowest has.
  uint64_t slowest = pool->parts[0].committed;
  for (const Part& p : pool->parts) slowest = std::min(slowest, p.committed);
  const bool advanced = slowest > pool->committed;
  pool->committed = slowest;
  // A fetch into this pool's held slots may be waiting for them to settle.
  idle_.notify_all();
  // And so may published slots bound for the store.
  if (advanced && !pool->fresh.empty()) store_wake_.notify_one();
  if (advanced && store_options_.ownership_role == OwnershipRole::kDecode &&
      !pending_claims_.empty())
    owner_wake_.notify_one();
  return Status{};
}

bool PoolManager::RemapsClaimLocked(const Pool& pool, const std::vector<Op>& ops) const {
  const auto& content = pool.content_group->content;
  for (const auto& op : ops) {
    if (op.kind != OpKind::kPublish || op.slot >= pool.num_slots) continue;
    const auto entry = content.find(op.key);
    if (entry == content.end()) continue;
    const auto& holders = entry->second;
    const auto prior = holders.find(&pool);
    if (prior == holders.size()) continue;
    const uint32_t old = holders[prior].slot;
    if (old != op.slot && pool.slots[old].claiming) return true;
  }
  return false;
}

Status PoolManager::Apply(const std::string& pool_id, const std::vector<Op>& ops, uint64_t stamp,
                          const std::vector<OwnershipNotice>& handoffs) {
  CallScope in_call(this, kApply);
  std::unique_lock<std::mutex> lock(mutex_);
  // A published slot that has landed already goes to the store at once; one
  // that has not waits for the Commit that says so.
  bool queued = false;
  struct WakeWriter {
    ~WakeWriter() {
      if (*queued) wake->notify_one();
    }
    const bool* queued;
    std::condition_variable* wake;
  } wake_writer{&queued, &store_wake_};
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    return Status::Error("pool " + pool_id + " is not attached and bound");
  }
  // A pin protects bytes, but a publish into a *different* slot would
  // silently retire the indexed copy. Fence only that exact remap, before
  // applying any ops. A sibling publisher never displaces this holder.
  if (claiming_pool_ == pool && RemapsClaimLocked(*pool, ops)) {
    ++pool->busy;
    ++claim_waiters_;
    ++pool->ownership_remap_waits;
    const auto start = Clock::now();
    const bool ready = idle_.wait_for(lock, kPinnedWait, [&] {
      return claiming_pool_ != pool || pool->quarantined || stopping_;
    });
    pool->ownership_remap_us +=
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    --pool->busy;
    if (--claim_waiters_ == 0) owner_wake_.notify_one();
    idle_.notify_all();
    if (!ready || pool->quarantined || stopping_)
      return Status::Error("cannot remap an in-flight claim: " + pool_id);
  }
  const bool fabric = api_->SupportsFabric();
  if (fabric || pool->reserved_victims != pool->drained_victims) {
    // Reject a whole batch before mutating it if it would reuse an in-flight
    // destination or change bytes pinned by another tray.
    for (const Op& op : ops) {
      if (op.slot >= pool->slots.size()) continue;
      const Slot& slot = pool->slots[op.slot];
      if (slot.writeback_pending)
        return Status::Error("apply during reservation writeback: " + pool_id);
      if (!fabric) continue;
      // Hold of cached content is a read-only prefix claim. Reuse for different
      // content must go through Allocate, which excludes pinned slots.
      if (slot.writers != 0 || (slot.pins != 0 && op.kind == OpKind::kPublish &&
                                (slot.content == nullptr || slot.content->first != op.key))) {
        return Status::Error("apply would reuse a slot with an in-flight copy: pool=" + pool_id +
                             " slot=" + std::to_string(op.slot) +
                             " kind=" + std::to_string(static_cast<int>(op.kind)) +
                             " pins=" + std::to_string(slot.pins) +
                             " writers=" + std::to_string(slot.writers) +
                             " indexed=" + std::to_string(slot.content != nullptr));
      }
    }
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    const Op& op = ops[i];
    auto fail = [&](const char* why) {
      return Status::Error("op " + std::to_string(i) + " on slot " + std::to_string(op.slot) +
                           " of pool " + pool_id + ": " + why);
    };
    if (op.slot >= pool->slots.size()) return fail("slot out of range");
    Slot& s = pool->slots[op.slot];
    if (s.writers != 0) return fail("slot has an in-flight writer");
    switch (op.kind) {
      case OpKind::kHold:
        if (s.state == SlotState::kHeld) break;
        if (s.state == SlotState::kFilling) return fail("hold of a slot being filled");
        if (fabric && s.pins != 0 && s.content == nullptr)
          return fail("reuse of a slot pinned by a reader");
        if (s.state == SlotState::kCached) {
          UncacheLocked(pool, op.slot);
          HolderUsedLocked(pool, op.slot);
          if (s.secondary) {
            // A new local use can produce a different handoff. Restore P's
            // ordinary write path until that transfer commits independently.
            --pool->ownership_resident;
            s.secondary = false;
            s.owner_version = ++next_owner_version_;
            if (WriteAtPublishLocked() && BackedLocked(pool) && !s.content->second.stored) {
              QueuePublicationLocked(pool, op.slot);
              queued = true;
            }
          }
        } else {
          UnvacateLocked(pool, op.slot);
        }
        s.state = SlotState::kHeld;
        if (s.content && s.content->second.primary)
          RefreshIdleLocked(pool->content_group, &s.content->second);
        ++pool->held;
        break;
      case OpKind::kRelease:
        if (s.state != SlotState::kHeld) return fail("release of a slot that is not held");
        s.reservation = 0;
        --pool->held;
        s.released = stamp;
        if (s.content != nullptr) {
          s.state = SlotState::kCached;
          if (s.content->second.primary) RefreshIdleLocked(pool->content_group, &s.content->second);
          if (s.secondary && !store_options_.owner_retain_hot)
            PushFront(pool, &pool->lru, op.slot);
          else
            PushBack(pool, &pool->lru, op.slot);
        } else {
          VacateLocked(pool, op.slot);
        }
        break;
      case OpKind::kPublish: {
        if (s.state != SlotState::kHeld) return fail("publish of a slot that is not held");
        if (op.key.empty()) return fail("publish without a key");
        if (s.content != nullptr && s.content->first == op.key) break;
        if (fabric && s.pins != 0) return fail("change of content pinned by a reader");
        UnindexLocked(pool, op.slot);
        // One lookup: the key's entry, made if this is its first holder.
        ContentEntry& entry = *pool->content_group->content.try_emplace(op.key).first;
        Holders& holders = entry.second;
        const size_t previous = holders.find(pool);
        if (previous != holders.size()) {
          // The same content, now named by this slot. The older copy stops
          // being reachable; if nobody holds it, it is simply free.
          const uint32_t old_slot = holders[previous].slot;
          Slot& old = pool->slots[old_slot];
          HolderLostLocked(pool, holders);
          holders.erase(previous);
          old.content = nullptr;
          if (old.secondary) --pool->ownership_resident;
          old.secondary = false;
          old.defer_until = {};
          old.owner_version = 0;
          old.peer_held = false;
          old.released = stamp;
          if (old.state == SlotState::kCached) {
            UncacheLocked(pool, old_slot);
            VacateLocked(pool, old_slot);
          }
        }
        s.content = &entry;
        s.peer_held = false;
        s.written = stamp;
        if (store_options_.ownership_role != OwnershipRole::kOff)
          s.owner_version = ++next_owner_version_;
        holders.push_back(Holder{pool, op.slot});
        HolderGainedLocked(pool, holders);
        HolderAddedLocked(&holders);
        ++pool->published_slots;
        // Write-through: to the store as soon as it has landed, unless the
        // store was given this key already.
        if (WriteAtPublishLocked() && BackedLocked(pool) && !holders.stored) {
          QueuePublicationLocked(pool, op.slot);
          queued = queued || Readable(*pool, s);
        }
        break;
      }
      default:
        return fail("unknown op");
    }
  }
  // Optional hints are admitted only after the complete Apply batch succeeds.
  for (const auto& notice : handoffs) NoticeLocked(pool, notice, stamp);
  return Status{};
}

FetchResult PoolManager::FetchLocal(const std::string& pool_id,
                                    const std::vector<std::string>& keys,
                                    const FetchOptions& options, bool allow_store) {
  FetchResult result;
  std::unique_lock<std::mutex> lock(mutex_);
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    result.status = Status::Error("pool " + pool_id + " is not attached and bound");
    return result;
  }
  // Read again after any wait: the pool may have been replaced meanwhile.
  Content* content = &pool->content_group->content;
  // Who holds `key`, or null: one lookup answers both questions below.
  auto holders_of = [&](const std::string& key) -> const Holders* {
    auto entry = content->find(key);
    return entry == content->end() ? nullptr : &entry->second;
  };
  // This pool's slot for the key, or kNoSlot.
  auto local_of = [&](const Holders* holders) -> uint32_t {
    if (holders == nullptr) return kNoSlot;
    const size_t mine = holders->find(pool);
    if (mine == holders->size()) return kNoSlot;
    const uint32_t slot = (*holders)[mine].slot;
    return pool->slots[slot].writers == 0 ? slot : kNoSlot;
  };
  // Another pool's settled copy, or null; always null when pools are not each
  // other's sources.
  auto source_of = [&](const Holders* holders) -> const Holder* {
    if (holders == nullptr || !peer_source_) return nullptr;
    for (const Holder& h : *holders) {
      // Not this pool, and not a slot its owner may still be writing.
      if (h.pool != pool && SameShape(*h.pool, *pool) && !h.pool->quarantined &&
          h.pool->slots[h.slot].writers == 0 && Readable(*h.pool, h.pool->slots[h.slot]))
        return &h;
    }
    return nullptr;
  };

  const bool into = !options.dst_slots.empty();
  // Whether a pool of the group can supply `key` to this call: a fetch into
  // the caller's slots does not look in this pool.
  auto in_pools = [&](const std::string& key, bool local_counts) {
    const Holders* holders = holders_of(key);
    return (local_counts && local_of(holders) != kNoSlot) || source_of(holders) != nullptr;
  };

  // The keys no pool can supply are looked up in the backing store, in one
  // call and without the lock, before anything is taken: `in_store[i]` then
  // says the store held keys[i] a moment ago. A call whose every key a pool
  // holds asks the store nothing.
  StoreCall store_call = StoreCallLocked(pool);
  std::vector<char> in_store;
  uint64_t lookup_micros = 0;
  const auto look_in_store = [&](bool local_counts, bool probe) {
    std::vector<std::string> ask;
    std::vector<size_t> ask_index;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (in_pools(keys[i], local_counts)) continue;
      ask.push_back(keys[i]);
      ask_index.push_back(i);
    }
    if (ask.empty()) return;
    const auto started = std::chrono::steady_clock::now();
    lock.unlock();
    std::vector<bool> found;
    {
      Flight flight(this, "store lookup", pool_id, ask.size(), 0);
      // A probe reads later and may want the keys kept; a fetch reads now.
      found = probe ? store_call.store->Lookup(store_call.space, ask)
                    : store_call.store->Contains(store_call.space, ask);
    }
    lock.lock();
    lookup_micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - started)
                                              .count());
    found.resize(ask.size(), false);
    in_store.assign(keys.size(), 0);
    for (size_t j = 0; j < ask.size(); ++j) in_store[ask_index[j]] = found[j] ? 1 : 0;
  };
  // The lock was given up for the lookup: the pool may be gone, or its group
  // cleared, and then the answer is for a key space nobody reads any more.
  const auto after_lookup = [&]() {
    pool = FindLocked(pool_id);
    if (pool == nullptr || !pool->bound || pool->quarantined) return false;
    content = &pool->content_group->content;
    const StoreCall now = StoreCallLocked(pool);
    if (now.store == nullptr || now.space != store_call.space) in_store.clear();
    store_call = now;
    pool->tier_micros += lookup_micros;
    return true;
  };
  auto held_by_store = [&](size_t i) { return i < in_store.size() && in_store[i] != 0; };

  if (options.probe_only) {
    if (allow_store && store_call.store != nullptr) {
      look_in_store(/*local_counts=*/true, /*probe=*/true);
      if (!after_lookup()) {
        result.status = Status::Error("pool " + pool_id + " was detached or quarantined");
        return result;
      }
    }
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!in_pools(keys[i], /*local_counts=*/true) && !held_by_store(i)) break;
      ++result.available;
    }
    return result;
  }
  uint64_t settle_micros = 0;  // waiting for the destinations' owner to commit
  const bool fabric = api_->SupportsFabric();
  // Retain the allocation and its layout through the settle wait as well as
  // the unlocked copy, including calls with only local hits or no copy steps.
  ++pool->busy;
  if (into) {
    // A regranted slot may still have its owner's writes in flight. They land
    // within a forward or two, and the owner's next Commit says so: wait for
    // that rather than leave the caller to recompute what it asked for. Past
    // the bound, the check below stops at the first unsettled slot.
    const auto settle_started = std::chrono::steady_clock::now();
    const auto settle_deadline = settle_started + kSettleWait;
    idle_.wait_until(lock, settle_deadline, [&] {
      pool = FindLocked(pool_id);
      if (pool == nullptr || !pool->bound || pool->quarantined) return true;
      for (size_t i = 0; i < keys.size(); ++i) {
        const uint32_t dst = options.dst_slots[i];
        if (dst < pool->slots.size() && !Fillable(*pool, pool->slots[dst])) return false;
      }
      return true;
    });
    if (pool == nullptr || !pool->bound || pool->quarantined) {
      result.status = Status::Error("pool " + pool_id + " was detached");
      if (pool != nullptr) --pool->busy;
      idle_.notify_all();
      return result;
    }
    content = &pool->content_group->content;
    store_call = StoreCallLocked(pool);
    settle_micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - settle_started)
                                              .count());
  }

  if (allow_store && store_call.store != nullptr) {
    look_in_store(/*local_counts=*/!into, /*probe=*/false);
    if (!after_lookup()) {
      result.status = Status::Error("pool " + pool_id + " was detached or quarantined");
      if (pool != nullptr) --pool->busy;
      idle_.notify_all();
      return result;
    }
  }

  // Plan under the lock: pick a source and a destination for every key, pin
  // the sources, and take the destinations off the free lists -- or, copying
  // into the caller's slots, check that it holds them.
  std::vector<CopyStep> steps;
  std::vector<StoreSlot> victims;  // slots evicted for this call, bound for the store
  std::vector<uint32_t> local_pins;
  if (!into) {
    // Every key of the call this pool already holds is pinned before any
    // destination is taken: room for an earlier key is never made by evicting
    // a later one.
    for (const std::string& key : keys) {
      const uint32_t local = local_of(holders_of(key));
      if (local == kNoSlot) continue;
      ++pool->slots[local].pins;
      local_pins.push_back(local);
    }
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    const std::string& key = keys[i];
    if (into) {
      const uint32_t dst = options.dst_slots[i];
      if (dst >= pool->slots.size() || pool->slots[dst].state != SlotState::kHeld ||
          pool->slots[dst].writeback_pending || (fabric && pool->slots[dst].content != nullptr)) {
        result.status = Status::Error("fetch into pool " + pool_id + ": slot " +
                                      std::to_string(dst) + " is not a writable held slot");
        break;
      }
      Slot& target = pool->slots[dst];
      if (api_->SupportsFabric() &&
          (target.writers != 0 || target.pins != 0 || target.content != nullptr)) {
        result.status = Status::Error("fetch destination is indexed, pinned or being written");
        break;
      }
      const Holder* source = source_of(holders_of(key));
      if (source == nullptr && !held_by_store(i)) break;
      if ((fabric && (pool->slots[dst].pins != 0 || pool->slots[dst].writers != 0)) ||
          !Fillable(*pool, pool->slots[dst])) {
        // Allocate may regrant a slot before its owner's writes complete:
        // owner-local reuse is ordered on that stream, but this copy is not.
        // Stop at the landed prefix; the caller still holds every destination.
        break;
      }
      if (source != nullptr) {
        ++source->pool->slots[source->slot].pins;
        ++source->pool->busy;
        steps.push_back(CopyStep{source->pool, source->slot, dst, i});
      } else {
        // From the store, which may have dropped the key by the time it is
        // read: the call then ends before this key.
        steps.push_back(CopyStep{nullptr, 0, dst, i});
      }
      ++pool->busy;
      ++pool->slots[dst].writers;
      result.slots.push_back(dst);
      continue;
    }
    const Holders* holders = holders_of(key);
    const uint32_t local = local_of(holders);
    if (local != kNoSlot && pool->slots[local].writers == 0) {
      result.slots.push_back(local);
      continue;
    }
    const Holder* found = source_of(holders);
    if (found == nullptr && !held_by_store(i)) break;
    // By value: making room below edits the index. Without one, from the store.
    const bool from_pool = found != nullptr;
    const Holder source = from_pool ? *found : Holder{};
    uint32_t dst = 0;
    if (!TakeFreeLocked(pool, &dst, &result.evicted_keys, /*settled_only=*/true, &victims)) break;
    pool->slots[dst].state = SlotState::kFilling;
    if (from_pool) {
      ++source.pool->slots[source.slot].pins;
      ++source.pool->busy;
      steps.push_back(CopyStep{source.pool, source.slot, dst, i});
    } else {
      steps.push_back(CopyStep{nullptr, 0, dst, i});
    }
    ++pool->busy;
    result.slots.push_back(dst);
  }

  // Copy without the lock. The call retains the destination and each step
  // retains its source, so Detach, Open and re-bind wait for completion.
  // Keep the lock when there is nothing to copy.
  const bool copying = !steps.empty();
  if (copying) lock.unlock();
  const auto started = std::chrono::steady_clock::now();
  std::vector<bool> copied(steps.size(), false);
  bool failed = false;
  std::string copy_error;
  // Logical fields map to the destination parts, independently of the source partition.
  const size_t num_parts = pool->parts.size();
  std::vector<std::vector<MemoryApi::Fragment>> fragments(num_parts);
  // The slots this call evicted to make room go to the store before it fills
  // them.
  if (!victims.empty()) {
    try {
      WriteBack(pool, victims, store_call, /*ahead=*/false);
    } catch (const BackingStoreCompletionUnknown& error) {
      lock.lock();
      pool->quarantined = true;
      result.completion_unknown = true;
      result.status = Status::Error(error.what());
      result.slots.clear();
      idle_.notify_all();
      return result;
    }
  }
  uint64_t slot_bytes = 0;
  for (const Part& part : pool->parts) {
    for (const Region& region : part.layout.regions) slot_bytes += region.unit_bytes;
  }
  // The steps the store supplies: it reads each key into its destination slot.
  std::vector<size_t> store_steps;
  std::vector<BackingStore::Block> store_blocks;
  uint64_t store_micros = 0;
  bool completion_unknown = false;
  bool peer_copy_unknown = false;  // a copy between pools came back undrained
  std::string store_error;
  bool store_unknown = false;
  size_t store_dropped = 0;             // keys the store held at the lookup and not at the read
  std::vector<std::string> store_keys;  // keys of in-flight store reads
  size_t run_start = 0;
  while (run_start < steps.size()) {
    const CopyStep& first = steps[run_start];
    if (first.src == nullptr) {
      store_steps.push_back(run_start);
      store_blocks.emplace_back();
      store_blocks.back().key = keys[first.key_index];
      store_keys.push_back(keys[first.key_index]);
      AppendFragments(*pool, first.dst_slot, &store_blocks.back().fragments);
      ++run_start;
      continue;
    }
    size_t run_end = run_start + 1;
    while (run_end < steps.size() && steps[run_end].src == first.src &&
           steps[run_end].src_slot == steps[run_end - 1].src_slot + 1 &&
           steps[run_end].dst_slot == steps[run_end - 1].dst_slot + 1) {
      ++run_end;
    }
    const uint64_t run_slots = run_end - run_start;
    for (size_t i = 0; i < pool->region_order.size(); ++i) {
      const auto [dp, dr] = pool->region_order[i];
      const auto [sp, sr] = first.src->region_order[i];
      const Part& dst_part = pool->parts[dp];
      const Part& src_part = first.src->parts[sp];
      const Region& dst_region = dst_part.layout.regions[dr];
      const Region& src_region = src_part.layout.regions[sr];
      const uint64_t unit = dst_region.unit_bytes;
      void* dst =
          static_cast<char*>(dst_part.base) + dst_region.offset + uint64_t{first.dst_slot} * unit;
      const void* src = static_cast<const char*>(src_part.base) + src_region.offset +
                        uint64_t{first.src_slot} * unit;
      fragments[dp].push_back(MemoryApi::Fragment{dst, src, run_slots * unit, src_part.device});
    }
    run_start = run_end;
  }
  // One batch a part for the whole call, landed before it returns: nothing is
  // handed to the requester before then. The parts are on different devices,
  // so their batches run side by side, and the store's reads beside them; a
  // slot copied from a pool counts only if every part of it landed, and one
  // read from the store only if the store filled it.
  bool store_flights_begun = false;
  if (!steps.empty()) {
    std::vector<bool> read(store_steps.size(), false);
    std::thread reader;
    const bool from_pools = store_steps.size() != steps.size();
    const auto read_store = [&] {
      const auto read_started = std::chrono::steady_clock::now();
      Flight flight(this, "store read", pool_id, store_steps.size(),
                    store_steps.size() * slot_bytes);
      try {
        read = StoreBlocks(store_call, std::move(store_blocks), /*write=*/false);
      } catch (const BackingStoreCompletionUnknown& error) {
        store_unknown = true;
        store_error = error.what();
      }
      store_micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - read_started)
                                               .count());
    };
    if (!store_steps.empty() && store_call.store != nullptr) {
      // In flight from before the store is asked: a drop of one of these keys
      // it reports from here on may have come after it supplied the key.
      BeginStoreFlight(store_call, store_keys);
      store_flights_begun = true;
      if (from_pools) {
        reader = std::thread(read_store);
      } else {
        read_store();
      }
    }
    if (from_pools) {
      const size_t pool_steps = steps.size() - store_steps.size();
      Flight flight(this, "copy between pools", pool_id, pool_steps, pool_steps * slot_bytes);
      std::vector<CopyOutcome> outcomes(num_parts, CopyOutcome{true, true, {}});
      const auto copy_part = [&](size_t p) {
        if (!fragments[p].empty())
          outcomes[p] = TryCopyBatch(*api_, pool->parts[p].device, fragments[p]);
      };
      std::vector<std::thread> workers;
      for (size_t p = 1; p < num_parts; ++p) workers.emplace_back(copy_part, p);
      copy_part(0);
      for (std::thread& worker : workers) worker.join();
      for (size_t p = 0; p < num_parts; ++p) {
        completion_unknown = completion_unknown || !outcomes[p].drained;
        peer_copy_unknown = peer_copy_unknown || !outcomes[p].drained;
        if (outcomes[p].ok) continue;
        if (!failed) copy_error = "part " + std::to_string(p) + ": " + outcomes[p].error;
        failed = true;
      }
    }
    if (reader.joinable()) reader.join();
    if (store_unknown) {
      completion_unknown = true;
      copy_error = store_error;
    }
    for (size_t i = 0; i < steps.size(); ++i) copied[i] = steps[i].src != nullptr && !failed;
    for (size_t j = 0; j < store_steps.size(); ++j) {
      copied[store_steps[j]] = read[j];
      if (!read[j]) ++store_dropped;
    }
  }
  result.copy_micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now() - started)
                                                 .count());
  if (copying) lock.lock();
  if (completion_unknown) {
    pool->quarantined = true;
    for (const CopyStep& step : steps) {
      if (step.src == nullptr) continue;
      if (peer_copy_unknown) {
        // A copy may still be reading this source: its pin is retained. Make
        // its owner's Clear/Detach fail promptly instead of waiting forever
        // for the retained busy guard.
        step.src->quarantined = true;
      } else {
        // Only the store's read is unknown. Every copy between pools has
        // drained, so nothing reads this source any more.
        --step.src->slots[step.src_slot].pins;
        --step.src->busy;
      }
    }
    result.completion_unknown = true;
    result.status = Status::Error("copy completion unknown: " + copy_error);
    result.slots.clear();
    // Preserve every destination writer and busy reference, and the source
    // pins of a copy between pools that may still be running.
    idle_.notify_all();
    return result;
  }

  // Commit: a copied slot becomes cached content of this pool.
  const uint64_t store_generation_now = pool->content_group->generation;
  // Per step, whether the store reported a drop of its key while it was read.
  std::vector<char> store_key_dropped(steps.size(), 0);
  if (store_flights_begun) {
    const std::vector<bool> dropped = EndStoreFlightLocked(store_call, store_keys);
    for (size_t j = 0; j < store_steps.size() && j < dropped.size(); ++j) {
      store_key_dropped[store_steps[j]] = dropped[j] ? 1 : 0;
    }
  }

  size_t valid_keys = result.slots.size();
  std::vector<std::pair<std::string, uint32_t>> sources;  // runs, for the log
  for (size_t i = 0; i < steps.size(); ++i) {
    const CopyStep& step = steps[i];
    if (step.src != nullptr) {
      --step.src->slots[step.src_slot].pins;
      --step.src->busy;
    }
    --pool->busy;
    // Who a landed slot came from: another pool, or the backing store.
    const auto count_source = [&] {
      const std::string from = step.src != nullptr ? step.src->id : std::string("store");
      if (step.src != nullptr) {
        ++step.src->served_out_slots;
      } else {
        ++pool->loaded_slots;
      }
      if (sources.empty() || sources.back().first != from) sources.emplace_back(from, 0u);
      ++sources.back().second;
      result.copied_bytes += slot_bytes;
    };
    Slot& d = pool->slots[step.dst_slot];
    const std::string& key = keys[step.key_index];
    const bool usable = copied[i] && step.key_index < valid_keys;
    if (into) {
      --d.writers;
      // The caller's slot, which it publishes itself: only the count moves.
      if (usable) {
        count_source();
        ++pool->fetched_in_slots;
        ++result.copied_slots;
        // Load and remove: this is how an engine loads (it publishes the slot
        // afterwards, as content never written). The store's copy, aged from
        // this read, is given up once the lease is over and the slot is
        // published; a write of the block then is a real one.
        if (RemoveOnLoadLocked() && step.src == nullptr &&
            store_generation_now == store_call.generation && store_key_dropped[i] == 0) {
          pending_removes_.push_back(
              PendingRemove{store_call.space, key,
                            std::chrono::steady_clock::now() +
                                std::chrono::milliseconds(store_options_.remove_delay_ms),
                            0});
          remove_wake_.notify_one();
        }
      } else {
        valid_keys = std::min(valid_keys, step.key_index);
      }
      continue;
    }
    ContentEntry* entry = nullptr;
    uint32_t existing = kNoSlot;
    if (usable) {
      entry = &*content->try_emplace(key).first;
      existing = local_of(&entry->second);
    }
    if (usable && existing == kNoSlot) {
      d.content = entry;
      d.peer_held = false;
      // The copy has landed and the owner has never used this content.
      d.written = 0;
      d.released = 0;
      d.state = SlotState::kCached;
      PushBack(pool, &pool->lru, step.dst_slot);
      entry->second.push_back(Holder{pool, step.dst_slot});
      HolderGainedLocked(pool, entry->second);
      HolderAddedLocked(&entry->second);
      // What was just read from the store is there: evicting this copy, the
      // last one or not, writes nothing. Not so after a Clear during the read.
      // Nor when the store reported a drop of this key while the read ran: it
      // may have dropped it right after supplying it.
      if (step.src == nullptr && store_generation_now == store_call.generation &&
          store_key_dropped[i] == 0) {
        MarkStoredLocked(&entry->second);
        // Load and remove: ask the store to give this copy up once its read
        // lease is over. Until it has, the mark above stands.
        if (RemoveOnLoadLocked() && entry->second.stored) {
          pending_removes_.push_back(
              PendingRemove{store_call.space, key,
                            std::chrono::steady_clock::now() +
                                std::chrono::milliseconds(store_options_.remove_delay_ms),
                            0});
          remove_wake_.notify_one();
        }
      }
      count_source();
      ++pool->fetched_in_slots;
      ++result.copied_slots;
      continue;
    }
    VacateLocked(pool, step.dst_slot);
    if (usable) {
      // Published here while the copy ran; that slot is the one to report.
      result.slots[step.key_index] = existing;
    } else {
      valid_keys = std::min(valid_keys, step.key_index);
    }
  }
  for (uint32_t slot : local_pins) --pool->slots[slot].pins;
  --pool->busy;
  result.slots.resize(valid_keys);
  pool->fetched_in_bytes += result.copied_bytes;
  pool->copy_micros += result.copy_micros;
  pool->tier_micros += store_micros;
  idle_.notify_all();

  if (store_dropped != 0) {
    MORI_UMBP_INFO(
        "[L1Pool] fetch pool={}: the backing store no longer had {} of the {} keys it was "
        "asked for",
        pool_id, store_dropped, store_steps.size());
  }

  if (failed) {
    MORI_UMBP_ERROR("[L1Pool] fetch into pool={} stopped after {} of {} keys: {}", pool_id,
                    valid_keys, keys.size(), copy_error);
  } else if (result.copied_slots != 0) {
    std::string from;
    for (const auto& source : sources) {
      from += (from.empty() ? "" : ",") + source.first + "x" + std::to_string(source.second);
    }
    MORI_UMBP_INFO(
        "[L1Pool] fetch pool={} keys={} resident={} copied_slots={} bytes={} micros={} "
        "settle_wait_micros={} from={}",
        pool_id, keys.size(), result.slots.size(), result.copied_slots, result.copied_bytes,
        result.copy_micros, settle_micros, from);
  }
  return result;
}

Status PoolManager::Clear(const std::string& pool_id) {
  CallScope in_call(this, kClear);
  std::unique_lock<std::mutex> lock(mutex_);
  Status idle = WaitIdleLocked(lock, pool_id, "clear", /*detaching=*/false, /*group_clear=*/true);
  if (!idle.ok) return idle;
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    return Status::Error("pool " + pool_id + " is not attached and bound");
  }
  pool->probe_hint = {};
  for (uint32_t slot = 0; slot < pool->slots.size(); ++slot) {
    Slot& s = pool->slots[slot];
    UnindexLocked(pool, slot);
    if (s.state == SlotState::kCached) {
      UncacheLocked(pool, slot);
      VacateLocked(pool, slot);
    }
  }
  // What the owner asked to forget must not come back from the backing store
  // either (an engine clears its pool when the content no longer matches its
  // weights). The store has no way to delete a key, so the group moves to a
  // key space of its own from here on -- one no earlier Clear used, in this
  // process or one before it: what the group wrote stays in the store,
  // unreachable, until the store evicts it. That holds for every pool of the
  // group, whose content means the same thing as this pool's.
  if (store_ != nullptr) {
    Group* group = pool->content_group;
    const uint64_t now =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::system_clock::now().time_since_epoch())
                                  .count());
    group->generation = std::max(group->generation + 1, now);
    ForgetStoredLocked(group);
    // Peer last copy: what the group's other pools were told a peer holds was
    // said for the key space left behind, where the peer goes on writing.
    if (WithdrawPeerAnswersLocked(group)) store_wake_.notify_one();
    if (store_options_.peer_last_copy) {
      MORI_UMBP_WARN(
          "[L1Pool] peer last copy: a Clear of pool {} moved group {} to a key space of its own; "
          "no peer shares it, so nothing of this group is left to a peer until this server "
          "restarts",
          pool_id, pool->group);
    }
    // Write-through: what the group's other pools still hold is written
    // again, where the group now looks.
    if (WriteAtPublishLocked()) {
      for (auto& entry : group->content) {
        for (const Holder& holder : entry.second) {
          if (BackedLocked(holder.pool)) holder.pool->ready.push_back(holder.slot);
        }
      }
      store_wake_.notify_one();
    }
  }
  return Status{};
}

Status PoolManager::Detach(const std::string& pool_id) {
  CallScope in_call(this, kDetach);
  std::unique_lock<std::mutex> lock(mutex_);
  if (HasPendingAttachLocked(pool_id)) {
    return Status::Error("detach: pool attachment is in progress; retain the allocation");
  }
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr) return Status{};
  return DestroyLocked(lock, pool);
}

std::vector<PoolStats> PoolManager::Stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<PoolStats> out;
  out.reserve(pools_.size());
  for (const auto& entry : pools_) {
    const Pool& pool = *entry.second;
    PoolStats stats;
    stats.pool_id = pool.id;
    stats.group = pool.group;
    stats.device = pool.parts[0].device;
    for (const Part& part : pool.parts) stats.bytes += part.attached ? part.bytes : 0;
    stats.parts = static_cast<uint32_t>(pool.parts.size());
    stats.num_slots = static_cast<uint32_t>(pool.slots.size());
    stats.held = pool.held;
    stats.cached = pool.lru.size + pool.kept.size;
    stats.vacant = static_cast<uint32_t>(pool.vacant.size() + pool.unsettled.size());
    stats.evicted = pool.evicted;
    stats.fetched_in_slots = pool.fetched_in_slots;
    stats.fetched_in_bytes = pool.fetched_in_bytes;
    stats.served_out_slots = pool.served_out_slots;
    stats.copy_micros = pool.copy_micros;
    stats.written_back_slots = pool.written_back_slots;
    stats.written_ahead_slots = pool.written_ahead_slots;
    stats.loaded_slots = pool.loaded_slots;
    stats.lost_slots = pool.lost_slots;
    stats.ownership_granted = pool.ownership_granted;
    stats.ownership_skipped = pool.ownership_skipped;
    stats.ownership_denied = pool.ownership_denied;
    stats.ownership_uncertain = pool.ownership_uncertain;
    stats.ownership_debt = pool.content_group ? pool.content_group->primary_debt : 0;
    stats.ownership_initial = owner_initial_;
    stats.ownership_pressure_limit = OwnerPressureLimitLocked();
    stats.ownership_idle_dirty = pool.content_group ? pool.content_group->idle_dirty : 0;
    stats.ownership_foreground = pool.content_group ? pool.content_group->foreground : 0;
    stats.ownership_pressure_denied = pool.ownership_pressure_denied;
    stats.dropped_queued_slots = pool.dropped_queued_slots;
    stats.tier_micros = pool.tier_micros;
    stats.published_slots = pool.published_slots;
    stats.offered_slots = pool.offered_slots;
    stats.unstored_slots = pool.unstored;
    stats.store_released_slots = pool.store_released_slots;
    stats.store_dropped_held_slots = pool.store_dropped_held_slots;
    stats.store_dropped_keys =
        pool.content_group == nullptr ? 0 : pool.content_group->store_dropped_keys;
    stats.peer_held_ahead_slots = pool.peer_held_ahead_slots;
    stats.peer_held_evictions = pool.peer_held_evictions;
    stats.peer_holds_calls = pool.peer_holds_calls;
    stats.peer_holds_keys = pool.peer_holds_keys;
    out.push_back(std::move(stats));
  }
  std::sort(out.begin(), out.end(),
            [](const PoolStats& a, const PoolStats& b) { return a.pool_id < b.pool_id; });
  return out;
}

FetchResult PoolManager::Fetch(const std::string& pool_id, const std::vector<std::string>& keys,
                               const FetchOptions& options) {
  CallScope in_call(this, kFetch);
  if (!options.probe_only && options.dst_slots.empty())
    return FetchLocal(pool_id, keys, options, true);
  Pool* retained = nullptr;
  bool use_peers = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    Pool* pool = FindLocked(pool_id);
    if (pool == nullptr || !pool->bound || pool->quarantined) {
      FetchResult bad;
      bad.status = Status::Error("pool is unavailable or quarantined");
      return bad;
    }
    if (!options.probe_only && pool->reserved_victims != pool->drained_victims) {
      for (uint32_t dst : options.dst_slots) {
        if (dst < pool->slots.size() && pool->slots[dst].writeback_pending) {
          FetchResult bad;
          bad.status = Status::Error("fetch during reservation writeback: " + pool_id);
          return bad;
        }
      }
    }
    use_peers = peer_source_ && !peers_.empty();
    if (api_->SupportsFabric()) {
      retained = pool;
      ++pool->busy;
    }
  }
  const auto release = [this](Pool* pool) {
    if (pool == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    --pool->busy;
    idle_.notify_all();
  };
  std::unique_ptr<Pool, decltype(release)> guard(retained, release);
  if (!options.probe_only) {
    std::unordered_set<uint32_t> unique;
    if (options.dst_slots.size() < keys.size() ||
        (api_->SupportsFabric() &&
         std::any_of(options.dst_slots.begin(), options.dst_slots.begin() + keys.size(),
                     [&](uint32_t slot) { return !unique.insert(slot).second; }))) {
      FetchResult bad;
      bad.status = Status::Error("missing or overlapping destination slots");
      return bad;
    }
  }
  if (!use_peers) return FetchLocal(pool_id, keys, options, true);
  FetchResult result = FetchPeers(pool_id, keys, options);
  if (!result.status.ok || result.completion_unknown) return result;
  size_t leading = options.probe_only ? result.available : result.slots.size();
  if (leading >= keys.size()) return result;
  FetchOptions tail;
  tail.probe_only = options.probe_only;
  if (!tail.probe_only)
    tail.dst_slots.assign(options.dst_slots.begin() + leading, options.dst_slots.end());
  const std::vector<std::string> suffix(keys.begin() + leading, keys.end());
  FetchResult stored = FetchLocal(pool_id, suffix, tail, true);
  result.status = stored.status;
  result.completion_unknown = stored.completion_unknown;
  if (!stored.status.ok || stored.completion_unknown) {
    // A later store lookup may observe that another call quarantined the pool.
    // Do not return an earlier HBM prefix from an allocation that is unavailable.
    result.slots.clear();
    result.available = 0;
    return result;
  }
  result.slots.insert(result.slots.end(), stored.slots.begin(), stored.slots.end());
  result.available += stored.available;
  result.evicted_keys.insert(result.evicted_keys.end(), stored.evicted_keys.begin(),
                             stored.evicted_keys.end());
  result.copied_slots += stored.copied_slots;
  result.copied_bytes += stored.copied_bytes;
  result.copy_micros += stored.copy_micros;
  return result;
}

void PoolManager::ConfigurePeers(std::vector<std::shared_ptr<PeerApi>> peers) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!pools_.empty()) throw std::logic_error("configure peers before attaching pools");
  if (!peers.empty() && !api_->SupportsFabric()) {
    throw std::invalid_argument("native L1 peers require direct FABRIC memory");
  }
  if (peers.size() > 8 ||
      std::any_of(peers.begin(), peers.end(), [](const auto& p) { return p == nullptr; })) {
    throw std::invalid_argument("invalid native L1 peer list");
  }
  peers_ = std::move(peers);
}

std::vector<uint64_t> PoolManager::Units(const Pool& pool) {
  std::vector<uint64_t> units;
  for (const auto& [p, r] : pool.region_order)
    units.push_back(pool.parts[p].layout.regions[r].unit_bytes);
  return units;
}

bool PoolManager::PeerShapeLocked(const std::string& group, const std::vector<uint64_t>& units,
                                  const std::string& layout) const {
  const auto it = groups_.find(group);
  if (it == groups_.end() || it->second.slots == 0) return true;  // Clean miss.
  for (const auto& [id, pool] : pools_)
    if (pool->group == group && pool->bound && pool->peer_layout == layout && Units(*pool) == units)
      return true;
  return false;
}

const PoolManager::Holder* PoolManager::PeerSourceLocked(const std::string& group,
                                                         const std::string& key,
                                                         const std::string& layout) {
  auto g = groups_.find(group);
  if (g == groups_.end()) return nullptr;
  auto found = g->second.content.find(key);
  if (found == g->second.content.end()) return nullptr;
  for (const Holder& h : found->second) {
    const Pool& p = *h.pool;
    if (peer_source_ && p.bound && !p.quarantined && p.peer_layout == layout &&
        std::all_of(p.parts.begin(), p.parts.end(),
                    [](const Part& part) { return part.external_kind == "hip_fabric"; }) &&
        p.slots[h.slot].writers == 0 && Readable(p, p.slots[h.slot]))
      return &h;
  }
  return nullptr;
}

PeerProbeResult PoolManager::Probe(const std::string& group, const std::vector<std::string>& keys,
                                   const std::vector<uint64_t>& unit_bytes,
                                   const std::string& layout) {
  PeerProbeResult result;
  result.layout = layout;
  result.incarnation = incarnation_;
  std::lock_guard<std::mutex> lock(mutex_);
  result.read_epoch = ReadEpochLocked();
  if (!ValidPeerShape(keys, unit_bytes) || layout.size() > (1 << 20)) {
    result.status = Status::Error("invalid or oversized native L1 peer request");
    return result;
  }
  auto g = groups_.find(group);
  if (g == groups_.end()) return result;
  if (!PeerShapeLocked(group, unit_bytes, layout)) {
    result.status = Status::Error("native L1 peer layout does not match group");
    return result;
  }
  for (const std::string& key : keys) {
    if (PeerSourceLocked(group, key, layout) == nullptr) break;
    ++result.available;
  }
  return result;
}

bool PoolManager::WritesLastCopyLocked(const std::string& group, const std::string& key,
                                       const std::string& layout) {
  // What a fetch could read from here, as Probe counts it: a copy still
  // being written, or in a pool that is no fetch source, is not held.
  if (PeerSourceLocked(group, key, layout) == nullptr) return false;
  const Holders& holders = groups_.find(group)->second.content.find(key)->second;
  // In the store already, on its way there, or being dropped by it: nothing
  // this server writes again when the copy goes. Another server's load and
  // remove may have freed a stored key since, which this one is not told.
  if (!OfferableLocked(holders)) return false;
  // Whichever copy goes last has to have the store under it.
  return std::all_of(holders.begin(), holders.end(),
                     [this](const Holder& holder) { return BackedLocked(holder.pool); });
}

PeerHoldsResult PoolManager::Holds(const std::string& group, const std::vector<std::string>& keys,
                                   const std::vector<uint64_t>& unit_bytes,
                                   const std::string& layout, uint64_t generation) {
  PeerHoldsResult result;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!ValidPeerShape(keys, unit_bytes) || layout.size() > (1 << 20)) {
    result.status = Status::Error("invalid or oversized native L1 peer request");
    return result;
  }
  if (!PeerShapeLocked(group, unit_bytes, layout)) {
    result.status = Status::Error("native L1 peer layout does not match group");
    return result;
  }
  // The asker leaves what is held here to this server, so only a key this
  // server will write itself counts: it writes last copies at their eviction,
  // does not leave them to its peers in turn, and writes where the asker
  // looks (after a Clear on either side the two use different key spaces).
  const auto found = groups_.find(group);
  const bool same_space = found != groups_.end() && found->second.generation == generation;
  if (found != groups_.end() && !same_space && holds_other_generation_++ % 4096 == 0) {
    MORI_UMBP_WARN(
        "[L1Pool] peer last copy: a peer asks about group {} in store generation {}, which is "
        "in generation {} here (a Clear on one of the two servers): nothing here is left to "
        "this server until both are in one generation again ({} such calls)",
        group, generation, found->second.generation, holds_other_generation_);
  }
  const bool writes = store_options_.ownership_role == OwnershipRole::kOff &&
                      store_options_.store_shared && store_options_.write_at_eviction &&
                      !store_options_.peer_last_copy && same_space;
  result.held.reserve(keys.size());
  for (const std::string& key : keys)
    result.held.push_back(writes && WritesLastCopyLocked(group, key, layout));
  return result;
}

PeerReadResult PoolManager::AcquireRead(const PeerReadRequest& request) {
  PeerReadResult result;
  result.incarnation = incarnation_;
  result.layout = request.layout;
  std::unique_lock<std::mutex> lock(mutex_);
  const uint64_t epoch = ReadEpochLocked();
  if (request.expected_incarnation != incarnation_ || request.operation_id.empty() ||
      request.operation_id.size() > 256 || OperationEpoch(request.operation_id) != epoch ||
      !ValidPeerShape(request.keys, request.unit_bytes) || request.layout.size() > (1 << 20)) {
    result.status =
        Status::Error("invalid native L1 read, expired admission epoch or stale owner incarnation");
    return result;
  }
  auto old = read_grants_.find(request.operation_id);
  if (old != read_grants_.end()) {
    const ReadGrant& grant = old->second;
    if (grant.released) {
      result.status = Status::Error("native L1 read operation was already released");
      return result;
    }
    if (grant.request.group != request.group || grant.request.keys != request.keys ||
        grant.request.unit_bytes != request.unit_bytes || grant.request.layout != request.layout) {
      result.status = Status::Error("native L1 operation id reused for a different request");
      return result;
    }
    return grant.result;
  }
  if (read_grants_.size() >= kPeerReceipts) {
    result.status =
        Status::Error("native L1 read receipt budget exhausted in current admission epoch");
    return result;
  }
  ReadGrant grant;
  grant.request = request;
  auto group = groups_.find(request.group);
  if (group != groups_.end() &&
      !PeerShapeLocked(request.group, request.unit_bytes, request.layout)) {
    result.status = Status::Error("native L1 peer layout does not match group");
    return result;
  }
  // Lookup and pin occur under the same mutex; Probe was only a hint. Pool
  // replacement/rebinding waits on busy, so this grant needs no cached locator.
  std::unordered_map<std::string, uint32_t> handles;
  // Slots granted from each local pool, for the log line below.
  std::vector<std::pair<const Pool*, uint32_t>> served;
  result.regions.reserve(request.keys.size() * request.unit_bytes.size());
  for (const std::string& key : request.keys) {
    const Holder* source = PeerSourceLocked(request.group, key, request.layout);
    if (source == nullptr) break;
    const Pool& p = *source->pool;
    auto from = std::find_if(served.begin(), served.end(),
                             [&](const auto& entry) { return entry.first == &p; });
    if (from == served.end()) {
      served.emplace_back(&p, 1);
    } else {
      ++from->second;
    }
    for (const auto& [part_index, region_index] : p.region_order) {
      const Part& part = p.parts[part_index];
      const Region& r = part.layout.regions[region_index];
      const auto [handle, added] = handles.try_emplace(part.external_handle, result.handles.size());
      if (added) result.handles.push_back(part.external_handle);
      result.regions.push_back(PeerReadRegion{
          handle->second, part.external_offset + r.offset + uint64_t{source->slot} * r.unit_bytes,
          r.unit_bytes});
    }
    ++source->pool->slots[source->slot].pins;
    ++source->pool->busy;
    grant.sources.push_back(*source);
    ++result.available;
  }
  grant.result = result;
  read_grants_.emplace(request.operation_id, std::move(grant));
  if (served.empty()) return result;
  // The reader's "[L1Peer] fabric completed" line carries the same operation id
  // and the GPUs the bytes landed on.
  std::string sources;
  uint64_t bytes = 0;
  for (const auto& [pool, slots] : served) {
    if (!sources.empty()) sources += ',';
    sources += pool->id + "@dev" + PeerDevices(pool->parts) + ':' + std::to_string(slots);
  }
  for (const PeerReadRegion& region : result.regions) bytes += region.bytes;
  lock.unlock();
  MORI_UMBP_INFO("[L1Peer] serving operation={} slots={} bytes={} sources={}", request.operation_id,
                 result.available, bytes, sources);
  return result;
}

Status PoolManager::ReleaseRead(const std::string& operation_id,
                                const std::string& expected_incarnation, bool drained) {
  std::lock_guard<std::mutex> lock(mutex_);
  const uint64_t epoch = ReadEpochLocked();
  const uint64_t operation_epoch = OperationEpoch(operation_id);
  if (expected_incarnation != incarnation_ || operation_id.empty() || operation_id.size() > 256 ||
      operation_epoch == 0 || operation_epoch > epoch || !drained) {
    return Status::Error("read release requires matching owner and confirmed drain");
  }
  auto found = read_grants_.find(operation_id);
  if (found == read_grants_.end()) {
    if (operation_epoch < epoch) return {};  // Its Acquire can no longer be accepted.
    // Release may beat a delayed Acquire whose reply was lost. Close the id
    // before acknowledging; it may never acquire pins after this response.
    if (read_grants_.size() >= kPeerReceipts) {
      return Status::Error("native L1 read receipt budget exhausted");
    }
    ReadGrant closed;
    closed.released = true;
    read_grants_.emplace(operation_id, std::move(closed));
    return {};
  }
  ReadGrant& grant = found->second;
  if (grant.released) return {};
  for (const Holder& source : grant.sources) {
    --source.pool->slots[source.slot].pins;
    --source.pool->busy;
  }
  if (operation_epoch < epoch) {
    read_grants_.erase(found);
  } else {
    grant = ReadGrant{};
    grant.released = true;
  }
  idle_.notify_all();
  return {};
}

FetchResult PoolManager::FetchPeers(const std::string& pool_id,
                                    const std::vector<std::string>& keys,
                                    const FetchOptions& options) {
  std::unique_lock<std::mutex> lock(mutex_);
  // Snapshot configuration under the same lock as ConfigurePeers.
  const auto peers = peers_;
  Pool* pool = FindLocked(pool_id);
  PeerHint hint;
  if (pool) {
    if (!options.probe_only) hint = std::move(pool->probe_hint);
    pool->probe_hint = {};
  }
  if (!peer_source_ || peers.empty() || (!options.probe_only && options.dst_slots.empty()) ||
      keys.empty()) {
    lock.unlock();
    return FetchLocal(pool_id, keys, options);
  }
  if (pool == nullptr || !pool->bound || pool->quarantined) {
    FetchResult bad;
    bad.status = Status::Error("native L1 pool is unavailable or quarantined");
    return bad;
  }
  const std::string group = pool->group;
  const std::vector<uint64_t> units = Units(*pool);
  ++pool->busy;  // Protect destination allocation/layout across local work and RPC.
  lock.unlock();
  FetchResult result = FetchLocal(pool_id, keys, options);
  size_t leading = options.probe_only ? result.available : result.slots.size();
  const size_t local_prefix = leading;
  auto finish = [&] {
    std::lock_guard<std::mutex> done(mutex_);
    --pool->busy;
    idle_.notify_all();
  };
  if (!result.status.ok || leading == keys.size()) {
    finish();
    return result;
  }
  const auto micros_since = [](std::chrono::steady_clock::time_point started) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count());
  };
  // Bound each read, not the whole fetch. Finish and release one window before
  // acquiring the next, stopping at the first incomplete or failed window.
  while (leading < keys.size()) {
    const size_t count =
        std::min({kPeerKeys, kPeerRegionBudget / units.size(), keys.size() - leading});
    std::vector<std::string> suffix(keys.begin() + leading, keys.begin() + leading + count);
    if (!ValidPeerShape(suffix, units)) break;
    const auto probe_started = std::chrono::steady_clock::now();
    // Use one peer per window. Resolve and pin again for each window, preserving
    // owner-local timestamp semantics across different hosts.
    std::shared_ptr<PeerApi> chosen;
    PeerProbeResult best;
    // A hint may cover a caller-shortened request, but must never truncate a
    // larger one. Consume it once so a stale hint can retry normal discovery.
    const bool hinted = hint.peer && hint.keys.size() >= count &&
                        std::equal(suffix.begin(), suffix.end(), hint.keys.begin());
    if (hinted) {
      chosen = hint.peer;
      best.incarnation = hint.incarnation;
      best.read_epoch = hint.read_epoch;
      best.available = count;
    } else {
      for (const auto& peer : peers) {
        PeerProbeResult probe = peer->Probe(group, suffix, units, pool->peer_layout);
        if (probe.status.ok && probe.layout == pool->peer_layout && !probe.incarnation.empty() &&
            probe.available <= count && probe.available > best.available) {
          chosen = peer;
          best = std::move(probe);
          if (best.available == count) break;
        }
      }
    }
    const uint64_t probe_micros = hinted ? 0 : micros_since(probe_started);
    hint = {};
    lock.lock();
    // Peer discovery gave up the lock; another fetch may have quarantined
    // this allocation before this call reserves any remote destinations.
    if (pool->quarantined) {
      result.status = Status::Error("native L1 pool was quarantined during peer discovery");
      result.slots.clear();
      result.available = 0;
      --pool->busy;
      idle_.notify_all();
      return result;
    }
    if (!chosen) {
      lock.unlock();
      break;
    }
    if (options.probe_only) {
      if (leading == local_prefix) {
        pool->probe_hint = {{suffix.begin(), suffix.begin() + best.available},
                            chosen,
                            best.incarnation,
                            best.read_epoch};
      }
      result.available += best.available;
      leading += best.available;
      lock.unlock();
      if (best.available < count) break;
      continue;
    }
    size_t reserved = 0;
    for (; reserved < best.available; ++reserved) {
      const uint32_t id = options.dst_slots[leading + reserved];
      if (id >= pool->slots.size() || pool->slots[id].state != SlotState::kHeld ||
          pool->slots[id].content != nullptr || pool->slots[id].writers != 0 ||
          pool->slots[id].pins != 0 || !Fillable(*pool, pool->slots[id]))
        break;
      ++pool->slots[id].writers;
    }
    const std::string operation =
        std::to_string(best.read_epoch) + ":" + incarnation_ + std::to_string(++next_read_);
    lock.unlock();
    if (reserved == 0) break;
    if (!ReserveRelease(operation, chosen, best.incarnation)) {
      lock.lock();
      for (size_t i = 0; i < reserved; ++i) --pool->slots[options.dst_slots[leading + i]].writers;
      lock.unlock();
      break;  // Never Acquire without room to retain its release obligation.
    }
    suffix.resize(reserved);
    PeerReadRequest request{operation, best.incarnation, group, suffix, units, pool->peer_layout};
    const auto acquire_started = std::chrono::steady_clock::now();
    PeerReadResult read = chosen->AcquireRead(request);
    const uint64_t acquire_micros = micros_since(acquire_started);
    std::vector<std::pair<int, void*>> mappings;
    std::vector<std::vector<MemoryApi::Fragment>> fragments(pool->parts.size());
    std::string error;
    bool valid = read.status.ok && read.layout == pool->peer_layout &&
                 read.incarnation == best.incarnation && read.available <= reserved &&
                 read.regions.size() == read.available * units.size();
    // A responding new incarnation rejects before creating a grant. Transport
    // failures have no incarnation and still require the conservative release.
    const bool owner_changed = hinted && !read.status.ok && !read.incarnation.empty() &&
                               read.incarnation != best.incarnation && read.available == 0 &&
                               read.regions.empty() && read.handles.empty();
    uint64_t bytes = 0;
    if (valid) {
      // Descriptor imports are reused within this window only. Mapping a descriptor
      // creates an address view, not a payload allocation/copy or a staging pool.
      struct View {
        void* base = nullptr;
        uint64_t bytes = 0;
      };
      std::map<std::pair<int, uint32_t>, View> views;
      // Build runs per layout region before the backend checks and plans copies.
      // Every original range is still validated; never merge descriptor views.
      for (size_t r = 0; valid && r < units.size(); ++r) {
        const auto [part_index, region_index] = pool->region_order[r];
        const Part& part = pool->parts[part_index];
        const Region& layout = part.layout.regions[region_index];
        auto& batch = fragments[part_index];
        const PeerReadRegion* previous = nullptr;
        uint32_t previous_dst = 0;
        for (size_t k = 0; k < read.available; ++k) {
          const PeerReadRegion& region = read.regions[k * units.size() + r];
          if (region.handle_index >= read.handles.size() || region.bytes != units[r]) {
            valid = false;
            break;
          }
          View& view = views[{part.device, region.handle_index}];
          const std::string& handle = read.handles[region.handle_index];
          // Decode once per descriptor for range checks, not once per region.
          if (view.bytes == 0 && !GetFabricViewBytes(handle, &view.bytes, &error)) {
            valid = false;
            break;
          }
          if (region.offset > view.bytes || region.bytes > view.bytes - region.offset) {
            error = "native L1 pool range exceeds the exported FABRIC view";
            valid = false;
            break;
          }
          if (view.base == nullptr) {
            void* mapped = nullptr;
            if (!api_->Import(part.device, handle, 0, &view.base, &mapped, &error)) {
              valid = false;
              break;
            }
            mappings.emplace_back(part.device, mapped);
          }
          const uint32_t dst = options.dst_slots[leading + k];
          if (previous && previous->handle_index == region.handle_index &&
              previous->offset + previous->bytes == region.offset &&
              uint64_t{previous_dst} + 1 == dst) {
            batch.back().bytes += region.bytes;
          } else {
            batch.push_back(MemoryApi::Fragment{
                static_cast<char*>(part.base) + layout.offset + uint64_t{dst} * layout.unit_bytes,
                static_cast<const char*>(view.base) + region.offset, region.bytes, part.device});
          }
          previous = &region;
          previous_dst = dst;
          bytes += region.bytes;
        }
      }
    }
    // A stale hint can fail without an owner restart (for example, a layout
    // rebind). Retry discovery only after the no-copy cleanup and Release below.
    const bool retry_probe = hinted && (owner_changed || !valid || read.available < reserved);
    const auto started = std::chrono::steady_clock::now();
    CopyOutcome outcome{false, true, "remote read unavailable: " + error};
    if (valid && !retry_probe) {
      outcome = {true, true, {}};
      for (size_t p = 0; p < fragments.size(); ++p) {
        if (fragments[p].empty()) continue;
        const auto part = TryCopyBatch(*api_, pool->parts[p].device, fragments[p]);
        outcome.ok = outcome.ok && part.ok;
        outcome.drained = outcome.drained && part.drained;
        if (!part.ok) outcome.error += part.error + "; ";
        if (!part.drained) break;
      }
    }
    const auto micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - started)
                                                  .count());
    Status unmapped;
    if (outcome.drained) {
      for (const auto& [device, mapped] : mappings) {
        unmapped = TryUnimport(*api_, device, mapped);
        if (!unmapped.ok) break;
      }
    }
    if (!outcome.drained || !unmapped.ok) {
      lock.lock();
      pool->quarantined = true;
      result.status = Status::Error("FABRIC copy or cleanup completion unknown: " +
                                    (outcome.drained ? unmapped.error : outcome.error));
      result.completion_unknown = true;
      result.slots.clear();
      // Keep the remote source pin, mappings, destination writers and busy guard.
      // No fallback or recomputation into these destinations is permitted.
      idle_.notify_all();
      return result;
    }
    // Even a lost Acquire reply can have pinned an owner slot. No submission or
    // confirmed drain makes a release safe; owner tombstones fence delayed RPCs.
    const auto release_started = std::chrono::steady_clock::now();
    PeerReleaseResult release =
        owner_changed ? PeerReleaseResult{} : ReleaseDrained(*chosen, operation, best.incarnation);
    const uint64_t release_micros = micros_since(release_started);
    FinishRelease(operation, release);
    if (!release.status.ok) {
      MORI_UMBP_WARN(
          "[L1Peer] release unconfirmed operation={} owner={} error={}; source stays pinned",
          operation, best.incarnation, release.status.error);
    }
    lock.lock();
    for (size_t i = 0; i < reserved; ++i) --pool->slots[options.dst_slots[leading + i]].writers;
    if (outcome.ok) {
      for (size_t i = 0; i < read.available; ++i)
        result.slots.push_back(options.dst_slots[leading + i]);
      result.copied_slots += read.available;
      result.copied_bytes += bytes;
      result.copy_micros += micros;
      pool->fetched_in_slots += read.available;
      pool->fetched_in_bytes += bytes;
      pool->copy_micros += micros;
      // The owner logs "[L1Peer] serving" with the same operation id, naming the
      // pools and GPUs the bytes came from; this line names where they landed.
      MORI_UMBP_INFO(
          "[L1Peer] fabric completed pool={} owner={} operation={} slots={} bytes={} dst_dev={} "
          "source_handles={} probe_us={} acquire_us={} copy_us={} release_us={}",
          pool_id, best.incarnation, operation, read.available, bytes, PeerDevices(pool->parts),
          read.handles.size(), probe_micros, acquire_micros, micros, release_micros);
    }
    lock.unlock();
    if (retry_probe && release.status.ok)
      continue;  // No copy was submitted; writers and grant are gone.
    // An unconfirmed release may retain the entire grant on the owner. Do not
    // acquire another window; the confirmed copy is still a usable prefix.
    if (!release.status.ok || !outcome.ok || read.available < count) break;
    leading += read.available;
  }
  finish();
  return result;
}

}  // namespace mori::umbp::l1
