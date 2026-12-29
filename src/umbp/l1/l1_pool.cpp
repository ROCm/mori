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
#include <numeric>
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
// Keys one Probe or AcquireRead may name. The owner looks them up, and pins
// them, in one go under its lock, and the pins stay until the copy has landed.
constexpr size_t kPeerReadKeys = 1024;
constexpr size_t kPeerRegions = 4096;
// One Holds call, and what a peer that does not say what it takes is asked for
// in one call (`PeerProbeResult::max_keys`): so many keys, and keys * regions.
constexpr size_t kPeerKeys = 128;
constexpr size_t kPeerRegionBudget = 8192;
// Bound concurrent receipts, not the lifetime number of reads. Admission epochs
// fence late Acquire calls before released tombstones are reclaimed.
constexpr size_t kPeerReceipts = 65536;
constexpr size_t kPendingReleases = 1024;
constexpr auto kReadEpochDuration = std::chrono::seconds(60);
// Peer last copy: how long a peer whose Holds call failed is not asked again.
constexpr auto kPeerHoldsRetry = std::chrono::seconds(30);
// The L1 master: events that may wait for it before the session is given up
// (a server that cannot hand them over starts again from what it holds),
// slots one batch looks at while a new session says what the pools hold, and
// keys one Locate asks about: a prompt of a million tokens in blocks of 128. A
// longer read asks again, so this decides how many questions it takes and not
// what it finds.
constexpr size_t kMasterOutboxMax = size_t{1} << 22;
constexpr size_t kMasterWalkSlots = size_t{1} << 16;
constexpr size_t kMasterLocateKeys = 8192;
// Bytes of keys one batch for the master carries at most, whatever the number
// of keys asked for: a batch is one message.
constexpr size_t kMasterBatchBytes = size_t{2} << 20;
// How long after the master's last answer a grant is still believed: its
// client says the master is gone after as long, and an eviction does not
// depend on the client having noticed.
constexpr auto kMasterTrust = std::chrono::seconds(2);
// How long the writer ahead passes over a key this server took back when a
// store copy went here, waiting for the master's notice of that drop to ask
// again: twice the default interval of a node's heartbeat, which is what
// tells the master. Without a notice by then (another node still has the
// block; a master whose index reports no drops) it is written as any other.
constexpr uint32_t kMasterDropNoticeMs = 10000;
// And how long after that notice it asks. The other servers that hold the
// block were told at the same moment, and the master leaves a key to nobody
// on the account of a server that has not called since it was told: asked at
// once, the answer would as a rule be "write it yourself". A few calls' time.
constexpr uint32_t kMasterReaskMs = 200;
// Slots one eviction passes over, at most, for a store drop that has not been
// told of yet (`TakeFreeLocked`): the pool's lock is held meanwhile.
constexpr size_t kMaxPassedOver = 64;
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
size_t PeerWindow(const std::vector<uint64_t>& units) {
  return units.empty() ? 0 : std::min(kPeerKeys, kPeerRegionBudget / units.size());
}
bool ValidPeerShape(const std::vector<std::string>& keys, const std::vector<uint64_t>& units,
                    size_t max_keys) {
  return keys.size() <= max_keys && !units.empty() && units.size() <= kPeerRegions &&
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
  options.ahead_writers = std::min<uint32_t>(
      16, std::max<uint32_t>(1, EnvCount("UMBP_L1_DRAM_AHEAD_WRITERS", options.ahead_writers)));
  options.release_held = EnvCount("UMBP_L1_STORE_EVICT_HELD", 1) != 0;
  options.remove_on_load = EnvCount("UMBP_L1_DRAM_LOAD_REMOVE", 0) != 0;
  options.remove_delay_ms = EnvCount("UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS", options.remove_delay_ms);
  options.peer_last_copy = EnvCount("UMBP_L1_PEER_LAST_COPY", 0) != 0;
  // Bounds what a peer that died costs: a value that does not parse is
  // refused with a warning, not read as a very long time.
  options.peer_last_copy_ttl_ms =
      GetEnvUint32("UMBP_L1_PEER_LAST_COPY_TTL_MS", options.peer_last_copy_ttl_ms);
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
  store_pressure_ = false;
  store_options_.threads = std::max<uint32_t>(1, options.threads);
  if (!store_on_) return;
  stopping_ = false;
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
  if ((store_options_.ahead > 0 || WriteAtPublishLocked()) && store_workers_.empty()) {
    stopping_ = false;
    for (uint32_t i = 0; i < std::max<uint32_t>(1, store_options_.ahead_writers); ++i) {
      store_workers_.emplace_back(&PoolManager::StoreWorker, this);
    }
    if (store_workers_.size() > 1) {
      MORI_UMBP_INFO("[L1Pool] {} writers ahead side by side (UMBP_L1_DRAM_AHEAD_WRITERS)",
                     store_workers_.size());
    }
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
  }
  store_wake_.notify_all();
  remove_wake_.notify_all();
  reservation_wake_.notify_all();
  for (std::thread& worker : store_workers_) worker.join();
  store_workers_.clear();
  if (reservation_worker_.joinable()) reservation_worker_.join();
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
  if (s.content == nullptr) return true;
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
  call.space = SpaceName(pool->space_prefix, call.generation);
  call.threads = store_options_.threads;
  return call;
}

bool PoolManager::LastCopyLocked(const Slot& slot) const {
  if (slot.content == nullptr) return false;
  const Holders& holders = slot.content->second;
  if (!peer_source_ || holders.size() <= 1) return true;
  // A copy that is still being written may never be finished: it does not
  // stand in for one that can be read.
  bool readable = false;
  for (const Holder& holder : holders) {
    const Slot& copy = holder.pool->slots[holder.slot];
    if (!Readable(*holder.pool, copy)) continue;
    if (&copy != &slot) return false;
    readable = true;
  }
  return readable;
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
  return BackedLocked(pool) && LastCopyLocked(slot) && !slot.content->second.stored &&
         !slot.content->second.writing;
}

uint64_t PoolManager::SlotBytes(const Pool& pool) {
  uint64_t bytes = 0;
  for (const Part& part : pool.parts) {
    for (const Region& region : part.layout.regions) bytes += region.unit_bytes;
  }
  return bytes;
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
                                           std::vector<BackingStore::Block> blocks, bool write) {
  const size_t count = blocks.size();
  const auto one_call = [&](const std::vector<BackingStore::Block>& part) {
    try {
      std::vector<bool> done =
          write ? call.store->Write(call.space, part) : call.store->Read(call.space, part);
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
  if (call.store != nullptr) {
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
  const uint64_t before = pool->written_back_slots + pool->written_ahead_slots;
  (ahead ? pool->written_ahead_slots : pool->written_back_slots) += written;
  pool->offered_slots += slots.size();
  if (!ahead) pool->lost_slots += slots.size() - written;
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
      // Nor while the master is still to tell of a drop here: the store may
      // have been asked after it, and the index have said "already there".
      if (stored[i] && current && kept && DutyLocked(entry->second) != Duty::kDropped) {
        MarkStoredLocked(&entry->second);
      }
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
  // So does the L1 master.
  if (master_state_ != MasterState::kOff) {
    peer += " master_asked=" + std::to_string(pool->master_asked_keys) +
            " left_to_peer=" + std::to_string(pool->left_to_peer_slots) +
            " left_to_peer_evictions=" + std::to_string(pool->left_to_peer_evictions) +
            " taken_back=" + std::to_string(pool->taken_back_slots);
    if (master_unshared_ != 0) peer += " unshared=" + std::to_string(master_unshared_);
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

void PoolManager::MarkStoredLocked(Holders* holders) {
  // Not a key a store is about to drop, whatever it has just answered.
  if (holders->stored || holders->dropping || holders->drop_told) return;
  for (const Holder& holder : *holders) --holder.pool->unstored;
  holders->stored = true;
}

void PoolManager::ClearStoredLocked(Holders* holders) {
  if (!holders->stored) return;
  for (const Holder& holder : *holders) ++holder.pool->unstored;
  holders->stored = false;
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
    // The L1 master, likewise: another server that holds the block may
    // count on the copy that is going, and hears of it later than this one.
    DroppedHereLocked(&holders);
  }
}

void PoolManager::StoreDropped(const std::string& space, const std::vector<std::string>& keys,
                               const std::vector<bool>& gone) {
  StoreDroppedAt(/*here=*/true, space, keys, gone);
}

void PoolManager::StoreDroppedAt(bool here, const std::string& space,
                                 const std::vector<std::string>& keys,
                                 const std::vector<bool>& gone) {
  bool unstored = false;
  if (!here) {
    // Told by the master: no node has the key any more. The mark goes, and a
    // write or a load in flight does not set it. Nothing else: the drops this
    // node's own store has announced are its to report (`dropping`), its
    // counters are of its own drops, and the server the key may have been
    // left to was told with this one.
    std::lock_guard<std::mutex> lock(mutex_);
    for (const std::string& key : keys) NoteStoreDropLocked(space, &key);
    Group* group = GroupOfSpaceLocked(space);
    if (group == nullptr) return;
    for (const std::string& key : keys) {
      const auto entry = group->content.find(key);
      if (entry == group->content.end()) continue;
      Holders& holders = entry->second;
      // A drop of this node's own that is still to be reported may have seen
      // the copy before it went: its "kept" is not to be believed.
      if (holders.dropping != 0) holders.drop_gone = true;
      if (holders.stored) {
        ClearStoredLocked(&holders);
        unstored = true;
      }
    }
    if (unstored) store_wake_.notify_one();
    return;
  }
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
      if (dropped) {
        ++group->store_dropped_keys;
        // Room is short. Not so when only a copy went: the one a read brought
        // up from the store's SSD, say.
        NoteStorePressureLocked();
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
      // The L1 master: as in StoreWillDrop.
      DroppedHereLocked(&holders);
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
    // The L1 master: so is whatever a server a key was left to had stored
    // here. Every grant is given up, and a new session asks again.
    MasterLostLocked();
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
    // A copy still being written, which may never be finished, does not
    // replace the store's.
    if (s.content == nullptr || s.pins != 0 || !Readable(*pool, s)) continue;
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

bool PoolManager::NamesHeldKeys() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return store_options_.release_held;
}

// Prefer recently used keys because their L1 copies are likely to survive longest.
// The pools take turns, a slice each, with the lock given up after every
// slice and left alone for several times as long as the slice took: every
// call of every engine needs it. One call looks at no more than
// `release_call_slices_` slices, a store that wants more asks again; only a
// call that has found nothing yet goes on, up to eight times as far, since a
// store answered with nothing evicts in its own order meanwhile.
std::vector<PoolManager::StoreKeys> PoolManager::ReleaseToStore(uint64_t bytes, size_t max_keys,
                                                                StoreMedium medium) {
  std::vector<StoreKeys> out;
  std::unique_lock<std::mutex> lock(mutex_);
  if (!store_on_ || !store_options_.release_held || bytes == 0 || max_keys == 0) return out;
  NoteStorePressureLocked();
  uint64_t wanted_bytes = bytes;
  size_t wanted_keys = max_keys;
  const bool answered = AskDuplicatesLocked(lock, medium, &wanted_bytes, &wanted_keys, &out);
  if (!store_on_ || (answered && medium == StoreMedium::kSsd)) return out;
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
      const uint64_t slot_bytes = SlotBytes(*pool);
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
    return s.content != nullptr && (s.state == SlotState::kHeld || s.state == SlotState::kCached) &&
           OfferableLocked(s.content->second);
  };
  // Not before the L1 master knows that the block is held here: a drop of what
  // is written before would be told to nobody.
  const auto known = [&](const Pool& pool, uint32_t slot) {
    return !SessionLocked() || !MasterNamesLocked(pool.content_group) ||
           HeardLocked(pool.slots[slot].content->second);
  };
  for (Pool* pool : PoolsAfter(pools_, fresh_last_serial_)) {
    if (!pool->bound || !BackedLocked(pool)) {
      pool->fresh.clear();
      pool->ready.clear();
      continue;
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
      if (Readable(*pool, pool->slots[slot]) && known(*pool, slot)) {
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
  const auto started = std::chrono::steady_clock::now();
  if (started < ahead_not_before_) {
    round.sweep_done = false;
    return round;
  }
  // Peer last copy: a slot a peer was found to hold is passed over until that
  // answer is half as old as an eviction would still believe, then asked
  // about again, so the answer an eviction finds is rarely too old.
  // With the L1 master the peers are not asked: the master answers for all
  // of them, and without a session every last copy is written here.
  const bool ask_peers = PeerLastCopyLocked() && master_state_ == MasterState::kOff;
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
    } else if (pass.cursor != kNoSlot) {
      // The slot the walk stopped at was taken meanwhile: this pool's walk
      // ends here, and the next sweep starts it again.
      const Slot& at = pool->slots[pass.cursor];
      if (at.state != SlotState::kCached || at.kept == pass.in_lru) {
        pass.active = false;
        continue;
      }
    }
    // The L1 master: a last copy is asked about before it is written. The
    // question rides in the next batch for the master; the slot is passed
    // over until the answer is in, and for good if the key was left to
    // another server.
    const bool ask_master = MasterAsksLocked(pool);
    const uint32_t master_ms = master_state_ == MasterState::kOff ? 0 : MasterMillisLocked();
    std::vector<StoreSlot> slots;
    size_t walked = 0;
    while (walked < kAheadSlice && slots.size() < kAheadBatch) {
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
      if (!LastCopyLocked(s)) continue;
      if (pass.budget == 0) {
        pass.active = false;
        break;
      }
      --pass.budget;
      if (s.pins != 0 || s.writers != 0 || !Readable(*pool, s)) continue;
      if (!OfferableLocked(s.content->second)) {
        // Stored already: nothing to write. The master is asked all the same,
        // once: it hears that the copy goes soon, and does not name the block
        // to a store on its account any more (`MasterApi::Duplicates`).
        Holders& stored = s.content->second;
        if (ask_master && stored.stored && !stored.writing && stored.dropping == 0 &&
            DutyLocked(stored) == Duty::kUnasked) {
          AskMasterLocked(pool, s.content->first, &stored);
        }
        continue;
      }
      if (ask_peers && s.peer_held && peer_now - s.peer_held_at < peer_fresh) continue;
      // A store copy went here: not written before the master has told of that
      // drop, session or none, or a node's heartbeat has had its time. Until
      // then the index may have the copy, and answers "already there".
      Holders& holders = s.content->second;
      Duty duty = DutyLocked(holders);
      if (duty == Duty::kDropped && master_ms - holders.ask < kMasterDropNoticeMs) continue;
      if (ask_master) {
        if (duty == Duty::kLeft || duty == Duty::kAsking) continue;
        // Once the master has told of the drop the key is asked about again, a
        // moment later. If it never does, the block is written as this
        // server's own: but not before the master knows that it is held here,
        // or a drop of what is written now would be told to nobody.
        if (duty == Duty::kDropped && !HeardLocked(holders)) continue;
        holders.drop_told = false;  // over, never carried out, or of an earlier session
        if (duty == Duty::kTold) {
          if (master_ms - holders.ask < kMasterReaskMs) continue;
          duty = Duty::kUnasked;
        }
        if (duty == Duty::kUnasked && AskMasterLocked(pool, s.content->first, &holders)) continue;
      }
      if (duty == Duty::kDropped) {
        SetDutyLocked(&holders, Duty::kMine);
        holders.drop_told = false;
      }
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
      round.written = WritePinnedLocked(lock, pool, slots);
    } else {
      ahead_not_before_ = std::chrono::steady_clock::now() + kAheadRest * walked_for;
    }
    return round;
  }
  // Every pool has been walked to its end: the next call starts over.
  ++ahead_sweep_;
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
  const size_t window = PeerWindow(units);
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
      if (keys.empty() || !ValidPeerShape(keys, units, window)) continue;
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
      // The newest copy that has landed. One its owner is still writing (it
      // computes the block anew) does not stand in for the store's: it may
      // never be finished.
      const Holder* holder = nullptr;
      if (entry != group->content.end()) {
        for (size_t i = entry->second.size(); i > 0 && holder == nullptr; --i) {
          const Holder& h = entry->second[i - 1];
          if (Readable(*h.pool, h.pool->slots[h.slot])) holder = &h;
        }
      }
      // No copy that can be read: not published yet (an engine publishes what
      // it loaded a moment later), still being written, or evicted already --
      // then the store's copy is the only one. Tried again, and left alone if
      // there is still none.
      if (holder == nullptr) {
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
      ++holder->pool->slots[holder->slot].pins;
      ++holder->pool->busy;
      pinned.push_back(Pinned{holder->pool, holder->slot, item.tries});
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
          // The L1 master: another server that holds the block may have had
          // its own write answered with the copy just freed.
          if (entry != group->content.end()) DroppedHereLocked(&entry->second);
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

// ------------------------------ the L1 master ----------------------------- //

void PoolManager::SetMaster(std::shared_ptr<MasterApi> master) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!pools_.empty()) throw std::logic_error("set the L1 master before attaching pools");
  master_ = std::move(master);
  master_state_ = master_ == nullptr ? MasterState::kOff : MasterState::kDown;
  master_outbox_.clear();
  if (master_ == nullptr) return;
  MORI_UMBP_INFO(
      "[L1Pool] L1 master: a last copy the master leaves to another server that holds the key is "
      "neither written ahead nor at its eviction; without an answer from the master every last "
      "copy is written here");
  if (store_on_ &&
      (store_options_.ahead <= 0 || peers_.empty() || !store_options_.write_at_eviction)) {
    MORI_UMBP_WARN(
        "[L1Pool] L1 master: nothing is ever left to another server from here. The master is "
        "asked by the writer ahead (UMBP_L1_DRAM_AHEAD={}), leaves a key only on the account of "
        "a peer this server reads from (UMBP_L1_PEERS: {}), and is asked only by a server that "
        "writes at eviction (UMBP_L1_DRAM_WRITE_AT_EVICTION={}). What this server holds is still "
        "told to the master",
        store_options_.ahead, peers_.size(), store_options_.write_at_eviction ? 1 : 0);
  }
}

bool PoolManager::MasterAsksLocked(const Pool* pool) const {
  // Only what another server could be reading from here and writing itself:
  // pools that are fetch sources, and a group the master can name. And only a
  // server that can do without writing: one that writes at eviction (the
  // slots asked about are passed over by the writer ahead until the answer is
  // in, and an eviction in that time is then the only write). So also one
  // that reads from no peer, or is alone in the key space of a Clear, and is
  // never left a key: its question tells the master that the copy is among
  // the next to go, and that the block's copy in a store is not one too many.
  return master_state_ == MasterState::kReady && peer_source_ && store_options_.write_at_eviction &&
         MasterNamesLocked(pool->content_group);
}

bool PoolManager::AskMasterLocked(Pool* pool, const std::string& key, Holders* holders) {
  if (master_outbox_.size() >= kMasterOutboxMax) return false;
  if (!SaidLocked(*holders)) {  // landed since the last batch for the master
    MasterNoteLocked(MasterEvents::Kind::kHold, pool, key);
    holders->said_session = static_cast<uint32_t>(master_session_);
    holders->said_event = master_events_;
  }
  SetDutyLocked(holders, Duty::kAsking);
  holders->ask = ++master_asks_;
  ++master_events_;
  master_outbox_.push_back(
      MasterEvent{MasterEvents::Kind::kAsk, pool->content_group, key, holders->ask});
  ++pool->master_asked_keys;
  return true;
}

bool PoolManager::MasterTakesKeysLocked() const {
  // What `Holds` promised a peer: a block left here is written when its last
  // copy goes, and can be read from here until then.
  if (!store_on_ || !store_options_.write_at_eviction || !peer_source_) return false;
  return std::all_of(pools_.begin(), pools_.end(), [this](const auto& entry) {
    const Pool& pool = *entry.second;
    // A pool on its way out holds nothing any more: its keys were dropped
    // before its memory is taken apart.
    if (!pool.bound || pool.unmapping) return true;
    return BackedLocked(&pool) &&
           std::all_of(pool.parts.begin(), pool.parts.end(),
                       [](const Part& part) { return part.external_kind == "hip_fabric"; });
  });
}

bool PoolManager::LeftLocked(const Holders& holders) const {
  return DutyLocked(holders) == Duty::kLeft && now_() - master_heard_at_ <= kMasterTrust;
}

bool PoolManager::TakeBackLocked(Holders* holders) {
  if (master_state_ < MasterState::kSyncing) return false;
  const Duty duty = DutyLocked(*holders);
  // This server's already. A store drop here the master is still to tell of
  // keeps its wait: until then the index may have the copy that went, and a
  // write would be answered "already there".
  if (duty == Duty::kMine || duty == Duty::kDropped || duty == Duty::kTold) return false;
  // Of an earlier copy, gone since. This one the master has not heard of yet:
  // it is asked about like any other, and not written before that, or a drop
  // of what is written would be told to nobody.
  if (duty != Duty::kLeft && !HeardLocked(*holders)) return false;
  SetDutyLocked(holders, holders->drop_told ? Duty::kDropped : Duty::kMine);
  if (holders->drop_told) holders->ask = MasterMillisLocked();
  if (duty == Duty::kLeft && !holders->empty()) {
    ++(*holders)[holders->size() - 1].pool->taken_back_slots;
  }
  // Not asked yet: the writer ahead was not passing it over.
  return duty != Duty::kUnasked;
}

void PoolManager::UsedAgainLocked(Pool* pool, uint32_t slot) {
  const Slot& s = pool->slots[slot];
  if (s.content == nullptr || !SaidLocked(s.content->second)) return;
  Holders& holders = s.content->second;
  const Duty duty = DutyLocked(holders);
  if (duty == Duty::kUnasked) return;  // the master has it as in use
  // A store drop here the master is still to tell of keeps its wait. An
  // answer on its way is to a question that no longer stands: the master gets
  // the two in this order.
  if (duty != Duty::kDropped && duty != Duty::kTold) SetDutyLocked(&holders, Duty::kUnasked);
  MasterNoteLocked(MasterEvents::Kind::kHold, pool, s.content->first);
}

bool PoolManager::AskDuplicatesLocked(std::unique_lock<std::mutex>& lock, StoreMedium medium,
                                      uint64_t* wanted_bytes, size_t* wanted_keys,
                                      std::vector<StoreKeys>* out) {
  if (master_state_ != MasterState::kReady) return false;
  // What a key of each key space weighs, as the pools here cut their slots.
  std::unordered_map<std::string, uint64_t> weights;
  uint64_t heaviest = 0;
  for (const auto& entry : pools_) {
    const Pool& pool = *entry.second;
    if (!pool.bound || !BackedLocked(&pool) || pool.content_group == nullptr) continue;
    const uint64_t slot_bytes = SlotBytes(pool);
    if (slot_bytes == 0) continue;
    weights[StoreCallLocked(&pool).space] = slot_bytes;
    heaviest = std::max(heaviest, slot_bytes);
  }
  if (heaviest == 0) return false;
  // No more than the store will drop: whoever holds a block that is named is
  // told that it goes. Where slots differ in size what is still wanting is
  // the store's to ask for again.
  const uint64_t need = std::min<uint64_t>((*wanted_bytes + heaviest - 1) / heaviest, *wanted_keys);
  const auto master = master_;
  lock.unlock();
  std::vector<MasterReply::Keys> named;
  const bool answered = master->Duplicates(static_cast<size_t>(need), medium, &named);
  lock.lock();
  if (!answered) return false;
  const uint64_t before = master_duplicates_;
  for (MasterReply::Keys& run : named) {
    if (run.keys.empty()) continue;
    // Of a key space no pool here writes under the size is the store's to say.
    const auto weight = weights.find(run.space);
    const uint64_t key_bytes = weight == weights.end() ? 0 : weight->second;
    *wanted_bytes -= std::min<uint64_t>(*wanted_bytes,
                                        run.keys.size() * (key_bytes == 0 ? heaviest : key_bytes));
    *wanted_keys -= std::min(*wanted_keys, run.keys.size());
    master_duplicates_ += run.keys.size();
    out->push_back(StoreKeys{std::move(run.space), key_bytes, std::move(run.keys)});
  }
  if (master_duplicates_ / kStoreLogEvery != before / kStoreLogEvery) {
    MORI_UMBP_INFO(
        "[L1Pool] L1 master: {} blocks of this node's store named to go first, a pool of some "
        "server holding each",
        master_duplicates_);
  }
  return true;
}

void PoolManager::DroppedHereLocked(Holders* holders) {
  // Also while there is no session: the next one would otherwise ask about
  // the key at once, before the master has heard of this drop.
  if (master_state_ == MasterState::kOff) return;
  // Whatever it was: left, being asked about, this server's, or not asked
  // yet. Asked now, the master would leave the key to a server whose own mark
  // is as stale as the copy that went. The master hears of the drop with the
  // node's next heartbeat and then tells every server that holds the block,
  // this one included: from that notice on it can be asked again.
  if (DutyLocked(*holders) == Duty::kLeft && !holders->empty()) {
    ++(*holders)[holders->size() - 1].pool->taken_back_slots;
  }
  SetDutyLocked(holders, Duty::kDropped);
  holders->ask = MasterMillisLocked();
}

void PoolManager::MasterNoteLocked(MasterEvents::Kind kind, const Pool* pool,
                                   const std::string& key) {
  if (master_state_ < MasterState::kSyncing || !MasterNamesLocked(pool->content_group)) return;
  if (master_outbox_.size() >= kMasterOutboxMax) {
    MORI_UMBP_WARN(
        "[L1Pool] L1 master: {} events are waiting for the master; the session is given up and "
        "the next one starts from what the pools hold",
        master_outbox_.size());
    MasterLostLocked();
    return;
  }
  ++master_events_;
  master_outbox_.push_back(MasterEvent{kind, pool->content_group, key, 0});
}

void PoolManager::SayHeldLocked(Pool* pool, uint32_t slot) {
  if (master_state_ < MasterState::kSyncing || !MasterNamesLocked(pool->content_group)) return;
  const Slot& s = pool->slots[slot];
  if (!Readable(*pool, s)) {
    SayOnceLandedLocked(pool, slot);
    return;
  }
  Holders& holders = s.content->second;
  if (SaidLocked(holders)) return;
  holders.said_session = static_cast<uint32_t>(master_session_);
  MasterNoteLocked(MasterEvents::Kind::kHold, pool, s.content->first);
  holders.said_event = master_events_;
}

void PoolManager::SayOnceLandedLocked(Pool* pool, uint32_t slot) {
  const uint64_t stamp = pool->slots[slot].written;
  if (stamp <= pool->committed) return;  // (a quarantined pool: never)
  // No more than this for an owner that never says how far it has got. What is
  // forgotten here is said with the question about it, if one is asked.
  if (pool->unsaid.size() >= 2 * size_t{pool->num_slots}) pool->unsaid.pop_front();
  pool->unsaid.emplace_back(slot, stamp);
}

bool PoolManager::SayLandedLocked(size_t max_slots) {
  for (auto& entry : pools_) {
    Pool* pool = entry.second.get();
    while (!pool->unsaid.empty()) {
      const auto [slot, stamp] = pool->unsaid.front();
      // Slots land in the order they were published.
      if (stamp > pool->committed) break;
      if (max_slots-- == 0) return false;
      pool->unsaid.pop_front();
      const Slot& s = pool->slots[slot];
      // Evicted since, or published again: that has a place of its own.
      if (s.content != nullptr && s.written == stamp) SayHeldLocked(pool, slot);
      if (master_state_ < MasterState::kSyncing) return true;  // no room: the session is over
    }
  }
  return true;
}

void PoolManager::SayGoneLocked(const Pool* pool, const std::string& key, Holders* holders) {
  if (!SaidLocked(*holders)) return;
  for (const Holder& holder : *holders) {
    if (Readable(*holder.pool, holder.pool->slots[holder.slot])) return;
  }
  holders->said_session = 0;
  // What is left of it here is said anew once it has landed, and asked about
  // then. A store drop the master is still to tell of keeps its wait.
  const Duty duty = DutyLocked(*holders);
  if (duty != Duty::kDropped && duty != Duty::kTold) SetDutyLocked(holders, Duty::kUnasked);
  MasterNoteLocked(MasterEvents::Kind::kDrop, pool, key);
}

void PoolManager::MasterLostLocked() {
  if (master_state_ == MasterState::kOff || master_state_ == MasterState::kDown) return;
  // Without a session every key's duty reads as unasked (`DutyLocked`): this
  // server writes its last copies. What was queued for the session goes with
  // it; the next one starts from what the pools hold. A DROP that goes with it
  // costs nobody time: the call that would have carried it starts the new
  // session, and the master takes this server out of every entry first.
  master_state_ = MasterState::kDown;
  master_outbox_.clear();
  master_taken_ = master_events_;
  for (auto& entry : pools_) entry.second->unsaid.clear();
  store_wake_.notify_one();
}

void PoolManager::MasterLost() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (master_state_ > MasterState::kDown) {
    MORI_UMBP_WARN(
        "[L1Pool] L1 master: no session with the master; every last copy is written here until "
        "there is one again");
  }
  MasterLostLocked();
}

void PoolManager::NameGroupLocked(Group* group) {
  std::string prefix;
  bool mixed = false;
  for (const auto& entry : pools_) {
    const Pool& pool = *entry.second;
    if (!pool.bound || pool.content_group != group) continue;
    if (prefix.empty()) {
      prefix = pool.space_prefix;
    } else if (prefix != pool.space_prefix) {
      mixed = true;
    }
  }
  if (prefix.empty() || (prefix == group->space_prefix && mixed == group->mixed_cut)) return;
  const bool had_name = !group->space_prefix.empty();
  group->space_prefix = std::move(prefix);
  group->mixed_cut = mixed;
  if (master_state_ == MasterState::kOff) return;
  if (mixed) {
    MORI_UMBP_WARN(
        "[L1Pool] L1 master: the pools of a group are cut in more than one way, so its keys have "
        "no one name: the group is left out of the master's directory and every last copy of it "
        "is written here");
  }
  // What the master was told of this group was under another name, or was
  // not told at all: a new session says what the pools hold.
  if (had_name) MasterLostLocked();
}

MasterEvents PoolManager::TakeMasterEvents(size_t max_keys) {
  MasterEvents out;
  std::lock_guard<std::mutex> lock(mutex_);
  if (master_state_ == MasterState::kOff) return out;
  // Whether keys can be left to this server is what the session said of it:
  // a change is said with a new one.
  const bool takes_keys = MasterTakesKeysLocked();
  if (master_state_ != MasterState::kDown && takes_keys != master_takes_keys_) MasterLostLocked();
  if (master_state_ == MasterState::kDown) {
    ++master_session_;
    master_state_ = MasterState::kSyncing;
    master_takes_keys_ = takes_keys;
    master_forget_pending_ = true;
    master_outbox_.clear();
    master_walk_serial_ = 0;
    master_walk_slot_ = 0;
    out.restart = true;
    MORI_UMBP_INFO(
        "[L1Pool] L1 master: a new session ({}); keys {} be left to this server (it writes its "
        "last copies at their eviction and its pools can be read: {})",
        master_session_, takes_keys ? "can" : "cannot", takes_keys ? "yes" : "no");
  }
  out.session = master_session_;
  out.takes_keys = master_takes_keys_;
  size_t taken = 0;
  size_t bytes = 0;
  const Group* run_group = nullptr;
  const auto add = [&](MasterEvents::Kind kind, const Group* group, std::string key,
                       uint32_t ask = 0) {
    if (out.runs.empty() || out.runs.back().kind != kind || run_group != group) {
      out.runs.push_back(MasterEvents::Run{kind, MasterSpaceLocked(*group), {}, {}});
      run_group = group;
    }
    bytes += key.size() + 8;
    out.runs.back().keys.push_back(std::move(key));
    if (kind == MasterEvents::Kind::kAsk) out.runs.back().asks.push_back(ask);
    // A full batch by bytes is a full batch.
    taken = bytes >= kMasterBatchBytes ? max_keys : taken + 1;
  };
  const bool all_said = SayLandedLocked(max_keys);
  while (!master_outbox_.empty() && taken < max_keys) {
    MasterEvent& event = master_outbox_.front();
    add(event.kind, event.group, std::move(event.key), event.ask);
    master_outbox_.pop_front();
    ++master_taken_;
  }
  if (master_state_ == MasterState::kSyncing && taken < max_keys) {
    // What the pools hold, a slice of slots per batch, behind the events of
    // the meantime: the master applies a batch in order, so a key that came
    // and went while its slot was not yet reached is not said to be held. One
    // whose content has not landed yet is said when it has.
    std::vector<Pool*> order;
    order.reserve(pools_.size());
    for (auto& entry : pools_) order.push_back(entry.second.get());
    std::sort(order.begin(), order.end(),
              [](const Pool* a, const Pool* b) { return a->serial < b->serial; });
    size_t looked = 0;
    bool done = true;
    for (Pool* pool : order) {
      if (pool->serial < master_walk_serial_) continue;
      if (pool->serial > master_walk_serial_) {
        master_walk_serial_ = pool->serial;
        master_walk_slot_ = 0;
      }
      if (pool->bound && MasterNamesLocked(pool->content_group)) {
        for (; master_walk_slot_ < pool->slots.size(); ++master_walk_slot_) {
          if (taken >= max_keys || looked >= kMasterWalkSlots) {
            done = false;
            break;
          }
          ++looked;
          const Slot& slot = pool->slots[master_walk_slot_];
          if (slot.content == nullptr || SaidLocked(slot.content->second)) continue;
          if (Readable(*pool, slot)) {
            slot.content->second.said_session = static_cast<uint32_t>(master_session_);
            slot.content->second.said_event = master_taken_;
            add(MasterEvents::Kind::kHold, pool->content_group, slot.content->first);
          } else {
            SayOnceLandedLocked(pool, master_walk_slot_);
          }
        }
        if (!done) break;
      }
      master_walk_serial_ = pool->serial + 1;
      master_walk_slot_ = 0;
    }
    if (done) master_state_ = MasterState::kReady;
  }
  out.taken = master_taken_;
  out.complete = master_state_ == MasterState::kReady;
  // A group this server does not name to the master (pools cut in more than
  // one way): what it holds of that group is not known there, so the master
  // does not answer for this server when a fetch asks where a block is.
  out.unnamed = std::any_of(groups_.begin(), groups_.end(),
                            [](const auto& entry) { return entry.second.mixed_cut; });
  out.more = !all_said || !master_outbox_.empty() || master_state_ == MasterState::kSyncing;
  return out;
}

void PoolManager::ApplyMasterReply(const MasterEvents& sent, const MasterReply& reply) {
  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (master_state_ == MasterState::kOff) return;
    // Grants are of the session they were asked in: a Clear, or a lost
    // master, since the batch was taken has made every key unasked again.
    if (sent.session == master_session_ && master_state_ >= MasterState::kSyncing) {
      master_heard_at_ = now_();
      master_answered_ = sent.taken;
      master_unshared_ += reply.unshared;
      // The holders of `key` of `space` as the pools name it now, or null.
      const auto holders_of = [&](Group* group, const std::string& key) -> Holders* {
        if (group == nullptr) return nullptr;
        const auto entry = group->content.find(key);
        return entry == group->content.end() || entry->second.empty() ? nullptr : &entry->second;
      };
      size_t answer = 0;
      for (const MasterEvents::Run& run : sent.runs) {
        if (run.kind != MasterEvents::Kind::kAsk) continue;
        Group* group = GroupOfSpaceLocked(run.space);
        for (size_t k = 0; k < run.keys.size(); ++k) {
          const bool granted = answer < reply.granted.size() && reply.granted[answer];
          ++answer;
          Holders* holders = holders_of(group, run.keys[k]);
          // Evicted and published again since it was asked about: that copy
          // has not been asked about, or is being asked about in a question
          // of its own, whatever the master said of the old one.
          if (holders == nullptr || DutyLocked(*holders) != Duty::kAsking || k >= run.asks.size() ||
              holders->ask != run.asks[k]) {
            continue;
          }
          SetDutyLocked(holders, granted ? Duty::kLeft : Duty::kMine);
          Pool* pool = (*holders)[holders->size() - 1].pool;
          if (granted) {
            if (++pool->left_to_peer_slots % kStoreLogEvery == 0) LogStoreLocked(pool);
          } else {
            wake = true;  // the writer ahead writes it
          }
        }
      }
      // After the grants: a key granted and taken back in one answer was
      // left to a server whose copy went before the answer was sent. Written
      // here when its last copy goes, as content never asked about is.
      for (const MasterReply::Keys& run : reply.taken_back) {
        Group* group = GroupOfSpaceLocked(run.space);
        for (const std::string& key : run.keys) {
          Holders* holders = holders_of(group, key);
          if (holders != nullptr && TakeBackLocked(holders)) wake = true;
        }
      }
      // A store is about to drop the block, for one of its holders still uses
      // its copy. Until the report of the drop has come back through the
      // master the index has the block, and a write of it would be answered
      // "already there": it is not offered before that, unless the copy goes.
      for (const MasterReply::Keys& run : reply.store_dropping) {
        Group* group = GroupOfSpaceLocked(run.space);
        for (const std::string& key : run.keys) {
          Holders* holders = holders_of(group, key);
          if (holders == nullptr) continue;
          holders->drop_told = true;
          if (DutyLocked(*holders) == Duty::kLeft) continue;
          SetDutyLocked(holders, Duty::kDropped);
          holders->ask = MasterMillisLocked();
        }
      }
      // A drop this server took a key back for (its own node's store, its
      // own load and remove): the master has heard of it now and has told
      // every server that holds the block, so the key can be asked about
      // again, once they have had the time to hear. Whether they have is the
      // master's to check when it is asked. So also for a key that was this
      // server's to write and that it had written: a server whose copy is
      // still in use may hold it, which is what the store dropped it for.
      for (const MasterReply::Keys& run : reply.store_dropped) {
        Group* group = GroupOfSpaceLocked(run.space);
        for (const std::string& key : run.keys) {
          Holders* holders = holders_of(group, key);
          if (holders == nullptr) continue;
          holders->drop_told = false;
          const Duty duty = DutyLocked(*holders);
          if (duty == Duty::kDropped || duty == Duty::kMine) {
            SetDutyLocked(holders, Duty::kTold);
            holders->ask = MasterMillisLocked();
          }
        }
      }
      // The master now knows everything the pools hold, and tells of every
      // store drop of it from here on. What was dropped before that, while
      // it did not know, was not heard of: nothing counts as stored until it
      // has been offered again.
      if (sent.complete && master_forget_pending_) {
        master_forget_pending_ = false;
        // The marks alone: what this node's own store is dropping right now
        // is still its to report. Nor does a write or a load in flight set one
        // now, whose answer may be from before the drop. Write-through: what
        // was written at its publish is offered again as after a Clear, since
        // nothing else would before its eviction.
        NoteStoreDropLocked("", nullptr);
        const bool again = WriteAtPublishLocked();
        for (auto& group : groups_) {
          for (auto& entry : group.second.content) {
            ClearStoredLocked(&entry.second);
            if (!again) continue;
            for (const Holder& holder : entry.second) {
              if (BackedLocked(holder.pool)) holder.pool->fresh.push_back(holder.slot);
            }
          }
        }
        wake = true;
      }
    }
  }
  // A drop is a fact in any session, and one to come as good as one. As this
  // node's own store's, except that the server a key was left to has been told
  // as well.
  for (const MasterReply::Keys& run : reply.store_dropping) {
    StoreDroppedAt(/*here=*/false, run.space, run.keys, std::vector<bool>(run.keys.size(), true));
  }
  for (const MasterReply::Keys& run : reply.store_dropped) {
    StoreDroppedAt(/*here=*/false, run.space, run.keys, std::vector<bool>(run.keys.size(), true));
  }
  if (wake) store_wake_.notify_one();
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
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i].pool == pool && list[i].slot == slot) {
      HolderLostLocked(pool, list);
      list.erase(i);
      break;
    }
  }
  SayGoneLocked(pool, s.content->first, &list);
  if (list.empty()) {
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
  pool->fresh.clear();
  pool->ready.clear();
  pool->unsaid.clear();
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
  // The L1 master: a last copy whose copy in a store is being dropped just now
  // (the master is to tell of it) is passed over while another slot can be
  // had. The index may have the block still: a write would be answered
  // "already there", and then neither has it. Tens of milliseconds as a rule.
  size_t passed_over = 0;
  uint32_t waits_for_drop = kNoSlot;
  const auto pass_over = [&](uint32_t id) {
    const Slot& s = pool->slots[id];
    if (passed_over == kMaxPassedOver || s.content == nullptr || !LastCopyLocked(s)) return false;
    const Holders& holders = s.content->second;
    if (holders.stored || DutyLocked(holders) != Duty::kDropped ||
        MasterMillisLocked() - holders.ask >= kMasterDropNoticeMs) {
      return false;
    }
    ++passed_over;
    if (waits_for_drop == kNoSlot) waits_for_drop = id;
    return true;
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
      if (pass_over(it)) {
        it = next;
        continue;
      }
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
      if (takeable(pool->slots[candidate]) && !pass_over(candidate)) {
        victim = candidate;
        found = true;
        break;
      }
    }
  }
  if (!found && waits_for_drop != kNoSlot) {
    victim = waits_for_drop;
    found = true;
  }
  if (!found) return take_unsettled();
  Slot& s = pool->slots[victim];
  *slot = victim;
  UncacheLocked(pool, victim);
  if (s.content != nullptr) {
    if (copies(s) > 1) ++pool->evicted_spare;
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
      // The L1 master: content it left to another server is that server's
      // to write, for as long as the master has not taken the key back.
      if (PeerHeldLocked(s)) {
        if (++pool->peer_held_evictions % kStoreLogEvery == 0) LogStoreLocked(pool);
      } else if (LeftLocked(s.content->second)) {
        if (++pool->left_to_peer_evictions % kStoreLogEvery == 0) LogStoreLocked(pool);
      } else if (store_options_.write_at_eviction && Readable(*pool, s) &&
                 !s.content->second.dropping) {
        victims->push_back(StoreSlot{victim, s.content->first});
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
                                   const char* operation, bool detaching) {
  // A peer may disappear while holding a read grant. Never strand a control
  // RPC indefinitely and never interpret a timeout as permission to unmap.
  Pool* original = FindLocked(pool_id);
  const uint64_t serial = original != nullptr ? original->serial : 0;
  const bool fabric = original != nullptr && api_->SupportsFabric();
  // All parts detach the same pool. Only the first caller unmaps it. The engine that comes
  // after one that has died waits for the server, which is doing that as well.
  const bool join_unmap =
      detaching && original != nullptr && (original->parts.size() > 1 || original->unowned);
  const auto idle = [&] {
    Pool* p = FindLocked(pool_id);
    if (p == nullptr || p->serial != serial) return true;
    if (join_unmap && p->unmapping) return false;
    return p->quarantined || p->busy == 0;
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
  Group* retired = nullptr;
  if (auto it = groups_.find(pool->group); it != groups_.end()) {
    Group& group = it->second;
    retired = &group;
    group.slots -= pool->num_slots;
    if (!group.slots) group.schema.clear();
    for (const Part& part : pool->parts) {
      if (part.Positional()) --group.positional_parts;
    }
    if (!group.positional_parts) group.unit_bytes.clear();
  }
  pools_.erase(pool_id);
  if (retired != nullptr) NameGroupLocked(retired);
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
    if (existing->quarantined && !(existing->unowned && existing->unmapping)) {
      result.status = Status::Error("pool is quarantined; retain its allocation");
      return result;
    }
    if (existing->group == group && existing->parts.size() == spec.count && !existing->unowned) {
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
  NameGroupLocked(&current);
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
  return Status{};
}

Status PoolManager::Apply(const std::string& pool_id, const std::vector<Op>& ops, uint64_t stamp) {
  CallScope in_call(this, kApply);
  std::lock_guard<std::mutex> lock(mutex_);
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
          UsedAgainLocked(pool, op.slot);
        } else {
          UnvacateLocked(pool, op.slot);
        }
        s.state = SlotState::kHeld;
        ++pool->held;
        break;
      case OpKind::kRelease:
        if (s.state != SlotState::kHeld) return fail("release of a slot that is not held");
        s.reservation = 0;
        --pool->held;
        s.released = stamp;
        if (s.content != nullptr) {
          s.state = SlotState::kCached;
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
        holders.push_back(Holder{pool, op.slot});
        SayGoneLocked(pool, op.key, &holders);  // the older copy, if it was the one said
        SayHeldLocked(pool, op.slot);
        HolderGainedLocked(pool, holders);
        HolderAddedLocked(&holders);
        ++pool->published_slots;
        // Write-through: to the store as soon as it has landed, unless the
        // store was given this key already.
        if (WriteAtPublishLocked() && BackedLocked(pool) && !holders.stored) {
          if (pool->fresh.size() >= pool->num_slots) pool->fresh.pop_front();
          pool->fresh.push_back(op.slot);
          queued = queued || Readable(*pool, s);
        }
        break;
      }
      default:
        return fail("unknown op");
    }
  }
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
  const uint64_t slot_bytes = SlotBytes(*pool);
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
      const std::vector<CopyOutcome> outcomes = CopyParts(*pool, fragments);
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
      SayHeldLocked(pool, step.dst_slot);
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
  Status idle = WaitIdleLocked(lock, pool_id, "clear");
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
    // The L1 master named this group's keys by the key space it has left:
    // a new session says what the pools hold under the new one.
    MasterLostLocked();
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

std::shared_ptr<void> PoolManager::Own(const std::string& pool_id, uint32_t part,
                                       const ExternalMemory& external) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::weak_ptr<void>& known = owners_[{pool_id, part, external.handle, external.offset}];
  std::shared_ptr<void> owner = known.lock();
  if (owner == nullptr) known = owner = std::make_shared<char>();
  return owner;
}

Status PoolManager::DetachUnowned(const std::string& pool_id, uint32_t part,
                                  const ExternalMemory& external) {
  CallScope in_call(this, kDetach);
  std::unique_lock<std::mutex> lock(mutex_);
  const auto owner = owners_.find({pool_id, part, external.handle, external.offset});
  if (owner != owners_.end()) {
    if (!owner->second.expired()) return Status{};
    owners_.erase(owner);
  }
  // It can have ended while its memory was still being attached.
  if (HasPendingAttachLocked(pool_id)) {
    return Status::Error("detach: pool attachment is in progress; retain the allocation");
  }
  Pool* pool = FindLocked(pool_id);
  if (pool == nullptr || part >= pool->parts.size()) return Status{};
  const Part& have = pool->parts[part];
  if (!have.attached || !have.external || have.external_handle != external.handle ||
      have.external_offset != external.offset)
    return Status{};
  // Nothing begins to read from it any more, so that it gets idle.
  if (!std::exchange(pool->unowned, true)) {
    MORI_UMBP_WARN("[L1Pool] the process that attached pool={} has ended: {}", pool_id,
                   pool->quarantined
                       ? "it is quarantined, so its memory stays in use until this server restarts"
                       : "detaching it");
  }
  return pool->quarantined ? Status{} : DestroyLocked(lock, pool);
}

bool PoolManager::Wait(std::chrono::milliseconds time) {
  std::unique_lock<std::mutex> lock(waits_mutex_);
  return !waits_stopped_.wait_for(lock, time, [&] { return stop_waits_; });
}

void PoolManager::StopWaits() {
  std::lock_guard<std::mutex> lock(waits_mutex_);
  stop_waits_ = true;
  waits_stopped_.notify_all();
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
    stats.master_asked_keys = pool.master_asked_keys;
    stats.left_to_peer_slots = pool.left_to_peer_slots;
    stats.left_to_peer_evictions = pool.left_to_peer_evictions;
    stats.taken_back_slots = pool.taken_back_slots;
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
  peer_identities_.assign(peers_.size(), PeerIdentity{});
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
                                                         const std::string& layout,
                                                         const Pool** same) {
  auto g = groups_.find(group);
  if (g == groups_.end()) return nullptr;
  auto found = g->second.content.find(key);
  if (found == g->second.content.end()) return nullptr;
  for (const Holder& h : found->second) {
    const Pool& p = *h.pool;
    if (!peer_source_ || !p.bound || p.quarantined || p.slots[h.slot].writers != 0 ||
        !Readable(p, p.slots[h.slot]))
      continue;
    if (same == nullptr || *same != &p) {
      if (p.peer_layout != layout ||
          !std::all_of(p.parts.begin(), p.parts.end(),
                       [](const Part& part) { return part.external_kind == "hip_fabric"; }))
        continue;
      if (same != nullptr) *same = &p;
    }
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
  result.max_keys = kPeerReadKeys;
  if (!ValidPeerShape(keys, unit_bytes, kPeerReadKeys) || layout.size() > (1 << 20)) {
    result.status = Status::Error("invalid or oversized native L1 peer request");
    return result;
  }
  auto g = groups_.find(group);
  if (g == groups_.end()) return result;
  if (!PeerShapeLocked(group, unit_bytes, layout)) {
    result.status = Status::Error("native L1 peer layout does not match group");
    return result;
  }
  const Pool* same = nullptr;
  for (const std::string& key : keys) {
    if (PeerSourceLocked(group, key, layout, &same) == nullptr) break;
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
  if (!ValidPeerShape(keys, unit_bytes, PeerWindow(unit_bytes)) || layout.size() > (1 << 20)) {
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
  // Nor with the L1 master: what this server writes is then the master's to
  // say, and a key it left to another server is not written here.
  const bool writes = store_options_.store_shared && store_options_.write_at_eviction &&
                      !store_options_.peer_last_copy && same_space &&
                      master_state_ == MasterState::kOff;
  result.held.reserve(keys.size());
  for (const std::string& key : keys)
    result.held.push_back(writes && WritesLastCopyLocked(group, key, layout));
  return result;
}

PeerReadResult PoolManager::AcquireRead(const PeerReadRequest& request) {
  PeerReadResult result;
  result.incarnation = incarnation_;
  result.layout = request.layout;
  ReadGrant grant;
  grant.request = request;  // a string a key: not under the lock
  std::unique_lock<std::mutex> lock(mutex_);
  const uint64_t epoch = ReadEpochLocked();
  if (request.expected_incarnation != incarnation_ || request.operation_id.empty() ||
      request.operation_id.size() > 256 || OperationEpoch(request.operation_id) != epoch ||
      !ValidPeerShape(request.keys, request.unit_bytes, kPeerReadKeys) ||
      request.layout.size() > (1 << 20)) {
    result.status =
        Status::Error("invalid native L1 read, expired admission epoch or stale owner incarnation");
    return result;
  }
  auto old = read_grants_.find(request.operation_id);
  if (old != read_grants_.end()) {
    const ReadGrant& held = old->second;
    if (held.released) {
      result.status = Status::Error("native L1 read operation was already released");
      return result;
    }
    if (held.request.group != request.group || held.request.keys != request.keys ||
        held.request.unit_bytes != request.unit_bytes || held.request.layout != request.layout) {
      result.status = Status::Error("native L1 operation id reused for a different request");
      return result;
    }
    return held.result;
  }
  if (read_grants_.size() >= kPeerReceipts) {
    result.status =
        Status::Error("native L1 read receipt budget exhausted in current admission epoch");
    return result;
  }
  auto group = groups_.find(request.group);
  if (group != groups_.end() &&
      !PeerShapeLocked(request.group, request.unit_bytes, request.layout)) {
    result.status = Status::Error("native L1 peer layout does not match group");
    return result;
  }
  // Lookup and pin occur under the same mutex; Probe was only a hint. Pool
  // replacement/rebinding waits on busy, so this grant needs no cached locator.
  std::unordered_map<std::string, uint32_t> handles;
  // The pools granted from, as in `result.sources`, and the slots of each.
  std::vector<std::pair<const Pool*, uint32_t>> served;
  const Pool* same = nullptr;
  result.slots.reserve(request.keys.size());
  grant.sources.reserve(request.keys.size());
  for (const std::string& key : request.keys) {
    const Holder* source = PeerSourceLocked(request.group, key, request.layout, &same);
    if (source == nullptr) break;
    const Pool& p = *source->pool;
    auto from = std::find_if(served.begin(), served.end(),
                             [&](const auto& entry) { return entry.first == &p; });
    if (from == served.end()) {
      from = served.emplace(served.end(), &p, 0);
      auto& regions = result.sources.emplace_back();
      regions.reserve(p.region_order.size());
      for (const auto& [part_index, region_index] : p.region_order) {
        const Part& part = p.parts[part_index];
        const Region& r = part.layout.regions[region_index];
        const auto [handle, added] =
            handles.try_emplace(part.external_handle, result.handles.size());
        if (added) result.handles.push_back(part.external_handle);
        regions.push_back(
            PeerReadRegion{handle->second, part.external_offset + r.offset, r.unit_bytes});
      }
    }
    ++from->second;
    result.slots.push_back({static_cast<uint32_t>(from - served.begin()), source->slot});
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
  for (const auto& [pool, slots] : served) {
    if (!sources.empty()) sources += ',';
    sources += pool->id + "@dev" + PeerDevices(pool->parts) + ':' + std::to_string(slots);
  }
  lock.unlock();
  const uint64_t bytes = result.available * std::accumulate(request.unit_bytes.begin(),
                                                            request.unit_bytes.end(), uint64_t{0});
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

std::vector<CopyOutcome> PoolManager::CopyParts(
    const Pool& pool, const std::vector<std::vector<MemoryApi::Fragment>>& fragments) {
  std::vector<CopyOutcome> outcomes(fragments.size(), CopyOutcome{true, true, {}});
  const auto copy = [&](size_t p) {
    if (!fragments[p].empty())
      outcomes[p] = TryCopyBatch(*api_, pool.parts[p].device, fragments[p]);
  };
  std::vector<std::thread> workers;
  for (size_t p = 1; p < fragments.size(); ++p) workers.emplace_back(copy, p);
  copy(0);
  for (std::thread& worker : workers) worker.join();
  return outcomes;
}

bool PoolManager::PlanPeerCopy(const Pool& pool, const PeerReadResult& read,
                               const uint32_t* dst_slots,
                               std::vector<std::pair<int, void*>>* mappings,
                               std::vector<std::vector<MemoryApi::Fragment>>* fragments,
                               std::string* error) {
  const size_t regions = pool.region_order.size();
  // Up to where the regions of each source are read, in slots.
  std::vector<uint64_t> ends(read.sources.size(), 0);
  for (const PeerReadSlot& key : read.slots) {
    if (key.source >= ends.size()) return false;
    ends[key.source] = std::max(ends[key.source], uint64_t{key.slot} + 1);
  }
  // Keys next to each other on both sides are one copy per region.
  struct Run {
    uint32_t source, src, dst, count;
  };
  std::vector<uint32_t> order(read.slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) { return dst_slots[a] < dst_slots[b]; });
  std::vector<Run> runs;
  runs.reserve(order.size());
  for (uint32_t k : order) {
    const auto [source, src] = read.slots[k];
    if (!runs.empty()) {
      Run& last = runs.back();
      if (last.source == source && last.src + last.count == src &&
          last.dst + last.count == dst_slots[k]) {
        ++last.count;
        continue;
      }
    }
    runs.push_back({source, src, dst_slots[k], 1});
  }
  // A mapped descriptor is an address view, not an allocation or a staging
  // pool: one per descriptor and destination device, for this read only.
  struct View {
    void* base = nullptr;
    uint64_t bytes = 0;
  };
  std::map<std::pair<int, uint32_t>, View> views;
  // Per source and region, where slot 0 is mapped.
  std::vector<std::vector<const char*>> from(read.sources.size());
  for (size_t s = 0; s < read.sources.size(); ++s) {
    if (read.sources[s].size() != regions) return false;
    from[s].reserve(regions);
    for (size_t r = 0; r < regions; ++r) {
      const auto [part_index, region_index] = pool.region_order[r];
      const Part& part = pool.parts[part_index];
      const PeerReadRegion& region = read.sources[s][r];
      if (region.handle_index >= read.handles.size() ||
          region.bytes != part.layout.regions[region_index].unit_bytes)
        return false;
      const std::string& handle = read.handles[region.handle_index];
      View& view = views[{part.device, region.handle_index}];
      if (view.bytes == 0 && !GetFabricViewBytes(handle, &view.bytes, error)) return false;
      if (region.offset > view.bytes || ends[s] > (view.bytes - region.offset) / region.bytes) {
        *error = "native L1 pool range exceeds the exported FABRIC view";
        return false;
      }
      if (view.base == nullptr) {
        void* mapped = nullptr;
        if (!api_->Import(part.device, handle, 0, &view.base, &mapped, error)) return false;
        mappings->emplace_back(part.device, mapped);
      }
      from[s].push_back(static_cast<const char*>(view.base) + region.offset);
    }
  }
  // Regions in the order of their addresses and, in each, the destinations in
  // theirs: the backend finds the copy sorted, a run of 1,024 keys of an
  // engine with 360 regions being 368,640 fragments.
  std::vector<uint32_t> by_address(regions);
  std::iota(by_address.begin(), by_address.end(), 0);
  std::sort(by_address.begin(), by_address.end(), [&](uint32_t a, uint32_t b) {
    const auto [part_a, region_a] = pool.region_order[a];
    const auto [part_b, region_b] = pool.region_order[b];
    if (part_a != part_b) return part_a < part_b;
    return pool.parts[part_a].layout.regions[region_a].offset <
           pool.parts[part_b].layout.regions[region_b].offset;
  });
  for (size_t p = 0; p < pool.parts.size(); ++p)
    (*fragments)[p].reserve(pool.parts[p].layout.regions.size() * runs.size());
  for (uint32_t r : by_address) {
    const auto [part_index, region_index] = pool.region_order[r];
    const Part& part = pool.parts[part_index];
    const Region& to = part.layout.regions[region_index];
    char* const base = static_cast<char*>(part.base) + to.offset;
    auto& batch = (*fragments)[part_index];
    for (const Run& run : runs) {
      batch.push_back(MemoryApi::Fragment{base + run.dst * to.unit_bytes,
                                          from[run.source][r] + run.src * to.unit_bytes,
                                          run.count * to.unit_bytes, part.device});
    }
  }
  return true;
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
  // The L1 master knows which peer holds what: it is asked once, instead of
  // every peer for each window. Not after a Clear: this group's key space is
  // then its own, and the master knows of no other server in it.
  std::shared_ptr<MasterApi> master;
  std::string master_space;
  if (master_state_ >= MasterState::kSyncing && MasterNamesLocked(pool->content_group) &&
      pool->content_group->generation == 0) {
    master = master_;
    master_space = MasterSpaceLocked(*pool->content_group);
  }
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
  // One question for the keys this server lacks, and one more each time the
  // read has come to the end of what it asked about: per key, the peers that
  // hold it. Empty: the master was not asked or did not answer, and every peer
  // is probed.
  auto search_started = std::chrono::steady_clock::now();
  std::vector<uint32_t> located;
  uint32_t unknown = 0;  // peers the master does not answer for
  size_t located_from = leading;
  const auto locate = [&] {
    located.clear();
    located_from = leading;
    const size_t asked = std::min(keys.size() - leading, kMasterLocateKeys);
    const std::vector<std::string> rest(keys.begin() + leading, keys.begin() + leading + asked);
    bool answered = false;
    try {
      answered = master->Locate(master_space, rest, &located, &unknown);
    } catch (...) {
    }
    if (answered && located.size() == rest.size()) return;
    located.clear();
    unknown = 0;
    master = nullptr;  // not asked again by this fetch
  };
  // Peers that did not answer a read made on the master's word: its word for
  // them does not count any more in this fetch.
  uint32_t gone = 0;
  // The peers that hold key `at` by the master's word, a bit each.
  const auto holders_of = [&](size_t at) -> uint32_t {
    return at - located_from < located.size() ? located[at - located_from] & ~gone : 0;
  };
  // Bound each read, not the whole fetch. Finish and release one window before
  // acquiring the next. A failed window ends the fetch, and so does one that
  // comes short, unless another peer may hold the next key.
  while (leading < keys.size()) {
    if (master != nullptr && leading == located_from + located.size()) locate();
    // No further than what the master was asked about.
    const size_t left =
        located.empty() ? keys.size() - leading : located_from + located.size() - leading;
    // The next keys, as many as one call to a peer that takes `most` may name.
    const auto window = [&](size_t most) {
      const size_t size = std::min({most == 0 ? PeerWindow(units) : most, kPeerReadKeys, left});
      return std::vector<std::string>(keys.begin() + leading, keys.begin() + leading + size);
    };
    // Use one peer per window. Resolve and pin again for each window, preserving
    // owner-local timestamp semantics across different hosts.
    std::shared_ptr<PeerApi> chosen;
    size_t chosen_at = 0;  // its place in `peers`
    PeerProbeResult best;
    std::vector<std::string> suffix = window(hint.max_keys);
    if (!ValidPeerShape(suffix, units, kPeerReadKeys)) break;
    // A hint may cover a caller-shortened request, but must never truncate a
    // larger one. Consume it once so a stale hint can retry normal discovery.
    const bool hinted = hint.peer && hint.keys.size() >= suffix.size() &&
                        std::equal(suffix.begin(), suffix.end(), hint.keys.begin());
    // On the master's word: no peer is probed for this window.
    bool named = false;
    int probes = 0;
    if (hinted) {
      chosen = hint.peer;
      best.incarnation = hint.incarnation;
      best.read_epoch = hint.read_epoch;
      best.available = suffix.size();
    } else {
      // The peers to probe. With the master's answer: those it does not answer
      // for, and only for what the ones it does answer for do not hold.
      uint32_t probe = located_from + located.size() > leading ? unknown : ~uint32_t{0};
      if (holders_of(leading) != 0) {
        // The one that holds the longest run of what a read may name.
        const size_t most = std::min(kPeerReadKeys, left);
        size_t run = 0;
        for (size_t p = 0; p < peers.size(); ++p) {
          size_t held = 0;
          while (held < most && ((holders_of(leading + held) >> p) & 1) != 0) ++held;
          if (held <= run) continue;
          run = held;
          chosen_at = p;
        }
        lock.lock();
        const PeerIdentity peer = peer_identities_[chosen_at];
        const bool known = !peer.incarnation.empty() && now_() - peer.at < kReadEpochDuration;
        lock.unlock();
        if (options.probe_only) {
          named = true;  // Nothing is asked of the peer, whatever it takes.
          suffix = window(kPeerReadKeys);
          best.available = static_cast<uint32_t>(run);
          if (run == suffix.size()) probe = 0;
        } else if (known) {
          // Asked for the whole window: what it holds beyond what the master
          // knows of yet comes with the rest.
          named = true;
          suffix = window(peer.max_keys);
          best.incarnation = peer.incarnation;
          best.read_epoch = peer.read_epoch;
          best.available = static_cast<uint32_t>(suffix.size());
          probe = 0;
        } else {
          probe |= holders_of(leading);
        }
        if (named) chosen = peers[chosen_at];
      }
      for (size_t p = 0; p < peers.size(); ++p) {
        if (chosen && best.available == suffix.size()) break;
        if (((probe >> p) & 1) == 0) continue;
        lock.lock();
        const uint32_t takes = peer_identities_[p].max_keys;
        lock.unlock();
        std::vector<std::string> asked = window(takes);
        if (!ValidPeerShape(asked, units, kPeerReadKeys)) break;
        ++probes;
        PeerProbeResult found = peers[p]->Probe(group, asked, units, pool->peer_layout);
        const bool usable = found.status.ok && found.layout == pool->peer_layout &&
                            !found.incarnation.empty() && found.available <= asked.size();
        lock.lock();
        if (usable) {
          peer_identities_[p] =
              PeerIdentity{found.incarnation, found.read_epoch, now_(), found.max_keys};
        } else {
          peer_identities_[p].max_keys = 0;  // Another server by now, maybe, which takes less.
        }
        lock.unlock();
        if (!usable || found.available <= best.available) continue;
        chosen = peers[p];
        chosen_at = p;
        best = std::move(found);
        suffix = std::move(asked);
        named = false;
      }
    }
    const size_t count = suffix.size();
    const uint64_t probe_micros = hinted ? 0 : micros_since(search_started);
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
      if (leading == local_prefix && !named) {
        pool->probe_hint = {{suffix.begin(), suffix.begin() + best.available},
                            chosen,
                            best.incarnation,
                            best.read_epoch,
                            best.max_keys};
      }
      result.available += best.available;
      leading += best.available;
      lock.unlock();
      if (best.available < count && holders_of(leading) == 0 && unknown == 0) break;
      search_started = std::chrono::steady_clock::now();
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
                 read.slots.size() == read.available;
    // A responding new incarnation rejects before creating a grant. Transport
    // failures have no incarnation and still require the conservative release.
    const bool owner_changed = (hinted || named) && !read.status.ok && !read.incarnation.empty() &&
                               read.incarnation != best.incarnation && read.available == 0 &&
                               read.sources.empty() && read.handles.empty();
    const auto map_started = std::chrono::steady_clock::now();
    if (valid) {
      valid = PlanPeerCopy(*pool, read, options.dst_slots.data() + leading, &mappings, &fragments,
                           &error);
    }
    uint64_t map_micros = micros_since(map_started);
    const uint64_t bytes =
        read.available * std::accumulate(units.begin(), units.end(), uint64_t{0});
    // A stale hint can fail without an owner restart (for example, a layout
    // rebind). Retry discovery only after the no-copy cleanup and Release below.
    // So can a read of a peer the master named, whose epoch may be over since
    // it was last probed; that it grants less than was asked for is no failure.
    const bool retry_probe = (hinted && (owner_changed || !valid || read.available < reserved)) ||
                             (named && (owner_changed || !valid));
    const auto started = std::chrono::steady_clock::now();
    CopyOutcome outcome{false, true, "remote read unavailable: " + error};
    if (valid && !retry_probe) {
      outcome = {true, true, {}};
      for (const CopyOutcome& part : CopyParts(*pool, fragments)) {
        outcome.ok = outcome.ok && part.ok;
        outcome.drained = outcome.drained && part.drained;
        if (!part.ok) outcome.error += part.error + "; ";
      }
    }
    const auto micros = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - started)
                                                  .count());
    Status unmapped;
    const auto unmap_started = std::chrono::steady_clock::now();
    if (outcome.drained) {
      for (const auto& [device, mapped] : mappings) {
        unmapped = TryUnimport(*api_, device, mapped);
        if (!unmapped.ok) break;
      }
    }
    map_micros += micros_since(unmap_started);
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
    // Not who it was, or not there: probed before it is read from again.
    if (named && !valid) peer_identities_[chosen_at] = PeerIdentity{};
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
      // `probes`: peers asked for this window; none on the master's word.
      MORI_UMBP_INFO(
          "[L1Peer] fabric completed pool={} owner={} operation={} slots={} bytes={} dst_dev={} "
          "source_handles={} probes={} probe_us={} acquire_us={} copy_us={} release_us={} "
          "map_us={}",
          pool_id, best.incarnation, operation, read.available, bytes, PeerDevices(pool->parts),
          read.handles.size(), probes, probe_micros, acquire_micros, micros, release_micros,
          map_micros);
    }
    lock.unlock();
    search_started = std::chrono::steady_clock::now();
    if (retry_probe && release.status.ok)
      continue;  // No copy was submitted; writers and grant are gone.
    if (named && !valid) {
      // It is not there, which a probe would have found out before. No copy was
      // submitted either; what it may have granted is released later.
      gone |= uint32_t{1} << chosen_at;
      continue;
    }
    // An unconfirmed release may retain the entire grant on the owner. Do not
    // acquire another window; the confirmed copy is still a usable prefix.
    if (!release.status.ok || !outcome.ok) break;
    leading += read.available;
    if (read.available == count) continue;
    // It does not hold the next key, whatever the master says. Another peer
    // may: one the master names, or one it does not answer for.
    if (leading - located_from < located.size()) {
      located[leading - located_from] &= ~(uint32_t{1} << chosen_at);
    }
    if (holders_of(leading) == 0 && (unknown == 0 || (!named && read.available == 0))) break;
  }
  finish();
  return result;
}

}  // namespace mori::umbp::l1
