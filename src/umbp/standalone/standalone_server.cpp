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
#include "umbp/standalone/standalone_server.h"

#include <fcntl.h>
#include <grpcpp/grpcpp.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iomanip>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "mori/utils/mori_log.hpp"
#include "umbp/common/device_copy.h"
#include "umbp/common/env_time.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/metrics/prometheus_metric_sink.h"
#include "umbp/distributed/tier_proto.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#include "umbp/l1/l1_fabric.h"
#include "umbp/l1/l1_service.h"
#include "umbp/sim/sim.h"
#include "umbp/standalone/external_kv_identity_client.h"
#include "umbp/standalone/ipc.h"
#include "umbp/standalone/l1_backing_store.h"
#include "umbp/standalone/l1_master_client.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

namespace mori::umbp::standalone {
namespace {

std::chrono::seconds ShutdownDeadline() {
  const char* v = std::getenv("UMBP_STANDALONE_GRPC_SHUTDOWN_DEADLINE_SEC");
  if (!v) v = std::getenv("UMBP_GRPC_SHUTDOWN_DEADLINE_SEC");
  if (!v) return std::chrono::seconds(5);
  int seconds = std::atoi(v);
  return std::chrono::seconds(seconds > 0 ? seconds : 5);
}

bool FillSockaddr(const std::string& path, sockaddr_un* addr, socklen_t* addr_len) {
  if (path.empty() || path.size() >= sizeof(addr->sun_path)) return false;
  std::memset(addr, 0, sizeof(*addr));
  addr->sun_family = AF_UNIX;
  std::strncpy(addr->sun_path, path.c_str(), sizeof(addr->sun_path) - 1);
  *addr_len = static_cast<socklen_t>(sizeof(sa_family_t) + path.size() + 1);
  return true;
}

void SetBool(::umbp::BoolResponse* response, bool ok, const std::string& error = {}) {
  response->set_ok(ok);
  if (!error.empty()) response->set_error(error);
}

bool SetFdSocketTimeouts(int fd, std::chrono::milliseconds timeout) {
  if (fd < 0 || timeout.count() <= 0) return true;
  timeval tv;
  tv.tv_sec = static_cast<time_t>(timeout.count() / 1000);
  tv.tv_usec = static_cast<suseconds_t>((timeout.count() % 1000) * 1000);
  return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0 &&
         setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
}

// Resolve the deployment the server will actually run.  Called exactly once,
// by the StandaloneServer constructor, before the Impl (and therefore the
// PoolClient) is built: the node id the metrics `node` label needs does not
// exist in the config as given — it is synthesized here — so anything that
// wants it has to run after this and before the client.
UMBPConfig NormalizeBackendConfig(UMBPConfig config) {
  // Older callers pass the worker-facing standalone_process field to the
  // server constructor. The server backend must never consume that field,
  // otherwise CreateUMBPClient would recursively create a client to itself.
  config.standalone_process.reset();
  // Normalize the configuration before client creation so the server and client agree on the peer
  // address and external KV identity.
  config = WithEmbeddedDefaults(config);
  auto& master = config.distributed->master_config;
  if (!master.master_address.empty()) {
    // Each start is a node of its own. The master may still hold the last one's
    // record and would turn this one away, and the other nodes keep what they
    // know of a node, such as its RDMA keys, for as long as they run.
    std::random_device random;
    std::ostringstream id;
    id << master.node_id << '-' << std::hex << std::setfill('0') << std::setw(8) << random();
    master.node_id = id.str();
    MORI_UMBP_INFO("[StandaloneServer] joins the master at {} as node {}", master.master_address,
                   master.node_id);
  }
  return config;
}

// Return the configured medium selector, defaulting to DRAM.
UMBPMedium BackendMedium(const UMBPConfig& config) {
  return config.distributed.has_value() ? config.distributed->medium : UMBPMedium::DRAM;
}

std::chrono::milliseconds FdHandshakeTimeout() {
  const char* raw = std::getenv("UMBP_STANDALONE_FD_HANDSHAKE_TIMEOUT_MS");
  if (!raw || raw[0] == '\0') return std::chrono::milliseconds(5000);
  char* end = nullptr;
  long value = std::strtol(raw, &end, 10);
  if (end == raw || value <= 0) return std::chrono::milliseconds(5000);
  if (value > INT_MAX) value = INT_MAX;
  return std::chrono::milliseconds(value);
}

// A shared mutex that can let whoever wants it exclusively go first. With glibc's default
// the data calls of a few busy engines, which overlap without end, keep the others
// waiting for good: a client that attaches again and configures the KV Indexer, or one
// that clears the store.
//
// It goes first for half a second at a time. Behind one that waits nobody gets in,
// and it may wait for a data call that takes long, such as one to a slow node: the
// other engines' calls then go on in between.
class WriterFirstMutex {
 public:
  // Without `writers_first` it is a std::shared_mutex: for data calls that are writers.
  explicit WriterFirstMutex(bool writers_first) : writers_first_(writers_first) {
    if (!writers_first) return;
    pthread_rwlockattr_t attributes;
    pthread_rwlockattr_init(&attributes);
    pthread_rwlockattr_setkind_np(&attributes, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    auto* lock = static_cast<pthread_rwlock_t*>(mutex_.native_handle());
    pthread_rwlock_destroy(lock);
    pthread_rwlock_init(lock, &attributes);
    pthread_rwlockattr_destroy(&attributes);
  }

  void lock() {
    if (!writers_first_) return mutex_.lock();
    constexpr auto kTurn = std::chrono::milliseconds(500);
    auto* lock = static_cast<pthread_rwlock_t*>(mutex_.native_handle());
    while (true) {
      const auto end = (std::chrono::system_clock::now() + kTurn).time_since_epoch();
      const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(end);
      const timespec until{seconds.count(), std::chrono::nanoseconds(end - seconds).count()};
      if (pthread_rwlock_timedwrlock(lock, &until) == 0) return;
      std::this_thread::sleep_for(kTurn);
    }
  }
  void unlock() { mutex_.unlock(); }
  void lock_shared() { mutex_.lock_shared(); }
  void unlock_shared() { mutex_.unlock_shared(); }

 private:
  std::shared_mutex mutex_;
  const bool writers_first_;
};

enum class DataPathLocking { kNone, kShared, kExclusive };

// Keeps the data-path handler bodies independent of the deployment-specific
// lock policy. At most one of the two deferred locks owns the mutex.
class DataPathLock {
 public:
  DataPathLock(WriterFirstMutex& mutex, DataPathLocking mode)
      : shared_(mutex, std::defer_lock), exclusive_(mutex, std::defer_lock) {
    if (mode == DataPathLocking::kShared) {
      shared_.lock();
    } else if (mode == DataPathLocking::kExclusive) {
      exclusive_.lock();
    }
  }

  DataPathLock(const DataPathLock&) = delete;
  DataPathLock& operator=(const DataPathLock&) = delete;

 private:
  std::shared_lock<WriterFirstMutex> shared_;
  std::unique_lock<WriterFirstMutex> exclusive_;
};

// A server's claim to its address. Taking the sockets over from a live one would
// split its clients between the two, and the memory of a second pool may not be
// there. It goes away with the process that holds it.
class AddressLock {
 public:
  explicit AddressLock(const std::string& socket_path) {
    std::string error;
    if (!EnsureParentDirectory(socket_path, &error)) throw std::runtime_error(error);
    const std::string path = socket_path + ".lock";
    // One that another user left can only be read, and in a sticky directory
    // O_CREAT fails on it.
    for (const int access : {O_RDWR, O_RDONLY, O_RDWR | O_CREAT}) {
      if ((fd_ = open(path.c_str(), access | O_CLOEXEC, 0644)) >= 0) break;
    }
    if (fd_ >= 0) (void)fchmod(fd_, 0644);  // whatever the umask; fails on another user's
    if (fd_ >= 0 && flock(fd_, LOCK_EX | LOCK_NB) == 0) return;
    error = "cannot lock " + path + " (" + std::strerror(errno) +
            "); is another server serving this address?";
    if (fd_ >= 0) close(fd_);
    throw std::runtime_error(error);
  }
  ~AddressLock() { close(fd_); }
  AddressLock(const AddressLock&) = delete;
  AddressLock& operator=(const AddressLock&) = delete;

 private:
  int fd_ = -1;
};

// Handles avoid resending key lists for each layer group. Eviction is safe because clients retry
// unknown handles with the full list.
// The fingerprint is the safety property. It is recorded when the handle is
// minted and checked on every use, so the handle cannot name a list other than
// the one it was minted for even if a caller confuses two of its own.
// Enable UMBP_KEY_HANDLE_DEBUG to measure otherwise transparent key-list retries.
bool KeyHandleDebugEnabled() {
  static const bool enabled = [] {
    const char* raw = std::getenv("UMBP_KEY_HANDLE_DEBUG");
    return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
  }();
  return enabled;
}

class KeyHandleTable {
 public:
  using Keys = std::shared_ptr<const std::vector<std::string>>;

  // Nullptr when the handle is not held, or is held for different keys.
  Keys Lookup(uint64_t handle, uint64_t fingerprint) {
    if (handle == 0) return nullptr;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(handle);
    if (it == entries_.end() || it->second.fingerprint != fingerprint) {
      ++misses_;
      MaybeReportLocked();
      return nullptr;
    }
    ++hits_;
    MaybeReportLocked();
    return it->second.keys;
  }

  // Zero when this table is remembering nothing, which the caller reads as
  // "do not offer a handle back". Handing one out that will never be found
  // would cost every later call an extra round trip to be told so.
  uint64_t Insert(Keys keys, uint64_t fingerprint) {
    const size_t capacity = Capacity();
    if (capacity == 0) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    // Never reused within a process, so a handle that is found is always the
    // list it was minted for; across processes the table starts empty, and the
    // fingerprint covers the rest.
    const uint64_t handle = next_++;
    ++mints_;
    while (held_.size() >= capacity) {
      // Random replacement avoids systematic LRU misses on repeated scans larger than the cache.
      const size_t victim = rng_() % held_.size();
      entries_.erase(held_[victim]);
      held_[victim] = held_.back();
      held_.pop_back();
    }
    entries_.emplace(handle, Entry{std::move(keys), fingerprint});
    held_.push_back(handle);
    return handle;
  }

 private:
  void MaybeReportLocked() {
    if (!KeyHandleDebugEnabled()) return;
    const uint64_t total = hits_ + misses_;
    if (total == 0 || total % kReportEvery != 0) return;
    MORI_UMBP_INFO(
        "[KeyHandleTable] ranged-get key handles: hits={} misses={} mints={} hit_rate={:.1f}% "
        "held={}",
        hits_, misses_, mints_, 100.0 * static_cast<double>(hits_) / static_cast<double>(total),
        entries_.size());
  }

  // Ranks share this table. At roughly 160 KiB per key list the 512-entry default costs about 80
  // MiB.
  static size_t Capacity() {
    static const size_t capacity = [] {
      size_t configured = 512;
      if (const char* raw = std::getenv("UMBP_KEY_HANDLE_CAPACITY")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(raw, &end, 10);
        if (end != raw && *end == '\0') configured = static_cast<size_t>(parsed);
      }
      return configured;
    }();
    return capacity;
  }

  static constexpr uint64_t kReportEvery = 512;

  struct Entry {
    Keys keys;
    uint64_t fingerprint;
  };

  std::mutex mu_;
  std::vector<uint64_t> held_;  // unordered: the victim is drawn, not aged
  std::unordered_map<uint64_t, Entry> entries_;
  // Only has to be uncorrelated with the callers' access order, so a fixed
  // seed is deliberate: it keeps a run reproducible.
  std::minstd_rand rng_{0x9e3779b9};
  uint64_t next_ = 1;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t mints_ = 0;
};

// Track fingerprints across handle changes so remints reveal client-side eviction even when the
// server sees no lookup miss.
// Reuse distance counts distinct intervening sets. An LRU of capacity C hits when the distance is
// less than C.
// Debug-only, and priced accordingly: the distance is a walk of a list bounded
// by kTrackedSets, paid per ranged get, against an RPC that already resolves a
// thousand keys. Nothing here runs when the env var is unset.
class KeyHandleStats {
 public:
  enum class Event { kHit, kMiss, kMint };

  void Observe(const std::string& client_id, uint64_t fingerprint, size_t key_count, Event event) {
    if (!KeyHandleDebugEnabled() || fingerprint == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    ClientState& state = clients_[client_id];
    switch (event) {
      case Event::kHit:
        ++state.hits;
        break;
      case Event::kMiss:
        ++state.misses;
        break;
      case Event::kMint:
        ++state.mints;
        break;
    }
    ++state.key_counts[key_count];

    auto seen = state.at.find(fingerprint);
    if (seen == state.at.end()) {
      ++state.first_sight;
    } else {
      ++state.reuse_bins[BinOf(
          static_cast<size_t>(std::distance(state.recency.begin(), seen->second)))];
      if (event == Event::kMint) ++state.reminted;
      state.recency.erase(seen->second);
      state.at.erase(seen);
    }
    state.recency.push_front(fingerprint);
    state.at[fingerprint] = state.recency.begin();
    if (state.recency.size() > kTrackedSets) {
      state.at.erase(state.recency.back());
      state.recency.pop_back();
    }
    state.tracked_max = std::max(state.tracked_max, state.recency.size());

    if (++events_ % kReportEvery == 0) ReportLocked();
  }

  void Report() {
    if (!KeyHandleDebugEnabled()) return;
    std::lock_guard<std::mutex> lock(mu_);
    ReportLocked();
  }

 private:
  // Bound the recency walk. Reuses beyond this window count as first sightings.
  static constexpr size_t kTrackedSets = 1024;
  static constexpr size_t kBins = 14;  // bin 0 = distance 0, bin i = [2^(i-1), 2^i)
  static constexpr uint64_t kReportEvery = 512;

  static size_t BinOf(size_t distance) {
    size_t bin = 0;
    while (distance > 0 && bin + 1 < kBins) {
      ++bin;
      distance >>= 1;
    }
    return bin;
  }

  struct ClientState {
    std::list<uint64_t> recency;  // MRU front, one entry per distinct key set
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> at;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t mints = 0;
    uint64_t reminted = 0;     // a set seen before, minted again: client-side thrash
    uint64_t first_sight = 0;  // new set or one evicted from the tracking window
    std::map<size_t, uint64_t> key_counts;
    std::array<uint64_t, kBins> reuse_bins{};
    size_t tracked_max = 0;
  };

  // Estimate the LRU hit fraction at each capacity using observed reuses.
  static constexpr size_t kCapacityProbes[] = {8, 16, 32, 64, 128, 256, 512, 1024};

  void ReportLocked() const {
    for (const auto& [client_id, state] : clients_) {
      const uint64_t reuses =
          std::accumulate(state.reuse_bins.begin(), state.reuse_bins.end(), uint64_t{0});
      const uint64_t lookups = state.hits + state.misses;
      MORI_UMBP_INFO(
          "[KeyHandleStats] client={} events={} hits={} misses={} mints={} remints={} "
          "first_sight={} distinct_tracked_max={} server_hit_rate={:.1f}%",
          client_id, state.hits + state.misses + state.mints, state.hits, state.misses, state.mints,
          state.reminted, state.first_sight, state.tracked_max,
          lookups == 0 ? 0.0
                       : 100.0 * static_cast<double>(state.hits) / static_cast<double>(lookups));

      std::string cdf;
      uint64_t cumulative = 0;
      size_t bin = 0;
      for (size_t capacity : kCapacityProbes) {
        // Bin i covers [2^(i-1), 2^i), so every bin below capacity is a reuse
        // an LRU of that capacity would still have been holding.
        while (bin < kBins && (bin == 0 || (size_t{1} << (bin - 1)) < capacity)) {
          cumulative += state.reuse_bins[bin];
          ++bin;
        }
        cdf += fmt::format(
            " <{}:{:.1f}%", capacity,
            reuses == 0 ? 0.0
                        : 100.0 * static_cast<double>(cumulative) / static_cast<double>(reuses));
      }
      MORI_UMBP_INFO("[KeyHandleStats] client={} reuses={} would-hit-at-capacity:{}", client_id,
                     reuses, cdf);

      // Different chunk sizes can produce several peaks.
      std::vector<std::pair<size_t, uint64_t>> counts(state.key_counts.begin(),
                                                      state.key_counts.end());
      std::sort(counts.begin(), counts.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      std::string histogram;
      for (size_t i = 0; i < counts.size() && i < 6; ++i) {
        histogram += fmt::format(" {}keys:{}", counts[i].first, counts[i].second);
      }
      MORI_UMBP_INFO("[KeyHandleStats] client={} distinct_batch_sizes={} top:{}", client_id,
                     state.key_counts.size(), histogram);
    }
  }

  std::mutex mu_;
  std::unordered_map<std::string, ClientState> clients_;
  uint64_t events_ = 0;
};

// The L1 pools' memory operations, with a fetch's copies issued through the
// HBM copy engine: the fragments one source device supplies go out as one
// plan, so the engine's gather kernel carries them in a single launch instead
// of one hipMemcpyAsync per fragment. On unless UMBP_L1_GATHER_COPY=0: the
// other path (`HipMemoryApi::CopyBatch`) keeps the copies off the GPUs'
// compute units, which the engine that owns the pools is running its model
// on, but takes far longer per fetch. Kept as a switch so the two can be
// measured against each other end to end.
class EngineL1MemoryApi final : public l1::MemoryApi {
 public:
  explicit EngineL1MemoryApi(std::shared_ptr<l1::MemoryApi> inner) : inner_(std::move(inner)) {}

  bool Allocate(int device, uint64_t bytes, void** base, l1::ExportedMemory* exported,
                std::string* error) override {
    return inner_->Allocate(device, bytes, base, exported, error);
  }
  void Free(int device, void* base, uint64_t bytes) override { inner_->Free(device, base, bytes); }
  bool Import(int device, const std::string& handle, uint64_t offset, void** base, void** mapped,
              std::string* error) override {
    return inner_->Import(device, handle, offset, base, mapped, error);
  }
  void Unimport(int device, void* mapped) override { inner_->Unimport(device, mapped); }
  bool Copy(int dst_device, void* dst, int src_device, const void* src, uint64_t bytes,
            std::string* error) override {
    return inner_->Copy(dst_device, dst, src_device, src, bytes, error);
  }
  bool Synchronize(int device, std::string* error) override {
    return inner_->Synchronize(device, error);
  }
  bool CopyBatch(int dst_device, const std::vector<Fragment>& fragments,
                 std::string* error) override {
    if (fragments.size() < 2) return inner_->CopyBatch(dst_device, fragments, error);
    // One plan per source device, over the span its fragments cover at each end.
    std::map<int, std::vector<size_t>> by_source;
    for (size_t i = 0; i < fragments.size(); ++i) by_source[fragments[i].src_device].push_back(i);
    std::vector<TransferPlan> plans;
    for (const auto& [src_device, indices] : by_source) {
      uintptr_t src_lo = UINTPTR_MAX, src_hi = 0, dst_lo = UINTPTR_MAX, dst_hi = 0;
      for (size_t i : indices) {
        const uintptr_t src = reinterpret_cast<uintptr_t>(fragments[i].src);
        const uintptr_t dst = reinterpret_cast<uintptr_t>(fragments[i].dst);
        src_lo = std::min(src_lo, src);
        src_hi = std::max(src_hi, src + fragments[i].bytes);
        dst_lo = std::min(dst_lo, dst);
        dst_hi = std::max(dst_hi, dst + fragments[i].bytes);
      }
      TransferPlan plan;
      plan.src = TransferRef::HostBytes(reinterpret_cast<void*>(src_lo), src_hi - src_lo,
                                        mori::io::MemoryLocationType::GPU, src_device);
      plan.dst = TransferRef::HostBytes(reinterpret_cast<void*>(dst_lo), dst_hi - dst_lo,
                                        mori::io::MemoryLocationType::GPU, dst_device);
      plan.dir = TransferDirection::kLocal;
      for (size_t i : indices) {
        plan.src_offsets.push_back(reinterpret_cast<uintptr_t>(fragments[i].src) - src_lo);
        plan.dst_offsets.push_back(reinterpret_cast<uintptr_t>(fragments[i].dst) - dst_lo);
        plan.sizes.push_back(fragments[i].bytes);
        plan.tags.push_back(i);
      }
      plans.push_back(std::move(plan));
    }
    std::vector<TransferFailure> failures;
    if (auto handle = engine_.Submit(std::move(plans))) handle->Wait(&failures);
    // A plan the gather kernel declines (128 KiB a fragment or more) is copied
    // with hipMemcpy. Between two devices that returns once the bytes have
    // landed; within one device it returns as soon as the copy is queued, so
    // those need the device synchronized before anything is handed on -- also
    // when another plan failed, since the caller then gives the slots up.
    std::string sync_error;
    const bool landed =
        by_source.count(dst_device) == 0 || inner_->Synchronize(dst_device, &sync_error);
    if (!failures.empty()) {
      *error = failures.front().message;
      return false;
    }
    if (!landed) {
      *error = sync_error;
      return false;
    }
    return true;
  }

 private:
  std::shared_ptr<l1::MemoryApi> inner_;
  HbmCopyEngine engine_;
};

std::shared_ptr<l1::MemoryApi> MakeL1MemoryApi(const std::string& fabric_kernel_path) {
  const char* kind = std::getenv("UMBP_L1_MEMORY_KIND");
  if (kind != nullptr && kind[0] != '\0' && std::strcmp(kind, "hip_ipc") != 0) {
    if (std::strcmp(kind, "hip_fabric") != 0)
      throw std::invalid_argument("UMBP_L1_MEMORY_KIND must be hip_ipc or hip_fabric");
    MORI_UMBP_INFO("[StandaloneServer] L1 fetch copies use native FABRIC");
    // Keep tracked completion and direct FABRIC copies: the gather wrapper
    // only implements the HIP IPC path and must not wrap this backend.
    return l1::MakeFabricMemoryApi(fabric_kernel_path);
  }
  std::shared_ptr<l1::MemoryApi> api = l1::MakeHipMemoryApi();
  const char* raw = std::getenv("UMBP_L1_GATHER_COPY");
  if (raw != nullptr && std::strcmp(raw, "0") == 0) return api;
  MORI_UMBP_INFO("[StandaloneServer] L1 fetch copies go through the HBM copy engine (gather)");
  return std::make_shared<EngineL1MemoryApi>(std::move(api));
}

// UMBP_L1_PEERS: the other servers' L1 addresses, in the order they are listed.
std::vector<std::string> L1PeerAddressesFromEnv() {
  std::vector<std::string> peers;
  const char* raw = std::getenv("UMBP_L1_PEERS");
  const std::string addresses = raw != nullptr ? raw : "";
  size_t start = 0;
  while (start < addresses.size()) {
    const size_t end = addresses.find(',', start);
    const std::string entry = addresses.substr(start, end - start);
    const size_t first = entry.find_first_not_of(" \t\r\n");
    if (first != std::string::npos) {
      peers.push_back(entry.substr(first, entry.find_last_not_of(" \t\r\n") - first + 1));
    }
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return peers;
}

bool EnvSwitchOn(const char* name) {
  const char* raw = std::getenv(name);
  return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
}

}  // namespace

class StandaloneServer::Impl final : public ::umbp::UMBPStandalone::Service {
  class MemoryImporter {
   public:
    virtual ~MemoryImporter() = default;
    virtual void Register(Impl& server, const ::umbp::RegisterMemoryRequest& request,
                          ::umbp::BoolResponse* response) = 0;
    virtual bool RegisterFd(Impl& server, int fd, const FdRegistrationMessage& msg,
                            const FdRegistrationGpu& gpu) = 0;
  };

  class RealMemoryImporter final : public MemoryImporter {
   public:
    void Register(Impl& server, const ::umbp::RegisterMemoryRequest& request,
                  ::umbp::BoolResponse* response) override {
      if (request.kind() == ::umbp::MEMORY_KIND_GPU_IPC ||
          request.kind() == ::umbp::MEMORY_KIND_GPU_DMABUF)
        server.RegisterGpuIpc(request, response);
      else if (request.kind() == ::umbp::MEMORY_KIND_HOST_SHM)
        server.ConfirmHostRegistration(request, response);
      else
        SetBool(response, false, "real server requires HOST_SHM, GPU_IPC or GPU_DMABUF memory");
    }
    bool RegisterFd(Impl& server, int fd, const FdRegistrationMessage& msg,
                    const FdRegistrationGpu& gpu) override {
      if (msg.version == kFdRegistrationGpuDmabufVersion)
        return server.StageGpuDmabuf(fd, msg, gpu);
      return server.RegisterRealFd(fd, msg);
    }
  };

  class VirtualMemoryImporter final : public MemoryImporter {
   public:
    void Register(Impl& server, const ::umbp::RegisterMemoryRequest& request,
                  ::umbp::BoolResponse* response) override {
      if (request.kind() == ::umbp::MEMORY_KIND_VIRTUAL)
        server.RegisterVirtualMemory(request, response);
      else
        SetBool(response, false, "sim server requires VIRTUAL memory");
    }
    bool RegisterFd(Impl&, int fd, const FdRegistrationMessage&,
                    const FdRegistrationGpu&) override {
      close(fd);
      return false;
    }
  };

 public:
  // NormalizeBackendConfig selects a DistributedClient even without a master.
  Impl(const UMBPConfig& config, std::string address)
      : address_(std::move(address)),
        fd_socket_path_(DeriveFdSocketPath(address_)),
        address_lock_(std::in_place, UnixPathFromGrpcAddress(address_)),
        backend_config_(config),
        client_(CreateUMBPClient(backend_config_)),
        // Only the SSD medium needs to serialize access to its staging arena.
        // ssd.enabled also defaults to true on DRAM servers.
        concurrent_backend_(BackendMedium(backend_config_) != UMBPMedium::SSD) {
    if (backend_config_.sim.enabled)
      memory_importer_ = std::make_unique<VirtualMemoryImporter>();
    else
      memory_importer_ = std::make_unique<RealMemoryImporter>();
  }

  ~Impl() override {
    Shutdown();
    // In this order, and here rather than as members go: the gRPC server
    // first, since its handlers call the L1 pools; then the pools, which give
    // their memory back to the store through client_mu_ while it still exists.
    server_.reset();
    l1_peer_server_.reset();
    l1_service_.reset();
    l1_peer_service_.reset();
    if (l1_master_) l1_master_->Stop();
    l1_manager_.reset();
    l1_master_.reset();
  }

  bool Start() {
    std::string error;
    const std::string grpc_path = UnixPathFromGrpcAddress(address_);
    if (!EnsureParentDirectory(fd_socket_path_, &error)) {
      MORI_UMBP_ERROR("[StandaloneServer] {}", error);
      return false;
    }
    unlink(grpc_path.c_str());
    unlink(fd_socket_path_.c_str());

    // Build one manager for the local engine and remote L1 control service.
    // Neither memory API initializes a GPU before an engine attaches a pool.
    try {
      auto api = MakeL1MemoryApi(backend_config_.distributed
                                     ? backend_config_.distributed->io_engine.fabric_kernel_path
                                     : UMBPIoEngineConfig{}.fabric_kernel_path);
      l1_fabric_ = api->SupportsFabric();
      l1_manager_ = std::make_shared<l1::PoolManager>(std::move(api));
      const std::vector<std::string> peer_addresses = L1PeerAddressesFromEnv();
      std::vector<std::shared_ptr<l1::PeerApi>> peers;
      for (const std::string& peer : peer_addresses) peers.push_back(l1::MakeL1Peer(peer));
      l1_manager_->ConfigurePeers(std::move(peers));
      PutStoreUnderL1Pools();
      ConnectL1Master(peer_addresses);
    } catch (const std::exception& exc) {
      MORI_UMBP_ERROR("[StandaloneServer] cannot configure L1 pools: {}", exc.what());
      return false;
    }

    if (!StartFdListener()) return false;

    grpc::ServerBuilder builder;
    ApplyGrpcLimits(&builder);
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MIN_POLLERS, 4);
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MAX_POLLERS, 32);

    int selected_port = 0;
    builder.AddListeningPort(address_, grpc::InsecureServerCredentials(), &selected_port);
    builder.RegisterService(this);
    l1_service_ = l1::MakeL1PoolService(l1_manager_);
    builder.RegisterService(l1_service_.get());
    mode_t old_umask = umask(0077);
    server_ = builder.BuildAndStart();
    umask(old_umask);
    if (!server_) {
      MORI_UMBP_ERROR("[StandaloneServer] failed to start gRPC server on {}", address_);
      StopFdListener();
      return false;
    }

    chmod(grpc_path.c_str(), 0600);
    if (const char* peer_address = std::getenv("UMBP_L1_PEER_ADDRESS");
        peer_address != nullptr && peer_address[0] != '\0') {
      // Export only L1 control RPCs over TCP. Both services refer to the same
      // pools, backing store and incarnation; there is no second pool manager.
      grpc::ServerBuilder peer_builder;
      ApplyGrpcLimits(&peer_builder);
      l1_peer_service_ = l1::MakeL1PoolService(l1_manager_);
      peer_builder.RegisterService(l1_peer_service_.get());
      int peer_port = 0;
      peer_builder.AddListeningPort(peer_address, grpc::InsecureServerCredentials(), &peer_port);
      l1_peer_server_ = peer_builder.BuildAndStart();
      if (!l1_peer_server_ || peer_port == 0) {
        MORI_UMBP_ERROR("[StandaloneServer] failed to start L1 peer server on {}", peer_address);
        Shutdown();
        return false;
      }
      MORI_UMBP_INFO("[StandaloneServer] L1 peer control listening on {}", peer_address);
    }
    MORI_UMBP_INFO("[StandaloneServer] listening grpc={} fd_socket={}", address_, fd_socket_path_);
    if (concurrent_backend_) {
      MORI_UMBP_INFO(
          "[StandaloneServer] data plane: concurrent reads and writes, unlocked lookups "
          "(medium={})",
          TierTypeName(ToTierType(BackendMedium(backend_config_))));
    } else {
      MORI_UMBP_INFO("[StandaloneServer] data plane: serialized reads (SSD medium)");
    }
    return true;
  }

  void Run() {
    if (server_) server_->Wait();
  }

  bool RetainsResources() const { return retain_resources_; }

  void Shutdown() {
    bool expected = false;
    if (!shutdown_.compare_exchange_strong(expected, true)) return;

    StopFdListener();
    // Reported here as well as periodically: a run that stops between two
    // round numbers would otherwise take its last, most-settled window of
    // measurements with it.
    key_handle_stats_.Report();
    // The gRPC shutdown below cancels calls that outlast its deadline, and a
    // cancelled data call looks failed to its client while the handler still
    // copies into the client's memory, which the client then reuses. Every
    // data call past its shutdown_ check holds client_mu_, and any later one
    // returns without touching memory, so taking it waits out the ones that
    // matter.
    client_mu_.lock();
    client_mu_.unlock();
    const auto deadline = std::chrono::system_clock::now() + ShutdownDeadline();
    if (l1_peer_server_) l1_peer_server_->Shutdown(deadline);
    if (server_) server_->Shutdown(deadline);
    UnregisterAllExternalIdentities();
    // The master hears that this server's pools hold nothing any more, while
    // they still do: what it left to other servers on their account is theirs
    // to write from here on.
    if (l1_master_) l1_master_->Stop();
    // The pools stop writing evicted content to the store before it closes.
    if (l1_manager_) l1_manager_->StopBackingStore();
    if (l1_manager_ && l1_manager_->HasPendingCopies()) {
      retain_resources_ = true;
      MORI_UMBP_ERROR(
          "[StandaloneServer] L1 copies have not drained; retaining pools, store client and "
          "all mappings until process exit");
      return;
    }
    if (l1_manager_ && client_) client_->SetLocalEvictionHooks(LocalEvictionHooks{});
    {
      std::unique_lock<WriterFirstMutex> lock(client_mu_);
      client_->Flush();
    }
    UnmapAll();
    {
      std::unique_lock<WriterFirstMutex> lock(client_mu_);
      client_->Close();
    }
    // The sockets belong to whoever holds the lock, and are gone before it
    // is released to the next server.
    unlink(UnixPathFromGrpcAddress(address_).c_str());
    unlink(fd_socket_path_.c_str());
    death_notice_.reset();
    address_lock_.reset();
  }

  grpc::Status Ping(grpc::ServerContext*, const ::umbp::Empty*,
                    ::umbp::PingResponse* response) override {
    response->set_ready(!shutdown_.load());
    response->set_deployment_mode(::umbp::STANDALONE_BACKEND_DISTRIBUTED);
    response->set_supports_ranged_io(client_->SupportsRangedIO());
    response->set_simulation(backend_config_.sim.enabled);
    return grpc::Status::OK;
  }

  static KeyClasses ClassesOf(const ::umbp::PutClasses& classes) {
    return KeyClasses{classes.pool(),
                      {classes.tags().begin(), classes.tags().end()},
                      {classes.labels().begin(), classes.labels().end()}};
  }

  grpc::Status Put(grpc::ServerContext*, const ::umbp::PutRequest* request,
                   ::umbp::BoolResponse* response) override {
    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    uintptr_t ptr = 0;
    if (!ResolveRange(memory, request->region_base(), request->shm_offset(), request->size(),
                      &ptr)) {
      SetBool(response, false, "unregistered or out-of-range shm buffer");
      FlagUnknownClient(memory, {request->region_base()}, response);
      return grpc::Status::OK;
    }
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    SetBool(response, client_->Put(request->key(), ptr, static_cast<size_t>(request->size()),
                                   ClassesOf(request->classes())));
    return grpc::Status::OK;
  }

  grpc::Status Get(grpc::ServerContext*, const ::umbp::GetRequest* request,
                   ::umbp::BoolResponse* response) override {
    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    uintptr_t ptr = 0;
    if (!ResolveRange(memory, request->region_base(), request->shm_offset(), request->size(),
                      &ptr)) {
      SetBool(response, false, "unregistered or out-of-range shm buffer");
      FlagUnknownClient(memory, {request->region_base()}, response);
      return grpc::Status::OK;
    }
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    SetBool(response, client_->Get(request->key(), ptr, static_cast<size_t>(request->size())));
    return grpc::Status::OK;
  }

  grpc::Status BatchPut(grpc::ServerContext*, const ::umbp::BatchDataRequest* request,
                        ::umbp::BatchBoolResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<size_t> sizes = Sizes(*request);
    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    std::vector<uintptr_t> ptrs;
    if (!ResolveBatch(memory, *request, &ptrs)) {
      FillFalse(request->keys_size(), response);
      FlagUnknownClient(memory, request->region_bases(), response);
      return grpc::Status::OK;
    }
    if (shutdown_.load()) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }
    std::vector<KvMetadataPin> metadata;
    if (LacksKvIndexer(*request, response)) return grpc::Status::OK;
    auto metadata_status = PrepareKvMetadata(request->kv_blocks(), metadata);
    if (!metadata_status.ok()) return metadata_status;
    FillResults(client_->BatchPut(keys, ptrs, sizes, ClassesOf(request->classes())), response);
    return grpc::Status::OK;
  }

  grpc::Status BatchPutRanges(grpc::ServerContext*, const ::umbp::BatchRangeDataRequest* request,
                              ::umbp::BatchBoolResponse* response) override {
    size_t total_ranges = 0;
    if (!ValidateRangeRequest(*request, /*put=*/true, request->keys_size(), &total_ranges)) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }

    std::vector<RangeQuery> queries;
    queries.reserve(total_ranges);
    for (size_t i = 0; i < total_ranges; ++i) {
      queries.push_back({request->region_bases(static_cast<int>(i)),
                         request->shm_offsets(static_cast<int>(i)),
                         request->sizes(static_cast<int>(i))});
    }

    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    std::vector<uintptr_t> flat_ptrs;
    if (!ResolveRanges(memory, queries, &flat_ptrs, /*allow_zero=*/true) || shutdown_.load()) {
      FillFalse(request->keys_size(), response);
      FlagUnknownClient(memory, request->region_bases(), response);
      return grpc::Status::OK;
    }

    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<size_t> object_sizes;
    object_sizes.reserve(keys.size());
    for (uint64_t size : request->object_sizes()) object_sizes.push_back(static_cast<size_t>(size));
    std::vector<std::vector<uintptr_t>> ptrs(keys.size());
    std::vector<std::vector<size_t>> sizes(keys.size());
    std::vector<std::vector<size_t>> offsets(keys.size());
    size_t cursor = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
      const size_t count = request->range_counts(static_cast<int>(i));
      ptrs[i].reserve(count);
      sizes[i].reserve(count);
      offsets[i].reserve(count);
      for (size_t j = 0; j < count; ++j, ++cursor) {
        ptrs[i].push_back(flat_ptrs[cursor]);
        sizes[i].push_back(static_cast<size_t>(request->sizes(static_cast<int>(cursor))));
        offsets[i].push_back(
            static_cast<size_t>(request->object_offsets(static_cast<int>(cursor))));
      }
    }
    std::vector<KvMetadataPin> metadata;
    if (LacksKvIndexer(*request, response)) return grpc::Status::OK;
    auto metadata_status = PrepareKvMetadata(request->kv_blocks(), metadata);
    if (!metadata_status.ok()) return metadata_status;
    FillResults(client_->BatchPutRanges(keys, object_sizes, ptrs, sizes, offsets,
                                        ClassesOf(request->classes())),
                response);
    return grpc::Status::OK;
  }

  grpc::Status BatchPutWithDepth(grpc::ServerContext*,
                                 const ::umbp::BatchDataWithDepthRequest* request,
                                 ::umbp::BatchBoolResponse* response) override {
    // region_bases is optional for legacy single-region callers; when present it
    // must be parallel to keys.
    const bool has_region_bases = request->region_bases_size() > 0;
    if (request->keys_size() != request->shm_offsets_size() ||
        request->keys_size() != request->sizes_size() ||
        (has_region_bases && request->keys_size() != request->region_bases_size())) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<size_t> sizes;
    sizes.reserve(request->sizes_size());
    for (uint64_t size : request->sizes()) sizes.push_back(static_cast<size_t>(size));
    std::vector<int> depths(request->depths().begin(), request->depths().end());
    std::vector<RangeQuery> queries;
    queries.reserve(request->keys_size());
    for (int i = 0; i < request->keys_size(); ++i) {
      queries.push_back({has_region_bases ? request->region_bases(i) : 0, request->shm_offsets(i),
                         request->sizes(i)});
    }

    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    std::vector<uintptr_t> ptrs;
    if (!ResolveRanges(memory, queries, &ptrs, /*allow_zero=*/false)) {
      FillFalse(request->keys_size(), response);
      FlagUnknownClient(memory, request->region_bases(), response);
      return grpc::Status::OK;
    }
    if (shutdown_.load()) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }
    std::vector<KvMetadataPin> metadata;
    if (LacksKvIndexer(*request, response)) return grpc::Status::OK;
    auto metadata_status = PrepareKvMetadata(request->kv_blocks(), metadata);
    if (!metadata_status.ok()) return metadata_status;
    FillResults(
        client_->BatchPutWithDepth(keys, ptrs, sizes, depths, ClassesOf(request->classes())),
        response);
    return grpc::Status::OK;
  }

  grpc::Status BatchGet(grpc::ServerContext*, const ::umbp::BatchDataRequest* request,
                        ::umbp::BatchBoolResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<size_t> sizes = Sizes(*request);
    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    std::vector<uintptr_t> ptrs;
    if (!ResolveBatch(memory, *request, &ptrs)) {
      FillFalse(request->keys_size(), response);
      FlagUnknownClient(memory, request->region_bases(), response);
      return grpc::Status::OK;
    }
    if (shutdown_.load()) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }
    FillResults(client_->BatchGet(keys, ptrs, sizes), response);
    return grpc::Status::OK;
  }

  grpc::Status BatchGetRanges(grpc::ServerContext*, const ::umbp::BatchRangeDataRequest* request,
                              ::umbp::BatchBoolResponse* response) override {
    // The key list either rides on the request or is one the server was asked
    // to remember on an earlier call. A handle it no longer holds is not an
    // error -- say so, and the caller repeats the call carrying its keys.
    KeyHandleTable::Keys keys;
    if (request->key_handle() != 0) {
      if (request->keys_size() != 0) {
        FillFalse(request->keys_size(), response);
        return grpc::Status::OK;
      }
      keys = key_handles_.Lookup(request->key_handle(), request->key_fingerprint());
      // Counted before the early return: a handle the table has dropped is
      // exactly the event worth measuring, and range_counts still says how
      // many keys the request was about even when they did not travel.
      key_handle_stats_.Observe(
          request->client_id(), request->key_fingerprint(),
          static_cast<size_t>(request->range_counts_size()),
          keys == nullptr ? KeyHandleStats::Event::kMiss : KeyHandleStats::Event::kHit);
      if (keys == nullptr) {
        response->set_key_handle_unknown(true);
        return grpc::Status::OK;
      }
    } else {
      auto owned = std::make_shared<std::vector<std::string>>(request->keys().begin(),
                                                              request->keys().end());
      // A zero fingerprint means the caller does not intend to come back, so
      // there is nothing to remember for it.
      if (request->key_fingerprint() != 0) {
        response->set_key_handle(key_handles_.Insert(owned, request->key_fingerprint()));
      }
      key_handle_stats_.Observe(request->client_id(), request->key_fingerprint(), owned->size(),
                                KeyHandleStats::Event::kMint);
      keys = std::move(owned);
    }

    const size_t key_count = keys->size();
    size_t total_ranges = 0;
    if (!ValidateRangeRequest(*request, /*put=*/false, key_count, &total_ranges)) {
      FillFalse(static_cast<int>(key_count), response);
      return grpc::Status::OK;
    }

    std::vector<RangeQuery> queries;
    queries.reserve(total_ranges);
    for (size_t i = 0; i < total_ranges; ++i) {
      queries.push_back({request->region_bases(static_cast<int>(i)),
                         request->shm_offsets(static_cast<int>(i)),
                         request->sizes(static_cast<int>(i))});
    }

    DataPathLock lock(client_mu_, DataLocking());
    const MemoryInUse memory = Use(request->client_id());
    std::vector<uintptr_t> flat_ptrs;
    if (!ResolveRanges(memory, queries, &flat_ptrs, /*allow_zero=*/true) || shutdown_.load()) {
      FillFalse(static_cast<int>(key_count), response);
      FlagUnknownClient(memory, request->region_bases(), response);
      return grpc::Status::OK;
    }

    std::vector<std::vector<uintptr_t>> ptrs(key_count);
    std::vector<std::vector<size_t>> sizes(key_count);
    std::vector<std::vector<size_t>> offsets(key_count);
    size_t cursor = 0;
    for (size_t i = 0; i < key_count; ++i) {
      const size_t count = request->range_counts(static_cast<int>(i));
      ptrs[i].reserve(count);
      sizes[i].reserve(count);
      offsets[i].reserve(count);
      for (size_t j = 0; j < count; ++j, ++cursor) {
        ptrs[i].push_back(flat_ptrs[cursor]);
        sizes[i].push_back(static_cast<size_t>(request->sizes(static_cast<int>(cursor))));
        offsets[i].push_back(
            static_cast<size_t>(request->object_offsets(static_cast<int>(cursor))));
      }
    }
    FillResults(client_->BatchGetRanges(*keys, ptrs, sizes, offsets), response);
    return grpc::Status::OK;
  }

  grpc::Status Exists(grpc::ServerContext*, const ::umbp::KeyRequest* request,
                      ::umbp::BoolResponse* response) override {
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    SetBool(response, client_->Exists(request->key()));
    return grpc::Status::OK;
  }

  grpc::Status BatchExists(grpc::ServerContext*, const ::umbp::BatchKeysRequest* request,
                           ::umbp::BatchBoolResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      FillFalse(request->keys_size(), response);
      return grpc::Status::OK;
    }
    FillResults(client_->BatchExists(keys), response);
    return grpc::Status::OK;
  }

  grpc::Status BatchExistsConsecutive(grpc::ServerContext*, const ::umbp::BatchKeysRequest* request,
                                      ::umbp::CountResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      response->set_count(0);
      return grpc::Status::OK;
    }
    response->set_count(client_->BatchExistsConsecutive(keys));
    return grpc::Status::OK;
  }

  grpc::Status ConfigureKvIndexer(grpc::ServerContext*,
                                  const ::umbp::StandaloneKvIndexerConfig* request,
                                  ::umbp::BoolResponse* response) override {
    std::unique_lock<WriterFirstMutex> lock(client_mu_);
    if (shutdown_) return {grpc::StatusCode::UNAVAILABLE, "server is shutting down"};
    try {
      KvIndexerConfig config{
          request->endpoint(), request->dram_pool_id(), request->timeout_ms(), {}};
      if (request->has_repair_interval_ms())
        config.repair_interval_ms = request->repair_interval_ms();
      client_->ConfigureKvIndexer(config);
      kv_indexer_configured_ = true;
      response->set_supports_kv_metadata(true);
      SetBool(response, true);
    } catch (const std::exception& error) {
      SetBool(response, false, error.what());
    }
    return grpc::Status::OK;
  }

  // A client sends metadata only once it has configured the KV Indexer. If not
  // with this server, then with an earlier server process.
  template <typename Request>
  bool LacksKvIndexer(const Request& request, ::umbp::BatchBoolResponse* response) const {
    if (request.kv_blocks().empty() || kv_indexer_configured_) return false;
    FillFalse(request.keys_size(), response);
    response->set_client_unknown(true);
    return true;
  }

  KvMetadataPin RegisterKvMetadata(const ::umbp::StandaloneKvBlock& request) {
    KvBlockMetadata block{request.hash(), std::nullopt, request.block_size(), {}};
    if (request.has_parent()) block.parent = request.parent();
    for (const auto& component : request.components()) {
      if (!block.component_keys
               .emplace(component.component(),
                        std::vector<std::string>(component.keys().begin(), component.keys().end()))
               .second)
        throw std::invalid_argument("duplicate KV component");
    }
    return client_->RegisterKvBlock(block);
  }

  grpc::Status PrepareKvMetadata(
      const google::protobuf::RepeatedPtrField<::umbp::StandaloneKvBlock>& blocks,
      std::vector<KvMetadataPin>& pins) {
    try {
      for (const auto& block : blocks) pins.push_back(RegisterKvMetadata(block));
      return grpc::Status::OK;
    } catch (const std::exception& error) {
      return {grpc::StatusCode::INVALID_ARGUMENT, error.what()};
    }
  }

  grpc::Status BatchPrefetch(grpc::ServerContext*, const ::umbp::BatchKeysRequest* request,
                             ::umbp::CountResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    DataPathLock lock(client_mu_, LookupLocking());
    response->set_count(shutdown_.load() ? 0 : client_->BatchPrefetch(keys));
    return grpc::Status::OK;
  }

  // A lookup in all but name: it moves recency, never bytes, and dereferences
  // no caller memory, so it takes the lookup lock.
  grpc::Status BatchTouch(grpc::ServerContext*, const ::umbp::BatchKeysRequest* request,
                          ::umbp::CountResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      response->set_count(0);
      return grpc::Status::OK;
    }
    response->set_count(client_->BatchTouch(keys));
    return grpc::Status::OK;
  }

  // Frees bytes, so it locks as the writers do.
  grpc::Status BatchRemove(grpc::ServerContext*, const ::umbp::BatchKeysRequest* request,
                           ::umbp::CountResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    DataPathLock lock(client_mu_, DataLocking());
    if (shutdown_.load()) {
      response->set_count(0);
      return grpc::Status::OK;
    }
    response->set_count(client_->BatchRemove(keys));
    return grpc::Status::OK;
  }

  grpc::Status BatchSetKeyClass(grpc::ServerContext*, const ::umbp::KeyClassRequest* request,
                                ::umbp::CountResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<uint32_t> tags(request->tags().begin(), request->tags().end());
    std::vector<uint64_t> labels(request->labels().begin(), request->labels().end());
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      response->set_count(0);
      return grpc::Status::OK;
    }
    response->set_count(client_->BatchSetKeyClass(request->pool(), keys, tags, labels));
    return grpc::Status::OK;
  }

  // The listing takes the data-path lock and the rules lock one slice at a
  // time and sleeps between two slices, so a put or a get waits for one slice
  // at most, however many objects there are.
  grpc::Status ListPoolObjects(grpc::ServerContext*, const ::umbp::PoolObjectsRequest* request,
                               ::umbp::PoolObjectsResponse* response) override {
    constexpr uint32_t kDefaultObjects = 16384, kMaxObjects = 65536;  // 2 MiB of records at most
    constexpr uint32_t kDefaultSliceUs = 20, kMaxGapUs = 100000;
    const uint32_t wanted = std::min(
        request->max_objects() == 0 ? kDefaultObjects : request->max_objects(), kMaxObjects);
    const uint32_t slice_us = request->slice_us() == 0 ? kDefaultSliceUs : request->slice_us();
    const auto gap = std::chrono::microseconds(std::min(request->gap_us(), kMaxGapUs));
    PoolObjectPage page;
    uint64_t cursor = request->cursor(), epoch = request->epoch();
    bool restarted = false;
    while (true) {
      const size_t listed = page.records.size() / sizeof(PoolObjectRecord);
      if (page.done || listed >= wanted) break;
      {
        DataPathLock lock(client_mu_, LookupLocking());
        // Not "no pool rules": a listing that runs into the shutdown must not read as an
        // older server, nor go on asking for a page that will not come.
        if (shutdown_.load()) {
          return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the store is shutting down");
        }
        if (!client_->ListPoolObjects(cursor, epoch, wanted - static_cast<uint32_t>(listed),
                                      slice_us, 0, &page)) {
          if (shutdown_.load()) {
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the store is shutting down");
          }
          return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "no pool rules on this node");
        }
      }
      restarted = restarted || page.restarted;
      cursor = page.cursor;
      epoch = page.epoch;
      if (!page.done) std::this_thread::sleep_for(gap);
    }
    response->set_records(std::move(page.records));
    response->set_cursor(cursor);
    response->set_epoch(epoch);
    response->set_done(page.done);
    response->set_restarted(restarted);
    for (const auto& pool : page.pools) response->add_pools(pool);
    response->set_now_unix_s(page.now_unix_s);
    response->set_max_hold_ns(page.max_hold_ns);
    response->set_slices(page.slices);
    return grpc::Status::OK;
  }

  grpc::Status SetPoolRules(grpc::ServerContext*, const ::umbp::PoolRulesRequest* request,
                            ::umbp::BoolResponse* response) override {
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      response->set_ok(false);
      response->set_error("the server is shutting down");
      return grpc::Status::OK;
    }
    std::string error;
    response->set_ok(client_->SetPoolRules(request->pool(), request->table_json(), &error));
    response->set_error(error);
    return grpc::Status::OK;
  }

  grpc::Status GetPoolRulesState(grpc::ServerContext*, const ::umbp::Empty*,
                                 ::umbp::PoolRulesStateResponse* response) override {
    DataPathLock lock(client_mu_, LookupLocking());
    if (!shutdown_.load()) response->set_json(client_->GetPoolRulesState());
    return grpc::Status::OK;
  }

  grpc::Status SetEvictionWatermarks(grpc::ServerContext*,
                                     const ::umbp::EvictionWatermarksRequest* request,
                                     ::umbp::BoolResponse* response) override {
    DataPathLock lock(client_mu_, LookupLocking());
    if (shutdown_.load()) {
      response->set_ok(false);
      response->set_error("the server is shutting down");
      return grpc::Status::OK;
    }
    std::string error;
    response->set_ok(client_->SetEvictionWatermarks(request->tier(), request->high_watermark(),
                                                    request->low_watermark(), &error));
    response->set_error(error);
    return grpc::Status::OK;
  }

  grpc::Status Clear(grpc::ServerContext*, const ::umbp::Empty*,
                     ::umbp::BoolResponse* response) override {
    std::unique_lock<WriterFirstMutex> lock(client_mu_);
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    SetBool(response, client_->Clear());
    return grpc::Status::OK;
  }

  grpc::Status Flush(grpc::ServerContext*, const ::umbp::Empty*,
                     ::umbp::BoolResponse* response) override {
    // Flush copies no data, so it doesn't need to wait for the reads and writes in flight.
    DataPathLock lock(client_mu_, DataLocking());
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    SetBool(response, client_->Flush());
    return grpc::Status::OK;
  }

  grpc::Status RegisterMemory(grpc::ServerContext*, const ::umbp::RegisterMemoryRequest* request,
                              ::umbp::BoolResponse* response) override {
    if (shutdown_.load()) {
      SetBool(response, false, "server is shutting down");
      return grpc::Status::OK;
    }
    std::lock_guard<std::mutex> lifecycle_lock(external_identity_lifecycle_mu_);
    if (gone_.count(request->client_id())) {
      SetBool(response, false, "the client has exited");
      return grpc::Status::OK;
    }
    memory_importer_->Register(*this, *request, response);
    if (response->ok() && !EnsureExternalIdentity(*request)) {
      MORI_UMBP_WARN(
          "[StandaloneServer] external-KV identity registration failed for client_id={} "
          "worker_node_id={}; continuing with core memory registration",
          request->client_id(), request->worker_node_id());
    }
    return grpc::Status::OK;
  }

  grpc::Status DeregisterMemory(grpc::ServerContext*,
                                const ::umbp::DeregisterMemoryRequest* request,
                                ::umbp::Empty*) override {
    ReleaseClient(request->client_id());
    return grpc::Status::OK;
  }

  grpc::Status ReportExternalKvBlocks(grpc::ServerContext*,
                                      const ::umbp::StandaloneExternalKvMutationRequest* request,
                                      ::umbp::BoolResponse* response) override {
    auto identity = GetExternalIdentity(request->client_id());
    if (!identity) {
      SetBool(response, false, "external-KV identity is not registered for client_id");
      FlagUnknownClient(Use(request->client_id()), {}, response);
      return grpc::Status::OK;
    }
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    SetBool(response, identity->ReportExternalKvBlocks(hashes, TierFromProto(request->tier())));
    return grpc::Status::OK;
  }

  grpc::Status RevokeExternalKvBlocks(grpc::ServerContext*,
                                      const ::umbp::StandaloneExternalKvMutationRequest* request,
                                      ::umbp::BoolResponse* response) override {
    auto identity = GetExternalIdentity(request->client_id());
    if (!identity) {
      SetBool(response, false, "external-KV identity is not registered for client_id");
      FlagUnknownClient(Use(request->client_id()), {}, response);
      return grpc::Status::OK;
    }
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    SetBool(response, identity->RevokeExternalKvBlocks(hashes, TierFromProto(request->tier())));
    return grpc::Status::OK;
  }

  grpc::Status RevokeAllExternalKvBlocksAtTier(
      grpc::ServerContext*, const ::umbp::StandaloneExternalKvTierRequest* request,
      ::umbp::BoolResponse* response) override {
    auto identity = GetExternalIdentity(request->client_id());
    if (!identity) {
      SetBool(response, false, "external-KV identity is not registered for client_id");
      FlagUnknownClient(Use(request->client_id()), {}, response);
      return grpc::Status::OK;
    }
    SetBool(response, identity->RevokeAllExternalKvBlocksAtTier(TierFromProto(request->tier())));
    return grpc::Status::OK;
  }

  grpc::Status MatchExternalKv(grpc::ServerContext*,
                               const ::umbp::StandaloneMatchExternalKvRequest* request,
                               ::umbp::StandaloneMatchExternalKvResponse* response) override {
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    std::vector<IUMBPClient::ExternalKvMatch> matches;
    if (auto identity = GetExternalIdentity(request->client_id())) {
      matches = identity->MatchExternalKv(hashes, request->count_as_hit());
    } else {
      DataPathLock lock(client_mu_, DataLocking());
      if (!shutdown_.load()) matches = client_->MatchExternalKv(hashes, request->count_as_hit());
    }
    FillExternalKvMatches(matches, response);
    return grpc::Status::OK;
  }

  grpc::Status GetExternalKvHitCounts(
      grpc::ServerContext*, const ::umbp::StandaloneExternalKvHitCountsRequest* request,
      ::umbp::StandaloneExternalKvHitCountsResponse* response) override {
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    std::vector<IUMBPClient::ExternalKvHitCountEntry> entries;
    if (auto identity = GetExternalIdentity(request->client_id())) {
      entries = identity->GetExternalKvHitCounts(hashes);
    } else {
      DataPathLock lock(client_mu_, DataLocking());
      if (!shutdown_.load()) entries = client_->GetExternalKvHitCounts(hashes);
    }
    FillExternalKvHitCounts(entries, response);
    return grpc::Status::OK;
  }

 private:
  enum class MemoryKind { kHostShm, kGpuIpc, kVirtual };

  struct RegisteredMemory {
    void* base = nullptr;
    uint64_t worker_base = 0;
    uint64_t size = 0;
    MemoryKind kind = MemoryKind::kHostShm;
    int device_id = -1;
    uint64_t alloc_base = 0;
    std::string ipc_handle;
    std::string client_id;
  };

  // What one client registered.
  struct ClientMemory {
    std::shared_mutex in_use;               // shared by the data calls that use it
    std::vector<RegisteredMemory> regions;  // changes only when no data call does
  };

  // A client's memory, which stays registered and mapped for as long as this is held.
  // Empty if the client has none.  In this order: the lock is in the memory, and goes first.
  struct MemoryInUse {
    std::shared_ptr<ClientMemory> client;
    std::shared_lock<std::shared_mutex> lock;
  };

  struct RangeQuery {
    uint64_t region_base = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
  };

  // An address names an allocation only until it is freed: the next
  // allocation of the same size comes back at the same address, while a
  // mapping of the freed one still reads the old memory. The IPC handle is
  // what tells the two apart.
  struct IpcKey {
    std::string client_id;
    int device_id = -1;
    uint64_t alloc_base = 0;
    std::string ipc_handle;

    bool operator<(const IpcKey& other) const {
      return std::tie(client_id, device_id, alloc_base, ipc_handle) <
             std::tie(other.client_id, other.device_id, other.alloc_base, other.ipc_handle);
    }
  };

  struct IpcMapping {
    void* base = nullptr;
    size_t refcount = 0;
    bool gem = false;  // HipGemImport'ed dma-buf, not hipIpcOpenMemHandle'd
  };

  // Serialize backing-store calls against client shutdown. Memory removal must still release
  // existing registrations.
  class L1Store final : public l1::BackingStore {
   public:
    explicit L1Store(Impl* server)
        : server_(server),
          inner_(MakeL1BackingStore(server->client_.get(), mori::io::MemoryLocationType::GPU,
                                    server->l1_fabric_ ? MemoryRegistration::kPinned
                                                       : MemoryRegistration::kLocalCopyOnly)) {}

    bool AddMemory(void* base, uint64_t bytes, int device, std::string* error,
                   const l1::ExternalMemory* external = nullptr) override {
      Stage stage(this, kRegister);
      std::unique_lock<WriterFirstMutex> lock(server_->client_mu_);
      stage.Entered();
      if (server_->shutdown_.load()) {
        *error = "the server is shutting down";
        return false;
      }
      return inner_->AddMemory(base, bytes, device, error, external);
    }
    void RemoveMemory(void* base) override {
      Stage stage(this, kRegister);
      std::unique_lock<WriterFirstMutex> lock(server_->client_mu_);
      stage.Entered();
      inner_->RemoveMemory(base);
    }
    std::vector<bool> Write(const std::string& space, const std::vector<Block>& blocks) override {
      Stage stage(this, kWrite);
      DataPathLock lock(server_->client_mu_, server_->DataLocking());
      stage.Entered();
      if (server_->shutdown_.load()) return std::vector<bool>(blocks.size(), false);
      return inner_->Write(space, blocks);
    }
    std::vector<bool> Read(const std::string& space, const std::vector<Block>& blocks) override {
      Stage stage(this, kRead);
      DataPathLock lock(server_->client_mu_, server_->DataLocking());
      stage.Entered();
      if (server_->shutdown_.load()) return std::vector<bool>(blocks.size(), false);
      return inner_->Read(space, blocks);
    }
    std::vector<bool> Contains(const std::string& space,
                               const std::vector<std::string>& keys) override {
      Stage stage(this, kLookup);
      DataPathLock lock(server_->client_mu_, server_->LookupLocking());
      stage.Entered();
      if (server_->shutdown_.load()) return std::vector<bool>(keys.size(), false);
      return inner_->Contains(space, keys);
    }
    std::vector<bool> Lookup(const std::string& space,
                             const std::vector<std::string>& keys) override {
      Stage stage(this, kLookup);
      DataPathLock lock(server_->client_mu_, server_->LookupLocking());
      stage.Entered();
      if (server_->shutdown_.load()) return std::vector<bool>(keys.size(), false);
      return inner_->Lookup(space, keys);
    }
    // Load and remove: the store gives up keys a pool has just loaded. Taken
    // as a write is: it changes what the store holds.
    std::vector<bool> Remove(const std::string& space,
                             const std::vector<std::string>& keys) override {
      Stage stage(this, kWrite);
      DataPathLock lock(server_->client_mu_, server_->DataLocking());
      stage.Entered();
      if (server_->shutdown_.load()) return std::vector<bool>(keys.size(), false);
      return inner_->Remove(space, keys);
    }

    // Distinguish calls waiting for client_mu_ from calls already inside the store.
    std::string Describe() override {
      static const char* const kNames[kKinds] = {"write", "read", "lookup", "register"};
      std::string waiting;
      std::string inside;
      for (int kind = 0; kind < kKinds; ++kind) {
        const int at_lock = waiting_[kind].load(std::memory_order_relaxed);
        const int in_store = inside_[kind].load(std::memory_order_relaxed);
        if (at_lock != 0) {
          waiting += (waiting.empty() ? "" : ", ") + std::to_string(at_lock) + " " + kNames[kind];
        }
        if (in_store != 0) {
          inside += (inside.empty() ? "" : ", ") + std::to_string(in_store) + " " + kNames[kind];
        }
      }
      return "waiting for client_mu_: " + (waiting.empty() ? std::string("none") : waiting) +
             "; inside the store: " + (inside.empty() ? std::string("none") : inside);
    }

   private:
    enum Kind { kWrite, kRead, kLookup, kRegister, kKinds };

    // Counts a call as waiting for client_mu_ until `Entered`, then as inside
    // the store, and says so when the wait was a long one.
    class Stage {
     public:
      Stage(L1Store* store, Kind kind)
          : store_(store), kind_(kind), started_(std::chrono::steady_clock::now()) {
        store_->waiting_[kind_].fetch_add(1, std::memory_order_relaxed);
      }
      void Entered() {
        store_->waiting_[kind_].fetch_sub(1, std::memory_order_relaxed);
        store_->inside_[kind_].fetch_add(1, std::memory_order_relaxed);
        entered_ = true;
        const double waited =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
        if (waited >= 1.0) {
          static const char* const kNames[kKinds] = {"write", "read", "lookup", "register"};
          MORI_UMBP_WARN("[StandaloneServer] an L1 store {} waited {:.3f} s for client_mu_",
                         kNames[kind_], waited);
        }
      }
      ~Stage() {
        (entered_ ? store_->inside_ : store_->waiting_)[kind_].fetch_sub(1,
                                                                         std::memory_order_relaxed);
      }
      Stage(const Stage&) = delete;
      Stage& operator=(const Stage&) = delete;

     private:
      L1Store* const store_;
      const Kind kind_;
      const std::chrono::steady_clock::time_point started_;
      bool entered_ = false;
    };

    Impl* const server_;
    const std::shared_ptr<l1::BackingStore> inner_;
    std::atomic<int> waiting_[kKinds] = {};
    std::atomic<int> inside_[kKinds] = {};
  };

  // UMBP_L1_DRAM_STORE=1: what the L1 pools evict goes to this server's store,
  // and comes back from it. Off by default; how much the store holds, and
  // where, is the store's own configuration (UMBP_DRAM_CAPACITY and the rest).
  void PutStoreUnderL1Pools() {
    if (!EnvSwitchOn("UMBP_L1_DRAM_STORE")) return;
    if (backend_config_.sim.enabled) {
      MORI_UMBP_ERROR(
          "[StandaloneServer] UMBP_L1_DRAM_STORE needs a real store in this server; the L1 "
          "pools keep no evicted content");
      return;
    }
    if (BackendMedium(backend_config_) != UMBPMedium::DRAM) {
      MORI_UMBP_ERROR(
          "[StandaloneServer] UMBP_L1_DRAM_STORE needs this server's store on the DRAM medium "
          "(it is on {}); the L1 pools keep no evicted content",
          TierTypeName(ToTierType(BackendMedium(backend_config_))));
      return;
    }
    const bool has_master = backend_config_.distributed.has_value() &&
                            !backend_config_.distributed->master_config.master_address.empty();
    const bool direct_fabric =
        l1_fabric_ && has_master &&
        backend_config_.distributed->io_engine.mode == UMBPTransferMode::kFabricStrict;
    if (has_master && !direct_fabric && !client_->SupportsRangedIO()) {
      MORI_UMBP_WARN(
          "[StandaloneServer] UMBP_L1_DRAM_STORE with a master and no ranged scratch arena: an "
          "evicted L1 slot the master routes to another node cannot be sent and is lost");
    }
    l1::BackingStoreOptions options = l1::BackingStoreOptionsFromEnv();
    // Without a master the store is this node's own DRAM: no peer server
    // writes to it or reads from it, so no last copy is left to a peer or
    // taken over from one (UMBP_L1_PEER_LAST_COPY).
    options.store_shared = has_master;
    l1_manager_->SetBackingStore(std::make_shared<L1Store>(this), options);
    // The store evicts on its own: the pools hear what it drops, and name the
    // keys they still hold for it to drop first.
    const bool told = ConnectL1StoreEviction(client_.get(), l1_manager_);
    MORI_UMBP_INFO("[StandaloneServer] this server's store {} the L1 pools what it evicts",
                   told ? "tells" : "cannot tell");
    MORI_UMBP_INFO(
        "[StandaloneServer] L1 pools write their evicted last copies to this server's store "
        "({})",
        has_master ? "placed by the master" : "this node's DRAM");
  }

  // UMBP_L1_MASTER=1: the master keeps a directory of what the L1 pools of
  // every server hold (doc/design-l1-master.md). This server tells it what
  // its pools gain and lose, leaves a last copy unwritten when the master
  // says a peer holds the key and writes it, hears from it of a store drop on
  // another node, and asks it where to read a block from. Off by default.
  void ConnectL1Master(const std::vector<std::string>& peer_addresses) {
    if (!EnvSwitchOn("UMBP_L1_MASTER")) return;
    const bool has_master = backend_config_.distributed.has_value() &&
                            !backend_config_.distributed->master_config.master_address.empty();
    if (!has_master) {
      MORI_UMBP_WARN(
          "[StandaloneServer] UMBP_L1_MASTER needs a master (UMBP_MASTER_ADDRESS); the L1 pools "
          "run without one");
      return;
    }
    const auto& master = backend_config_.distributed->master_config;
    L1MasterClient::Config config;
    config.master_address = master.master_address;
    config.node_id = master.node_id;
    // Where the other servers read this one's pools from: what they list in
    // their UMBP_L1_PEERS.
    const char* peer_address = std::getenv("UMBP_L1_PEER_ADDRESS");
    if (peer_address != nullptr && peer_address[0] != '\0') {
      config.l1_address = peer_address;
    } else if (address_.compare(0, 5, "unix:") != 0) {
      config.l1_address = address_;
    }
    // The master finds a server by this address, letter for letter as the
    // others list it in UMBP_L1_PEERS: an address every server would announce
    // alike names none of them.
    const std::string host = config.l1_address.substr(0, config.l1_address.rfind(':'));
    if (config.l1_address.empty() || host.empty() || host == "0.0.0.0" || host == "[::]" ||
        host == "::" || host == "*") {
      MORI_UMBP_WARN(
          "[StandaloneServer] L1 master: this server announces '{}' as its L1 address, which the "
          "other servers cannot list as a peer: nothing will be left to them on this server's "
          "account. Set UMBP_L1_PEER_ADDRESS to the address they list in UMBP_L1_PEERS",
          config.l1_address);
    }
    config.peer_addresses = peer_addresses;
    // On a decode server: the blocks it generated, which no other server has
    // unless a later request asked for them.
    const char* generated = std::getenv("UMBP_L1_DRAM_WRITE_GENERATED");
    config.skips_unshared = generated != nullptr && std::string(generated) == "0";
    // The leases of this node's store: what a pool's probe found (as
    // `PeerPool` reads it) and what another node reads, half a second.
    config.duplicate_age =
        std::clamp(GetEnvMilliseconds("UMBP_LOOKUP_LEASE_MS", config.duplicate_age),
                   std::chrono::milliseconds(500), std::chrono::milliseconds(600000));
    l1_master_ = std::make_shared<L1MasterClient>(config, l1_manager_.get());
    l1_manager_->SetMaster(l1_master_);
    l1_master_->Start();
    MORI_UMBP_INFO(
        "[StandaloneServer] L1 master: the pools report to the master at {} as {} (l1 address "
        "{}, {} peers); a last copy no other server has ever held is {} "
        "(UMBP_L1_DRAM_WRITE_GENERATED)",
        config.master_address, config.node_id,
        config.l1_address.empty() ? "none" : config.l1_address, peer_addresses.size(),
        config.skips_unshared ? "not written" : "written like any other");
  }

  DataPathLocking DataLocking() const {
    return concurrent_backend_ ? DataPathLocking::kShared : DataPathLocking::kExclusive;
  }
  // A lookup dereferences no registered memory, so it needs the lifetime
  // barrier no more than the backend needs the serialization.
  DataPathLocking LookupLocking() const {
    return concurrent_backend_ ? DataPathLocking::kNone : DataPathLocking::kExclusive;
  }

  std::string BackendPeerAddress() const {
    if (!backend_config_.distributed.has_value()) return "";
    const auto& dist = backend_config_.distributed.value();
    if (dist.peer_service_port == 0 || dist.master_config.node_address.empty()) return "";
    return dist.master_config.node_address + ":" + std::to_string(dist.peer_service_port);
  }

  bool EnsureExternalIdentity(const ::umbp::RegisterMemoryRequest& request) {
    if (request.worker_node_id().empty()) return true;
    if (!backend_config_.distributed.has_value()) return false;

    std::shared_ptr<ExternalKvIdentityClient> old;
    {
      std::lock_guard<std::mutex> lock(external_identity_mu_);
      auto it = external_identities_.find(request.client_id());
      if (it != external_identities_.end()) {
        if (it->second && it->second->node_id() == request.worker_node_id()) return true;
        old = std::move(it->second);
        external_identities_.erase(it);
      }
    }
    if (old) old->Stop();

    const auto& dist = backend_config_.distributed.value();
    ExternalKvIdentityClient::Config cfg;
    cfg.master_address = dist.master_config.master_address;
    cfg.node_id = request.worker_node_id();
    cfg.node_address = request.worker_node_address();
    cfg.peer_address = BackendPeerAddress();
    cfg.tags.assign(request.tags().begin(), request.tags().end());

    auto identity = std::make_shared<ExternalKvIdentityClient>(std::move(cfg));
    if (!identity->Start()) return false;

    {
      std::lock_guard<std::mutex> lock(external_identity_mu_);
      external_identities_[request.client_id()] = identity;
    }
    return true;
  }

  std::shared_ptr<ExternalKvIdentityClient> GetExternalIdentity(const std::string& client_id) {
    std::lock_guard<std::mutex> lock(external_identity_mu_);
    auto it = external_identities_.find(client_id);
    return it == external_identities_.end() ? nullptr : it->second;
  }

  void RemoveExternalIdentity(const std::string& client_id) {
    std::shared_ptr<ExternalKvIdentityClient> identity;
    {
      std::lock_guard<std::mutex> lock(external_identity_mu_);
      auto it = external_identities_.find(client_id);
      if (it == external_identities_.end()) return;
      identity = std::move(it->second);
      external_identities_.erase(it);
    }
    if (identity) identity->Stop();
  }

  void UnregisterAllExternalIdentities() {
    std::lock_guard<std::mutex> lifecycle_lock(external_identity_lifecycle_mu_);
    std::vector<std::shared_ptr<ExternalKvIdentityClient>> identities;
    {
      std::lock_guard<std::mutex> lock(external_identity_mu_);
      for (auto& kv : external_identities_) identities.push_back(std::move(kv.second));
      external_identities_.clear();
    }
    for (auto& identity : identities) {
      if (identity) identity->Stop();
    }
  }

  bool StartFdListener() {
    listen_fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd_ < 0) {
      MORI_UMBP_ERROR("[StandaloneServer] fd socket() failed: {}", std::strerror(errno));
      return false;
    }

    sockaddr_un addr;
    socklen_t addr_len = 0;
    if (!FillSockaddr(fd_socket_path_, &addr, &addr_len)) {
      MORI_UMBP_ERROR("[StandaloneServer] invalid fd socket path {}", fd_socket_path_);
      close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }

    mode_t old_umask = umask(0077);
    int bind_rc = bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), addr_len);
    umask(old_umask);
    if (bind_rc != 0) {
      MORI_UMBP_ERROR("[StandaloneServer] bind('{}') failed: {}", fd_socket_path_,
                      std::strerror(errno));
      close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }
    chmod(fd_socket_path_.c_str(), 0600);

    if (listen(listen_fd_, SOMAXCONN) != 0) {
      MORI_UMBP_ERROR("[StandaloneServer] listen('{}') failed: {}", fd_socket_path_,
                      std::strerror(errno));
      close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }

    fd_running_.store(true);
    death_notice_ = DeathNotice::Create();
    if (!death_notice_) {
      MORI_UMBP_WARN(
          "[StandaloneServer] no death notice ({}): clients will notice a crash only once the "
          "kernel has freed this server's memory",
          std::strerror(errno));
    }
    fd_thread_ = std::thread([this]() { FdAcceptLoop(); });
    return true;
  }

  void StopFdListener() {
    if (!fd_running_.exchange(false)) return;
    if (listen_fd_ >= 0) shutdown(listen_fd_, SHUT_RDWR);
    {
      // The lock pairs with the accept loop's publish: either we interrupt a
      // connection that is already blocked in the handshake, or the loop sees
      // fd_running_ false and drops the connection without ever blocking.
      std::lock_guard<std::mutex> lock(active_fd_mu_);
      if (active_fd_client_ >= 0) shutdown(active_fd_client_, SHUT_RDWR);
    }
    if (fd_thread_.joinable()) fd_thread_.join();
    if (listen_fd_ >= 0) {
      close(listen_fd_);
      listen_fd_ = -1;
    }
  }

  void FdAcceptLoop() {
    std::vector<pollfd> polled;
    while (fd_running_.load()) {
      polled.assign(1, pollfd{listen_fd_, POLLIN, 0});
      for (const auto& lifeline : lifelines_) polled.push_back({lifeline.first, POLLRDHUP, 0});
      if (poll(polled.data(), polled.size(), -1) < 0) continue;
      for (size_t i = 1; i < polled.size(); ++i) {
        if (polled[i].revents != 0) DropLifeline(polled[i].fd);
      }
      if (polled[0].revents == 0) continue;
      int client_fd = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
      if (client_fd < 0) {
        if (fd_running_.load()) {
          MORI_UMBP_WARN("[StandaloneServer] accept fd socket failed: {}", std::strerror(errno));
        }
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(active_fd_mu_);
        if (!fd_running_.load()) {
          close(client_fd);
          break;
        }
        active_fd_client_ = client_fd;
      }
      if (!SetFdSocketTimeouts(client_fd, FdHandshakeTimeout())) {
        MORI_UMBP_WARN("[StandaloneServer] failed to set fd socket timeout: {}",
                       std::strerror(errno));
      }
      const bool lifeline = HandleFdConnection(client_fd);
      {
        std::lock_guard<std::mutex> lock(active_fd_mu_);
        active_fd_client_ = -1;
      }
      if (!lifeline) close(client_fd);
    }
    // Shutting down: UnmapAll releases every client's memory.
    for (const auto& lifeline : lifelines_) close(lifeline.first);
    lifelines_.clear();
    releases_.clear();  // waits for them
  }

  // True for a client's lifeline, which the accept loop then holds.
  bool HandleFdConnection(int client_fd) {
    uint32_t magic = 0;
    if (recv(client_fd, &magic, sizeof(magic), MSG_PEEK) != sizeof(magic)) return false;
    if (magic == kLifelineMagic) return AcceptLifeline(client_fd);

    FdRegistrationMessage msg;
    FdRegistrationGpu gpu;
    std::string error;
    int fd = RecvFdRegistration(client_fd, &msg, &error, &gpu);
    if (fd < 0) {
      MORI_UMBP_WARN("[StandaloneServer] fd registration receive failed: {}", error);
      SendStatus(client_fd, -1);
      return false;
    }

    const bool registered = RegisterFd(fd, msg, gpu);
    if (!SendStatus(client_fd, registered ? 0 : -1) && registered) {
      // The client gave up on it meanwhile, and would never deregister it.
      DropRegion(std::string(msg.client_id), msg.worker_base);
    }
    return false;
  }

  bool AcceptLifeline(int client_fd) {
    std::string client_id, error;
    if (!RecvLifeline(client_fd, &client_id, &error)) {
      MORI_UMBP_WARN("[StandaloneServer] lifeline receive failed: {}", error);
      SendStatus(client_fd, -1);
      return false;
    }
    if (!SendStatus(client_fd, 0, nullptr, death_notice_ ? death_notice_->fd() : -1)) return false;
    {
      // One that had given up on its lifeline, and asks again.
      std::lock_guard<std::mutex> lock(external_identity_lifecycle_mu_);
      gone_.erase(client_id);
    }
    lifelines_[client_fd] = std::move(client_id);
    return true;
  }

  // The client exited, or closed itself after deregistering.
  void DropLifeline(int fd) {
    const std::string client_id = std::move(lifelines_.at(fd));
    lifelines_.erase(fd);
    close(fd);
    {
      const auto now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(external_identity_lifecycle_mu_);
      for (auto it = gone_.begin(); it != gone_.end();)
        it = now - it->second > std::chrono::hours(1) ? gone_.erase(it) : std::next(it);
      gone_[client_id] = now;
    }
    // On a thread of its own: it waits for the data calls that the client left behind, and
    // the next client is to connect meanwhile.
    releases_.erase(std::remove_if(releases_.begin(), releases_.end(),
                                   [](const auto& release) {
                                     return release.wait_for(std::chrono::seconds(0)) ==
                                            std::future_status::ready;
                                   }),
                    releases_.end());
    releases_.push_back(std::async(std::launch::async, [this, client_id] {
      if (const size_t regions = ReleaseClient(client_id)) {
        MORI_UMBP_INFO("[StandaloneServer] client_id={} exited with {} region(s) registered",
                       client_id, regions);
      }
    }));
  }

  bool RegisterFd(int fd, const FdRegistrationMessage& msg, const FdRegistrationGpu& gpu) {
    if (gone_.count(msg.client_id)) {  // which this thread alone changes
      close(fd);
      return false;
    }
    return memory_importer_->RegisterFd(*this, fd, msg, gpu);
  }

  // A HIP GEM allocator buffer's dma-buf, in place of the IPC handle it lacks: maps it (once
  // per buffer) and leaves the mapping unclaimed until RegisterGpuIpc takes it for the
  // MEMORY_KIND_GPU_DMABUF registration that follows. UnmapClient drops unclaimed ones.
  bool StageGpuDmabuf(int fd, const FdRegistrationMessage& msg, const FdRegistrationGpu& gpu) {
    const std::string client_id(msg.client_id);
    if (client_id.empty() || gpu.device_id < 0 || gpu.alloc_base == 0) {
      close(fd);
      MORI_UMBP_WARN("[StandaloneServer] invalid GPU dma-buf registration from client_id={}",
                     client_id);
      return false;
    }
    const IpcKey key{client_id, gpu.device_id, gpu.alloc_base};
    std::lock_guard<std::mutex> lock(ipc_mu_);
    if (ipc_maps_.count(key)) {
      close(fd);  // another region of a buffer already mapped
      return true;
    }
    void* mapped =
        mori::application::HipGemImport(fd, static_cast<size_t>(msg.size), gpu.device_id);
    if (!mapped) {
      MORI_UMBP_WARN("[StandaloneServer] mapping the dma-buf of client_id={} device={} failed",
                     client_id, gpu.device_id);
      return false;
    }
    ipc_maps_.emplace(key, IpcMapping{mapped, 0, /*gem=*/true});
    MORI_UMBP_INFO(
        "[StandaloneServer] mapped GPU dma-buf client_id={} alloc_base=0x{:x} size={}MB "
        "device={}",
        client_id, gpu.alloc_base, msg.size / (1024 * 1024), gpu.device_id);
    return true;
  }

  bool RegisterRealFd(int fd, const FdRegistrationMessage& msg) {
    void* mapped =
        mmap(nullptr, static_cast<size_t>(msg.size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
      MORI_UMBP_WARN("[StandaloneServer] mmap received fd failed: {}", std::strerror(errno));
      return false;
    }
    (void)madvise(mapped, static_cast<size_t>(msg.size), MADV_DONTDUMP);  // see HostMemAllocator
    if (!RegisterBackendMemory(mapped, static_cast<size_t>(msg.size))) {
      MORI_UMBP_WARN("[StandaloneServer] backend RegisterMemory failed for client_id={}",
                     msg.client_id);
      munmap(mapped, static_cast<size_t>(msg.size));
      return false;
    }

    std::string client_id(msg.client_id);
    RegisteredMemory entry;
    entry.base = mapped;
    entry.worker_base = static_cast<uint64_t>(msg.worker_base);
    entry.size = msg.size;
    entry.client_id = client_id;
    std::optional<RegisteredMemory> old_mem = InsertOrReplaceRegion(client_id, entry);
    // Release outside the lock, and via ReleaseRegisteredMemory so the backend
    // deregisters the region before its mapping is munmap'd (required by the
    // distributed backend; see design-standalone-process-mode.md §5.3/§6.3).
    if (old_mem.has_value()) ReleaseRegisteredMemory(*old_mem);
    MORI_UMBP_INFO("[StandaloneServer] registered shm client_id={} worker_base=0x{:x} size={}MB",
                   client_id, msg.worker_base, msg.size / (1024 * 1024));
    return true;
  }

  // Holds a client's memory for a data call.
  MemoryInUse Use(const std::string& client_id) {
    MemoryInUse memory;
    {
      std::lock_guard<std::mutex> lock(memory_mu_);
      const auto it = memory_.find(client_id);
      if (it == memory_.end()) return memory;
      memory.client = it->second;
    }
    memory.lock = std::shared_lock<std::shared_mutex>(memory.client->in_use);
    return memory;
  }

  // Whether the client has a region that `matches`.
  template <typename Predicate>
  static bool HasRegion(const MemoryInUse& memory, Predicate matches) {
    if (!memory.client) return false;
    const auto& regions = memory.client->regions;
    return std::any_of(regions.begin(), regions.end(), matches);
  }

  bool HasIdenticalGpuRegion(const ::umbp::RegisterMemoryRequest& request) {
    return HasRegion(Use(request.client_id()), [&](const RegisteredMemory& mem) {
      return mem.kind == MemoryKind::kGpuIpc && mem.worker_base == request.worker_base() &&
             mem.size == request.size() && mem.device_id == request.device_id() &&
             mem.alloc_base == request.alloc_base() && mem.ipc_handle == request.ipc_handle();
    });
  }

  std::optional<RegisteredMemory> InsertOrReplaceRegion(const std::string& client_id,
                                                        const RegisteredMemory& entry) {
    std::shared_ptr<ClientMemory> client;
    std::unique_lock<std::shared_mutex> lock;
    while (true) {
      {
        std::lock_guard<std::mutex> map_lock(memory_mu_);
        auto& slot = memory_[client_id];
        if (!slot) slot = std::make_shared<ClientMemory>();
        client = slot;
      }
      lock = std::unique_lock<std::shared_mutex>(client->in_use);
      std::lock_guard<std::mutex> map_lock(memory_mu_);
      const auto it = memory_.find(client_id);
      if (it != memory_.end() && it->second == client) break;  // else it was just released
    }
    auto& regions = client->regions;
    auto existing = std::find_if(regions.begin(), regions.end(), [&](const RegisteredMemory& mem) {
      return mem.worker_base == entry.worker_base;
    });
    if (existing == regions.end()) {
      regions.push_back(entry);
      return std::nullopt;
    }
    RegisteredMemory old = *existing;
    *existing = entry;
    return old;
  }

  void DropRegion(const std::string& client_id, uint64_t worker_base) {
    DropUnclaimedMappings(&client_id);
    std::shared_ptr<ClientMemory> client;
    {
      std::lock_guard<std::mutex> lock(memory_mu_);
      const auto it = memory_.find(client_id);
      if (it == memory_.end()) return;
      client = it->second;
    }
    std::optional<RegisteredMemory> dropped;
    {
      std::unique_lock<std::shared_mutex> lock(client->in_use);
      auto& regions = client->regions;
      const auto it =
          std::find_if(regions.begin(), regions.end(),
                       [&](const RegisteredMemory& mem) { return mem.worker_base == worker_base; });
      if (it == regions.end()) return;
      dropped = *it;
      regions.erase(it);
    }
    ReleaseRegisteredMemory(*dropped);
  }

  void ConfirmHostRegistration(const ::umbp::RegisterMemoryRequest& request,
                               ::umbp::BoolResponse* response) {
    const bool ok = HasRegion(Use(request.client_id()), [&](const RegisteredMemory& mem) {
      return mem.kind == MemoryKind::kHostShm && mem.worker_base == request.worker_base() &&
             mem.size >= request.size();
    });
    SetBool(response, ok, ok ? "" : "fd handoff registration was not found");
  }

  void RegisterVirtualMemory(const ::umbp::RegisterMemoryRequest& request,
                             ::umbp::BoolResponse* response) {
    const bool gpu = request.device_id() >= 0;
    if (request.client_id().empty() || request.worker_base() == 0 || request.size() == 0 ||
        request.size() > std::numeric_limits<uintptr_t>::max() - request.worker_base() ||
        request.device_id() < -1 || !request.ipc_handle().empty() || request.ipc_offset() != 0 ||
        request.alloc_base() != 0) {
      SetBool(response, false, "invalid simulated memory registration");
      return;
    }
    const auto buffer = AllocateSimMemory(static_cast<size_t>(request.size()));
    if (!buffer.valid()) {
      SetBool(response, false, "simulated address reservation failed");
      return;
    }
    if (!RegisterBackendMemory(
            buffer.ptr, buffer.mapped_size,
            gpu ? mori::io::MemoryLocationType::GPU : mori::io::MemoryLocationType::CPU,
            gpu ? SimClientGpus::Add(request.sim_gpu().empty() ? std::to_string(request.device_id())
                                                               : request.sim_gpu(),
                                     request.sim_place())
                : -1,
            gpu ? MemoryRegistration::kLocalCopyOnly : MemoryRegistration::kPinned)) {
      munmap(buffer.ptr, buffer.mapped_size);
      SetBool(response, false, "simulated backend registration failed");
      return;
    }
    RegisteredMemory entry;
    entry.base = buffer.ptr;
    entry.worker_base = request.worker_base();
    entry.size = request.size();
    entry.kind = MemoryKind::kVirtual;
    entry.client_id = request.client_id();
    auto old = InsertOrReplaceRegion(request.client_id(), entry);
    if (old) ReleaseRegisteredMemory(*old);
    SetBool(response, true);
  }

  void RegisterGpuIpc(const ::umbp::RegisterMemoryRequest& request,
                      ::umbp::BoolResponse* response) {
    if (BackendMedium(backend_config_) == UMBPMedium::SSD) {
      SetBool(response, false,
              "GPU IPC registration is not supported on an SSD medium "
              "(run this server on the DRAM medium)");
      return;
    }
    const bool dmabuf = request.kind() == ::umbp::MEMORY_KIND_GPU_DMABUF;
    if (request.client_id().empty() || request.worker_base() == 0 || request.size() == 0 ||
        request.alloc_base() == 0 ||
        request.ipc_handle().size() != (dmabuf ? 0 : sizeof(hipIpcMemHandle_t))) {
      SetBool(response, false, "invalid GPU IPC registration payload");
      return;
    }
    if (HasIdenticalGpuRegion(request)) {
      SetBool(response, true);
      return;
    }

    const IpcKey key{request.client_id(), request.device_id(), request.alloc_base(),
                     request.ipc_handle()};
    ScopedHipDevice device_guard(request.device_id());
    if (!device_guard.IsValid()) {
      SetBool(response, false, "hipSetDevice failed for the requested device_id");
      return;
    }

    void* mapped_base = nullptr;
    {
      std::lock_guard<std::mutex> lock(ipc_mu_);
      auto existing = ipc_maps_.find(key);
      if (existing != ipc_maps_.end()) {
        ++existing->second.refcount;
        mapped_base = existing->second.base;
      } else if (dmabuf) {
        SetBool(response, false, "no dma-buf was handed over for this GPU buffer (StageGpuDmabuf)");
        return;
      } else {
        hipIpcMemHandle_t handle{};
        std::memcpy(&handle, request.ipc_handle().data(), sizeof(handle));
        const hipError_t status =
            hipIpcOpenMemHandle(&mapped_base, handle, hipIpcMemLazyEnablePeerAccess);
        if (status != hipSuccess) {
          const std::string error = hipGetErrorString(status);
          (void)hipGetLastError();
          SetBool(response, false,
                  "hipIpcOpenMemHandle failed: " + error +
                      ". What containers need to share GPU memory is in docs/umbp-overview.md, "
                      "\"Deploying the standalone server\"");
          return;
        }
        ipc_maps_.emplace(key, IpcMapping{mapped_base, 1});
      }
    }

    const uintptr_t mapped_address = reinterpret_cast<uintptr_t>(mapped_base);
    if (request.ipc_offset() > std::numeric_limits<uintptr_t>::max() - mapped_address) {
      ReleaseIpcMapping(key);
      SetBool(response, false, "GPU IPC offset overflows the mapped address");
      return;
    }

    RegisteredMemory entry;
    entry.base = reinterpret_cast<void*>(mapped_address + request.ipc_offset());
    entry.worker_base = request.worker_base();
    entry.size = request.size();
    entry.kind = MemoryKind::kGpuIpc;
    entry.device_id = request.device_id();
    entry.alloc_base = request.alloc_base();
    entry.ipc_handle = request.ipc_handle();
    entry.client_id = request.client_id();
    // Register the region so ranges share one transfer plan. Remote I/O uses
    // a host staging arena, and the dmabuf fallback for pinning is unsafe for
    // IPC-imported ROCm mappings.
    if (!RegisterBackendMemory(entry.base, static_cast<size_t>(entry.size),
                               mori::io::MemoryLocationType::GPU, entry.device_id,
                               MemoryRegistration::kLocalCopyOnly)) {
      ReleaseIpcMapping(key);
      SetBool(response, false, "inner backend RegisterMemory failed");
      return;
    }

    std::optional<RegisteredMemory> old_mem = InsertOrReplaceRegion(request.client_id(), entry);
    if (old_mem.has_value()) ReleaseRegisteredMemory(*old_mem);
    MORI_UMBP_INFO(
        "[StandaloneServer] registered GPU IPC client_id={} worker_base=0x{:x} size={}MB "
        "device={}",
        request.client_id(), request.worker_base(), request.size() / (1024 * 1024),
        request.device_id());
    SetBool(response, true);
  }

  void ReleaseIpcMapping(const IpcKey& key) {
    IpcMapping mapping;
    {
      std::lock_guard<std::mutex> lock(ipc_mu_);
      auto it = ipc_maps_.find(key);
      if (it == ipc_maps_.end()) return;
      if (--it->second.refcount != 0) return;
      mapping = it->second;
      ipc_maps_.erase(it);
    }
    CloseIpcMapping(key, mapping);
  }

  void CloseIpcMapping(const IpcKey& key, const IpcMapping& mapping) {
    if (mapping.gem) {
      if (!mori::application::HipGemRelease(mapping.base)) {
        MORI_UMBP_WARN("[StandaloneServer] releasing the dma-buf mapping of client_id={} failed",
                       key.client_id);
      }
      return;
    }
    void* mapped_base = mapping.base;
    ScopedHipDevice device_guard(key.device_id);
    if (!device_guard.IsValid()) {
      MORI_UMBP_WARN("[StandaloneServer] failed to select GPU {} while closing IPC mapping",
                     key.device_id);
    }
    const hipError_t status = hipIpcCloseMemHandle(mapped_base);
    if (status != hipSuccess) {
      MORI_UMBP_WARN("[StandaloneServer] hipIpcCloseMemHandle failed for client_id={}: {}",
                     key.client_id, hipGetErrorString(status));
      (void)hipGetLastError();
    }
  }

  size_t IpcMappingCount() {
    std::lock_guard<std::mutex> lock(ipc_mu_);
    return ipc_maps_.size();
  }

  // Drops dma-buf mappings StageGpuDmabuf made that no registration claimed (the client
  // went away between the handoff and its RegisterMemory); all clients' if client_id is null.
  void DropUnclaimedMappings(const std::string* client_id) {
    std::vector<std::pair<IpcKey, IpcMapping>> unclaimed;
    {
      std::lock_guard<std::mutex> lock(ipc_mu_);
      for (auto it = ipc_maps_.begin(); it != ipc_maps_.end();) {
        if (it->second.refcount == 0 && (!client_id || it->first.client_id == *client_id)) {
          unclaimed.emplace_back(*it);
          it = ipc_maps_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (const auto& [key, mapping] : unclaimed) CloseIpcMapping(key, mapping);
  }

  // Everything a client registered, its external-KV identity included.
  // Returns how many regions it held.
  size_t ReleaseClient(const std::string& client_id) {
    {
      std::lock_guard<std::mutex> lifecycle_lock(external_identity_lifecycle_mu_);
      RemoveExternalIdentity(client_id);
    }
    // Others may register while this waits for the client's own data calls.
    return UnmapClient(client_id);
  }

  size_t UnmapClient(const std::string& client_id) {
    DropUnclaimedMappings(&client_id);
    std::shared_ptr<ClientMemory> client;
    {
      std::lock_guard<std::mutex> lock(memory_mu_);
      auto it = memory_.find(client_id);
      if (it == memory_.end()) return 0;
      client = std::move(it->second);
      memory_.erase(it);
    }
    const std::vector<RegisteredMemory> mems = TakeRegions(*client);
    const size_t mappings_before = IpcMappingCount();
    for (const auto& mem : mems) ReleaseRegisteredMemory(mem);
    const size_t mappings_after = IpcMappingCount();
    MORI_UMBP_INFO(
        "[StandaloneServer] unmapped client_id={} regions={} ipc_allocations_released={} "
        "ipc_allocations_remaining={}",
        client_id, mems.size(),
        mappings_before >= mappings_after ? mappings_before - mappings_after : 0, mappings_after);
    return mems.size();
  }

  // Waits for the data calls that use them. The client is to be out of memory_, so that
  // there will be no more.
  static std::vector<RegisteredMemory> TakeRegions(ClientMemory& client) {
    std::unique_lock<std::shared_mutex> lock(client.in_use);
    return std::exchange(client.regions, {});
  }

  void UnmapAll() {
    decltype(memory_) clients;
    {
      std::lock_guard<std::mutex> lock(memory_mu_);
      clients.swap(memory_);
    }
    for (const auto& [id, client] : clients) {
      for (const auto& mem : TakeRegions(*client)) ReleaseRegisteredMemory(mem);
    }
    DropUnclaimedMappings(nullptr);
  }

  // `loc`/`device` describe the mapping this server made, not the worker's
  // original allocation.  They must be passed through: a GPU-IPC region is
  // device memory in this process too, and registering it as host memory would
  // send it down the inner client's host paths — a memcpy from device memory in
  // the local case, and a host staging bounce in the distributed one.
  bool RegisterBackendMemory(void* base, size_t size,
                             mori::io::MemoryLocationType loc = mori::io::MemoryLocationType::CPU,
                             int device = -1,
                             MemoryRegistration mode = MemoryRegistration::kPinned) {
    std::shared_lock<WriterFirstMutex> lock(client_mu_);
    if (shutdown_.load()) return false;
    return client_->RegisterMemory(reinterpret_cast<uintptr_t>(base), size, loc, device, mode);
  }

  void ReleaseRegisteredMemory(const RegisteredMemory& mem) {
    if (!mem.base) return;
    {
      std::shared_lock<WriterFirstMutex> lock(client_mu_);
      client_->DeregisterMemory(reinterpret_cast<uintptr_t>(mem.base));
    }
    if (mem.kind == MemoryKind::kGpuIpc) {
      ReleaseIpcMapping(IpcKey{mem.client_id, mem.device_id, mem.alloc_base, mem.ipc_handle});
    } else {
      munmap(mem.base, static_cast<size_t>(mem.size));
    }
  }

  // Resolves (region_base, offset) in a client's memory to a server-local pointer.
  // region_base selects which of the client's regions the offset is relative to;
  // 0 means legacy/single-region and falls back to the first region that fits.
  static bool ResolveRange(const MemoryInUse& memory, uint64_t region_base, uint64_t offset,
                           uint64_t size, uintptr_t* out_ptr) {
    if (!out_ptr || size == 0 || !memory.client) return false;
    return ResolveRangeInRegions(memory.client->regions, region_base, offset, size, out_ptr,
                                 /*allow_zero=*/false);
  }

  static bool ResolveRangeInRegions(const std::vector<RegisteredMemory>& regions,
                                    uint64_t region_base, uint64_t offset, uint64_t size,
                                    uintptr_t* out_ptr, bool allow_zero) {
    if (!out_ptr || (!allow_zero && size == 0)) return false;
    for (const auto& mem : regions) {
      if (region_base != 0 && mem.worker_base != region_base) continue;
      if (offset > mem.size || size > mem.size - offset) {
        if (region_base != 0) return false;
        continue;
      }
      *out_ptr = reinterpret_cast<uintptr_t>(mem.base) + static_cast<uintptr_t>(offset);
      return true;
    }
    return false;
  }

  static bool ResolveRanges(const MemoryInUse& memory, const std::vector<RangeQuery>& queries,
                            std::vector<uintptr_t>* ptrs, bool allow_zero) {
    if (!ptrs) return false;
    ptrs->clear();
    ptrs->reserve(queries.size());
    if (queries.empty()) return true;
    if (!memory.client) return false;

    for (const auto& query : queries) {
      uintptr_t ptr = 0;
      if (!ResolveRangeInRegions(memory.client->regions, query.region_base, query.offset,
                                 query.size, &ptr, allow_zero)) {
        ptrs->clear();
        return false;
      }
      ptrs->push_back(ptr);
    }
    return true;
  }

  static bool ResolveBatch(const MemoryInUse& memory, const ::umbp::BatchDataRequest& request,
                           std::vector<uintptr_t>* ptrs) {
    // region_bases is optional for legacy single-region callers; when present it
    // must be parallel to keys.
    const bool has_region_bases = request.region_bases_size() > 0;
    if (!ptrs || request.keys_size() != request.shm_offsets_size() ||
        request.keys_size() != request.sizes_size() ||
        (has_region_bases && request.keys_size() != request.region_bases_size())) {
      return false;
    }
    std::vector<RangeQuery> queries;
    queries.reserve(request.keys_size());
    for (int i = 0; i < request.keys_size(); ++i) {
      uint64_t region_base = has_region_bases ? request.region_bases(i) : 0;
      queries.push_back({region_base, request.shm_offsets(i), request.sizes(i)});
    }
    return ResolveRanges(memory, queries, ptrs, /*allow_zero=*/false);
  }

  // For a request from a client this server does not know, or not in full. A
  // client names only regions it registered, so one this server lacks went to an
  // earlier server process -- possibly while the client's others came here.
  template <typename Response, typename Bases = std::initializer_list<uint64_t>>
  static void FlagUnknownClient(const MemoryInUse& memory, const Bases& bases, Response* response) {
    const auto held = [&](uint64_t base) {  // 0, the legacy first fit, takes any region
      return HasRegion(
          memory, [&](const RegisteredMemory& mem) { return !base || mem.worker_base == base; });
    };
    if (!held(0) || !std::all_of(bases.begin(), bases.end(), held))
      response->set_client_unknown(true);
  }

  // `key_count` rather than request.keys_size(): a get may name its keys by a
  // handle, in which case the request carries none.
  static bool ValidateRangeRequest(const ::umbp::BatchRangeDataRequest& request, bool put,
                                   size_t key_count, size_t* total_ranges) {
    if (!total_ranges || static_cast<size_t>(request.range_counts_size()) != key_count)
      return false;
    if ((put && static_cast<size_t>(request.object_sizes_size()) != key_count) ||
        (!put && request.object_sizes_size() != 0)) {
      return false;
    }

    size_t total = 0;
    for (uint32_t count : request.range_counts()) {
      if (count > std::numeric_limits<size_t>::max() - total) return false;
      total += count;
    }
    if (total != static_cast<size_t>(request.shm_offsets_size()) ||
        total != static_cast<size_t>(request.region_bases_size()) ||
        total != static_cast<size_t>(request.sizes_size()) ||
        total != static_cast<size_t>(request.object_offsets_size())) {
      return false;
    }

    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
      for (uint64_t value : request.sizes()) {
        if (value > std::numeric_limits<size_t>::max()) return false;
      }
      for (uint64_t value : request.object_offsets()) {
        if (value > std::numeric_limits<size_t>::max()) return false;
      }
      for (uint64_t value : request.object_sizes()) {
        if (value > std::numeric_limits<size_t>::max()) return false;
      }
    }
    *total_ranges = total;
    return true;
  }

  static std::vector<size_t> Sizes(const ::umbp::BatchDataRequest& request) {
    std::vector<size_t> sizes;
    sizes.reserve(request.sizes_size());
    for (uint64_t size : request.sizes()) sizes.push_back(static_cast<size_t>(size));
    return sizes;
  }

  static void FillResults(const std::vector<bool>& results, ::umbp::BatchBoolResponse* response) {
    response->mutable_ok()->Reserve(static_cast<int>(results.size()));
    for (bool ok : results) response->add_ok(ok);
  }

  static void FillFalse(int n, ::umbp::BatchBoolResponse* response) {
    response->mutable_ok()->Reserve(n);
    for (int i = 0; i < n; ++i) response->add_ok(false);
  }

  static void FillExternalKvMatches(const std::vector<IUMBPClient::ExternalKvMatch>& matches,
                                    ::umbp::StandaloneMatchExternalKvResponse* response) {
    for (const auto& match : matches) {
      auto* out = response->add_matches();
      out->set_node_id(match.node_id);
      out->set_peer_address(match.peer_address);
      for (const auto& [tier, hashes] : match.hashes_by_tier) {
        auto* bucket = out->add_hashes_by_tier();
        bucket->set_tier(TierToProto(tier));
        for (const auto& hash : hashes) bucket->add_hashes(hash);
      }
    }
  }

  static void FillExternalKvHitCounts(
      const std::vector<IUMBPClient::ExternalKvHitCountEntry>& entries,
      ::umbp::StandaloneExternalKvHitCountsResponse* response) {
    for (const auto& entry : entries) {
      auto* out = response->add_entries();
      out->set_hash(entry.hash);
      out->set_hit_count_total(entry.hit_count_total);
    }
  }

  const std::string address_;
  const std::string fd_socket_path_;
  std::optional<AddressLock> address_lock_;  // before the pool, which client_ allocates
  UMBPConfig backend_config_;
  std::unique_ptr<IUMBPClient> client_;
  std::unique_ptr<MemoryImporter> memory_importer_;
  // A distributed backend on a non-SSD medium synchronizes concurrent puts,
  // gets and lookups itself -- it is driven that way by an embedded client's
  // threads -- so client_mu_ only has to be the lifetime barrier for it.
  const bool concurrent_backend_;
  // Declared before server_ so they outlive it: handlers may still be running
  // until the server is destroyed.
  std::shared_ptr<l1::PoolManager> l1_manager_;
  // The pools' client of the master's L1 directory; null without it. It
  // calls into l1_manager_ from its own thread until it is stopped.
  std::shared_ptr<L1MasterClient> l1_master_;
  std::unique_ptr<grpc::Service> l1_service_;
  std::unique_ptr<grpc::Service> l1_peer_service_;
  std::unique_ptr<grpc::Server> server_;
  std::unique_ptr<grpc::Server> l1_peer_server_;
  bool l1_fabric_ = false;
  bool retain_resources_ = false;
  std::atomic<bool> shutdown_{false};

  // Data operations hold client_mu_ through the backend call, which makes it the
  // lifetime barrier for the store. See DataLocking() and LookupLocking().
  //
  // The mappings they resolve have one of their own per client (MemoryInUse), taken
  // after client_mu_. So a registration or a release waits for no other client's data
  // calls, which overlap without end where a few engines are busy, and they not for it.
  // It never holds the two locks at once.
  WriterFirstMutex client_mu_{concurrent_backend_};
  bool kv_indexer_configured_ = false;  // under client_mu_
  std::mutex memory_mu_;                // for the map, not for what a client registered
  std::mutex ipc_mu_;
  // Each client can register multiple host or GPU regions keyed by the worker base address.
  std::map<std::string, std::shared_ptr<ClientMemory>> memory_;
  std::map<IpcKey, IpcMapping> ipc_maps_;
  std::mutex external_identity_lifecycle_mu_;
  // Clients whose lifeline ended within the last hour, and when. What one asked for before
  // it died may be served only after its release, and would then stay registered. Under the
  // mutex above.
  std::map<std::string, std::chrono::steady_clock::time_point> gone_;
  std::mutex external_identity_mu_;
  std::map<std::string, std::shared_ptr<ExternalKvIdentityClient>> external_identities_;

  KeyHandleTable key_handles_;
  KeyHandleStats key_handle_stats_;

  std::atomic<bool> fd_running_{false};
  int listen_fd_ = -1;
  std::mutex active_fd_mu_;
  int active_fd_client_ = -1;
  std::map<int, std::string> lifelines_;       // fd -> client_id; the accept loop's alone
  std::vector<std::future<void>> releases_;    // of clients that exited; the accept loop's
  std::unique_ptr<DeathNotice> death_notice_;  // until the server ends, in order or not
  std::thread fd_thread_;
};

int ResolveMetricsPortFromEnv(bool* ok, std::string* error) {
  if (ok != nullptr) *ok = true;
  const char* raw = std::getenv("UMBP_STANDALONE_METRICS_PORT");
  if (raw == nullptr || raw[0] == '\0') return kDefaultStandaloneMetricsPort;

  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (value == "off" || value == "false" || value == "no") return 0;

  try {
    std::size_t consumed = 0;
    const long port = std::stol(value, &consumed);
    // std::stol accepts numeric prefixes, so reject any trailing characters.
    if (consumed != value.size()) {
      if (ok != nullptr) *ok = false;
      if (error != nullptr) {
        *error = "UMBP_STANDALONE_METRICS_PORT is not a number: " + std::string(raw);
      }
      return 0;
    }
    if (port == 0) return 0;
    if (port < 0 || port > 65535) {
      if (ok != nullptr) *ok = false;
      if (error != nullptr) {
        *error = "UMBP_STANDALONE_METRICS_PORT must be 0 (off) or 1..65535, got " + value;
      }
      return 0;
    }
    return static_cast<int>(port);
  } catch (const std::exception&) {
    if (ok != nullptr) *ok = false;
    if (error != nullptr) {
      *error = "UMBP_STANDALONE_METRICS_PORT is not a number: " + std::string(raw);
    }
    return 0;
  }
}

StandaloneServer::StandaloneServer(UMBPConfig config, std::string address)
    : config_(NormalizeBackendConfig(std::move(config))), address_(std::move(address)) {
  // When a master publishes these metrics, a second local endpoint would double-count them.
  const bool has_master =
      config_.distributed.has_value() && !config_.distributed->master_config.master_address.empty();

  bool port_ok = true;
  std::string port_error;
  const int metrics_port = ResolveMetricsPortFromEnv(&port_ok, &port_error);
  if (!port_ok) {
    MORI_UMBP_ERROR("[StandaloneServer] {}", port_error);
    throw std::runtime_error(port_error);
  }

  if (has_master) {
    MORI_UMBP_INFO(
        "[StandaloneServer] metrics endpoint not started: a master is configured ({}), so this "
        "node's metrics are reported to it",
        config_.distributed->master_config.master_address);
  } else if (metrics_port == 0) {
    MORI_UMBP_INFO(
        "[StandaloneServer] metrics endpoint disabled by UMBP_STANDALONE_METRICS_PORT=0");
  } else if (!config_.distributed.has_value()) {
    // NormalizeBackendConfig normally supplies a deployment even for a masterless server.
    MORI_UMBP_WARN(
        "[StandaloneServer] metrics endpoint not started: no distributed deployment was resolved, "
        "so there is no client to publish through");
  } else {
    const std::string node_id = config_.distributed->master_config.node_id;
    try {
      metric_sink_ = std::make_unique<PrometheusMetricSink>(metrics_port, node_id);
      config_.distributed->metric_sink = metric_sink_.get();
      MORI_UMBP_INFO("[StandaloneServer] metrics endpoint on http://0.0.0.0:{}/metrics (node='{}')",
                     metric_sink_->port(), node_id);
    } catch (const std::exception& exc) {
      // A metrics bind failure must leave the data plane available.
      MORI_UMBP_ERROR(
          "[StandaloneServer] metrics endpoint failed to bind port {} ({}); continuing without "
          "metrics",
          metrics_port, exc.what());
      metric_sink_.reset();
    }
  }

  impl_ = std::make_unique<Impl>(config_, address_);
}

StandaloneServer::~StandaloneServer() {
  Shutdown();
  if (impl_ && impl_->RetainsResources()) {
    // L1Store borrows Impl and the backend borrows the metrics sink. Preserve
    // the complete owner graph while a remote device may still touch memory.
    (void)impl_.release();
    (void)metric_sink_.release();
  }
}

bool StandaloneServer::Start() { return impl_->Start(); }

void StandaloneServer::Run() { impl_->Run(); }

int StandaloneServer::metrics_port() const {
  return metric_sink_ == nullptr ? 0 : metric_sink_->port();
}

void StandaloneServer::Shutdown() {
  if (impl_) impl_->Shutdown();
}

}  // namespace mori::umbp::standalone
