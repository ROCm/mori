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
#include "umbp/standalone/standalone_process_client.h"

#include <fcntl.h>
#include <grpcpp/grpcpp.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "mori/utils/mori_log.hpp"
#include "mori/utils/sim_links.hpp"
#include "server_env.h"
#include "umbp/common/connection_watch.h"
#include "umbp/common/device_copy.h"
#include "umbp/common/fd_limit.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/common/range_utils.h"
#include "umbp/distributed/tier_proto.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/standalone/ipc.h"

namespace mori::umbp::standalone {
namespace {

std::atomic<uint64_t> g_client_counter{0};

using Stub = ::umbp::UMBPStandalone::Stub;

void EncodeKvBlock(const KvBlockMetadata& block, ::umbp::StandaloneKvBlock* request) {
  request->set_hash(block.hash);
  if (block.parent) request->set_parent(*block.parent);
  request->set_block_size(block.block_size);
  for (const auto& [bit, keys] : block.component_keys) {
    auto* component = request->add_components();
    component->set_component(bit);
    for (const auto& key : keys) component->add_keys(key);
  }
}

void SetDeadline(grpc::ClientContext* context, int timeout_ms) {
  if (timeout_ms > 0)
    context->set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

// Lookups run on every scheduled request, so a stalled server fails all of
// them; report at most one per interval and count the rest.
void WarnLookupFailure(const char* op, const grpc::Status& status, int timeout_ms) {
  using Clock = std::chrono::steady_clock;
  constexpr Clock::duration kWarnInterval = std::chrono::seconds(10);
  static std::atomic<Clock::rep> next_warning_at{0};
  static std::atomic<uint64_t> unlogged_failures{0};
  const Clock::rep now = Clock::now().time_since_epoch().count();
  Clock::rep expected = next_warning_at.load(std::memory_order_relaxed);
  if (now < expected || !next_warning_at.compare_exchange_strong(
                            expected, now + kWarnInterval.count(), std::memory_order_relaxed)) {
    unlogged_failures.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  const uint64_t unlogged = unlogged_failures.exchange(0, std::memory_order_relaxed);
  if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
    MORI_UMBP_WARN(
        "[StandaloneProcessClient] {} got no answer within lookup_timeout_ms={}; reported as a "
        "miss ({} more failures not logged since the last warning)",
        op, timeout_ms, unlogged);
  } else {
    MORI_UMBP_WARN(
        "[StandaloneProcessClient] {} failed (grpc code {}: {}); reported as a miss ({} more "
        "failures not logged since the last warning)",
        op, static_cast<int>(status.error_code()), status.error_message(), unlogged);
  }
}

void CheckKvMetadataStatus(const grpc::Status& status) {
  if (status.error_code() == grpc::StatusCode::INVALID_ARGUMENT)
    throw std::invalid_argument(status.error_message());
}

// Travels with a ranged get that names its keys by handle, so the server can
// check the handle still stands for the list the caller means. It is a check,
// not the lookup: both sides also hold the keys themselves and the client side
// compares them in full, so a collision costs a resend and never a wrong read.
//
// Computed once per key set, on the call that introduces it -- the same call
// that pays to serialize the keys anyway -- and reused for every call after.
// Zero is reserved to mean "do not bother remembering this set".
uint64_t FingerprintKeys(const std::vector<std::string>& keys) {
  constexpr uint64_t kOffsetBasis = 1469598103934665603ULL;
  constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t hash = kOffsetBasis;
  const auto mix = [&hash](unsigned char byte) {
    hash ^= byte;
    hash *= kPrime;
  };
  for (const std::string& key : keys) {
    // Length-delimited, so that concatenations that happen to agree do not.
    const uint64_t length = key.size();
    for (int shift = 0; shift < 64; shift += 8) mix(static_cast<unsigned char>(length >> shift));
    for (char c : key) mix(static_cast<unsigned char>(c));
  }
  return hash == 0 ? kPrime : hash;
}

UMBPDeploymentMode BackendModeFromProto(::umbp::StandaloneBackendMode mode) {
  switch (mode) {
    case ::umbp::STANDALONE_BACKEND_LOCAL:
      return UMBPDeploymentMode::Local;
    case ::umbp::STANDALONE_BACKEND_DISTRIBUTED:
      return UMBPDeploymentMode::Distributed;
    case ::umbp::STANDALONE_BACKEND_UNKNOWN:
    default:
      return UMBPDeploymentMode::StandaloneProcess;
  }
}

bool IsLocalRankZero() {
  for (const char* name :
       {"LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID"}) {
    const char* value = std::getenv(name);
    if (value) return std::atoi(value) == 0;
  }
  return true;
}

std::string BootstrapLockPath() {
  const char* dir = std::getenv("UMBP_STANDALONE_SHM_DIR");
  std::string base = (dir && dir[0] != '\0') ? dir : "/tmp";
  if (!base.empty() && base.back() == '/') base.pop_back();
  return base + "/umbp_standalone_bootstrap.lock";
}

std::string FindStandaloneServerBinary() {
  const char* env = std::getenv("UMBP_STANDALONE_BIN");
  return (env && env[0] != '\0') ? env : "umbp_standalone_server";
}

class ScopedBootstrapLock {
 public:
  ScopedBootstrapLock() {
    std::string path = BootstrapLockPath();
    fd_ = open(path.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd_ >= 0 && flock(fd_, LOCK_EX) != 0) {
      close(fd_);
      fd_ = -1;
    }
  }

  ~ScopedBootstrapLock() {
    if (fd_ >= 0) {
      flock(fd_, LOCK_UN);
      close(fd_);
    }
  }

  bool valid() const { return fd_ >= 0; }

 private:
  int fd_ = -1;
};

}  // namespace

void ExportServerEnv(const UMBPConfig& config, const std::string& address) {
  detail::ExportServerEnv(config, address);
}

class StandaloneProcessClient::MemoryExporter {
 public:
  virtual ~MemoryExporter() = default;
  virtual bool Register(StandaloneProcessClient& client, uintptr_t ptr, size_t size,
                        mori::io::MemoryLocationType loc, int device) = 0;
  // Whether the memory of a registered region is still the application's.
  virtual bool StillThere(const RegisteredRegion& region) = 0;
};

class StandaloneProcessClient::RealMemoryExporter final : public MemoryExporter {
 public:
  bool Register(StandaloneProcessClient& client, uintptr_t ptr, size_t size,
                mori::io::MemoryLocationType loc, int device) override {
    // Classification is authoritative, and `loc`/`device` only fill in what it
    // cannot know.  Two callers have to work here: ours, which states the
    // location explicitly, and a connector written against the two-argument
    // upstream API, which does not.  Trusting the pointer over the argument
    // means a caller who leaves `loc` at its CPU default cannot silently get a
    // device buffer registered as host memory — the failure that would then show
    // up as a memcpy from device memory, far from here.
    PointerLocation location = DetectPointerLocation(reinterpret_cast<void*>(ptr));
    if (loc == mori::io::MemoryLocationType::GPU && !location.IsDevice()) {
      MORI_UMBP_ERROR(
          "[StandaloneProcessClient] RegisterMemory: caller declared GPU for ptr=0x{:x} but it is "
          "not device memory",
          ptr);
      return false;
    }
    // A device ordinal from the caller is honoured when classification could not
    // supply one (hipPointerGetAttributes reports -1 for some allocations).
    if (location.IsDevice() && location.device_id < 0) location.device_id = device;

    if (location.IsDevice()) return client.RegisterDeviceMemory(ptr, size, location.device_id);
    return client.RegisterHostShmMemory(ptr, size);
  }

  bool StillThere(const RegisteredRegion& region) override {
    if (region.kind == RegionKind::kGpuIpc) {
      // All of it, and still device memory: its address can be another allocation's by now.
      const auto ptr = reinterpret_cast<void*>(region.base);
      if (!DetectPointerLocation(ptr).IsDevice()) return false;
      mori::application::HipGemBuffer now;
      if (!mori::application::HipGemLookup(ptr, &now, /*wantFd=*/false) &&
          hipMemGetAddressRange(&now.base, &now.size, ptr) != hipSuccess) {
        (void)hipGetLastError();
        return false;
      }
      return region.base + region.size <= reinterpret_cast<uintptr_t>(now.base) + now.size;
    }
    if (!HostMemAllocator::AcquireShmAllocation(region.base, region.size)) return false;
    HostMemAllocator::ReleaseShmAllocation(region.base);
    return true;
  }
};

class StandaloneProcessClient::VirtualMemoryExporter final : public MemoryExporter {
 public:
  bool Register(StandaloneProcessClient& client, uintptr_t ptr, size_t size,
                mori::io::MemoryLocationType loc, int device) override {
    // Explicit GPU metadata also supports virtual callers without a HIP device.
    if (loc == mori::io::MemoryLocationType::CPU) {
      const auto location = DetectPointerLocation(reinterpret_cast<void*>(ptr));
      if (location.IsDevice()) {
        loc = mori::io::MemoryLocationType::GPU;
        if (location.device_id >= 0) device = location.device_id;
      }
    }
    if (ptr == 0 || size == 0 || size > std::numeric_limits<uintptr_t>::max() - ptr ||
        (loc != mori::io::MemoryLocationType::CPU && loc != mori::io::MemoryLocationType::GPU) ||
        (loc == mori::io::MemoryLocationType::GPU && device < 0))
      return false;
    ::umbp::RegisterMemoryRequest req;
    req.set_client_id(client.ClientId());
    req.set_worker_base(ptr);
    req.set_size(size);
    req.set_kind(::umbp::MEMORY_KIND_VIRTUAL);
    req.set_device_id(loc == mori::io::MemoryLocationType::GPU ? device : -1);
    if (loc == mori::io::MemoryLocationType::GPU) {
      req.set_sim_gpu(SimGpuName(device));
      if (const auto links = SimLinks::Get()) {
        req.set_sim_place(links->Place(MORI_SIM_GPU, device, reinterpret_cast<void*>(ptr)));
      }
    }
    req.set_worker_node_id(client.standalone_config_.worker_node_id);
    req.set_worker_node_address(client.standalone_config_.worker_node_address);
    for (const auto& tag : client.standalone_config_.tags) req.add_tags(tag);
    ServerCall call(client, /*ends_at_close=*/true);
    ::umbp::BoolResponse resp;
    if (!client.stub_->RegisterMemory(&call.context, req, &resp).ok() || !resp.ok()) return false;
    std::lock_guard<std::mutex> lock(client.registration_mu_);
    client.AddRegionLocked({ptr, size, RegionKind::kVirtual, req.device_id()});
    return true;
  }

  bool StillThere(const RegisteredRegion&) override { return true; }
};

StandaloneProcessClient::StandaloneProcessClient(const UMBPConfig& config) : config_(config) {
  if (!config_.standalone_process.has_value()) {
    throw std::runtime_error("StandaloneProcessClient requires UMBPConfig::standalone_process");
  }
  standalone_config_ = config_.standalone_process.value();
  if (config_.sim.enabled)
    memory_exporter_ = std::make_unique<VirtualMemoryExporter>();
  else
    memory_exporter_ = std::make_unique<RealMemoryExporter>();
  std::string error_message;
  if (!config_.Validate(&error_message)) {
    throw std::runtime_error("invalid UMBP config: " + error_message);
  }

  address_ = standalone_config_.address;
  fd_socket_path_ = DeriveFdSocketPath(address_);
  grpc::ChannelArguments channel_args = GrpcChannelArgs();
  // An idle engine keeps its connection: WatchServer takes the end of it for the
  // end of the server.
  channel_args.SetInt(GRPC_ARG_CLIENT_IDLE_TIMEOUT_MS, std::numeric_limits<int>::max());
  channel_ = grpc::CreateCustomChannel(address_, grpc::InsecureChannelCredentials(), channel_args);
  stub_ = ::umbp::UMBPStandalone::NewStub(channel_);

  MaybeAutoStart();
  if (!WaitReady(standalone_config_.startup_timeout_ms)) {
    throw std::runtime_error("StandaloneProcessClient: server is not ready at " + address_);
  }
  if (config_.sim.enabled) sim_trace_ = std::make_unique<SimTrace>(config_.sim.trace_path);
  SetPatience(standalone_config_.startup_timeout_ms);
  EnsureLifeline();
  watcher_ = std::thread(&StandaloneProcessClient::WatchServer, this);

  MORI_UMBP_INFO("[StandaloneProcessClient] connected address={} fd_socket={}", address_,
                 fd_socket_path_);
}

StandaloneProcessClient::~StandaloneProcessClient() { Close(); }

std::string StandaloneProcessClient::ClientId() {
  std::lock_guard<std::mutex> lock(registration_mu_);
  if (!client_id_.empty()) return client_id_;
  // The pid alone repeats: a worker restarted in a fresh PID namespace can
  // get its predecessor's, whose registrations the server may still hold.
  static const uint64_t incarnation =
      (uint64_t{std::random_device{}()} << 32) | std::random_device{}();
  std::ostringstream oss;
  oss << "umbp-" << getpid() << "-" << std::hex << incarnation << "-" << std::dec
      << g_client_counter.fetch_add(1);
  client_id_ = oss.str();
  return client_id_;
}

void StandaloneProcessClient::EnsureLifeline() {
  if (lifeline_fd_ >= 0) {
    pollfd lifeline{lifeline_fd_, POLLRDHUP, 0};
    // Still open unless the server that took it is gone.
    if (poll(&lifeline, 1, 0) <= 0) return;
    close(lifeline_fd_);
  }
  std::string error;
  int death_notice = -1;
  lifeline_fd_ =
      OpenLifeline(fd_socket_path_, ClientId(), /*timeout_ms=*/0, &death_notice, &error, give_up_);
  {
    std::lock_guard<std::mutex> lock(calls_mu_);
    death_notice_ = death_notice >= 0 ? DeathNotice::Open(death_notice) : nullptr;
  }
  if (lifeline_fd_ >= 0) {
    lifeline_error_.clear();
  } else if (error != lifeline_error_) {  // a server from before lifelines refuses every time
    lifeline_error_ = error;
    MORI_UMBP_WARN(
        "[StandaloneProcessClient] the server at {} will not release this process's memory if it "
        "exits without Close(): {}",
        address_, error);
  }
}

bool StandaloneProcessClient::Ping() {
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(500));
  ::umbp::Empty req;
  ::umbp::PingResponse resp;
  if (!stub_->Ping(&ctx, req, &resp).ok() || !resp.ready()) return false;
  if (resp.simulation() != config_.sim.enabled)
    throw std::runtime_error("StandaloneProcessClient: client/server sim mode mismatch");
  backend_mode_ = BackendModeFromProto(resp.deployment_mode());
  supports_ranged_io_ = resp.supports_ranged_io();
  return true;
}

bool StandaloneProcessClient::WaitReady(int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  constexpr auto kPause = std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < deadline) {
    // Unless something waits for the connection, gRPC takes seconds to make it.
    if (!channel_->WaitForConnected(std::chrono::system_clock::now() + kPause)) continue;
    if (Ping()) return true;
    std::this_thread::sleep_for(kPause);
  }
  return false;
}

void StandaloneProcessClient::MaybeAutoStart() {
  if (WaitReady(200)) return;
  if (!standalone_config_.auto_start) return;

  ScopedBootstrapLock lock;
  if (!lock.valid()) {
    MORI_UMBP_WARN("[StandaloneProcessClient] bootstrap lock unavailable; waiting for server");
    return;
  }
  if (WaitReady(200)) return;
  if (!IsLocalRankZero()) return;

  std::string bin = FindStandaloneServerBinary();
  pid_t pid = fork();
  if (pid < 0) {
    throw std::runtime_error("StandaloneProcessClient: fork() failed: " +
                             std::string(std::strerror(errno)));
  }
  if (pid == 0) {
    setsid();
    // The engine's files and sockets are not the server's to keep open, or to shut
    // down when it crashes (HangUpOnCrash).
    ForEachFd([](int fd) { return close(fd) == 0; });
    ExportServerEnv(config_, address_);
    execlp(bin.c_str(), "umbp_standalone_server", address_.c_str(), static_cast<char*>(nullptr));
    fprintf(stderr, "[UMBP ERROR] execlp('%s') failed: %s\n", bin.c_str(), std::strerror(errno));
    _exit(127);
  }
  MORI_UMBP_INFO(
      "[StandaloneProcessClient] spawned umbp_standalone_server pid={} bin={} address={}", pid, bin,
      address_);
}

bool StandaloneProcessClient::OffsetFor(uintptr_t ptr, size_t size, uint64_t* offset,
                                        uint64_t* region_base) const {
  std::lock_guard<std::mutex> lock(registration_mu_);
  return OffsetForLocked(ptr, size, offset, region_base);
}

void StandaloneProcessClient::AddRegionLocked(const RegisteredRegion& region) {
  regions_.erase(std::remove_if(regions_.begin(), regions_.end(),
                                [&](const RegisteredRegion& r) {
                                  return r.base == region.base && r.kind == region.kind;
                                }),
                 regions_.end());
  regions_.push_back(region);
}

bool StandaloneProcessClient::OffsetForLocked(uintptr_t ptr, size_t size, uint64_t* offset,
                                              uint64_t* region_base) const {
  // The newest first: one from before may lie over it that was freed without a word.
  for (auto it = regions_.rbegin(); it != regions_.rend(); ++it) {
    const RegisteredRegion& region = *it;
    if (ptr < region.base) continue;
    uintptr_t rel = ptr - region.base;
    if (rel > region.size || size > region.size - rel) continue;
    *offset = static_cast<uint64_t>(rel);
    *region_base = static_cast<uint64_t>(region.base);
    return true;
  }
  return false;
}

void StandaloneProcessClient::EncodeClasses(const KeyClasses& classes, ::umbp::PutClasses* out) {
  out->set_pool(classes.pool);
  for (uint32_t tag : classes.tags) out->add_tags(tag);
  for (uint64_t label : classes.labels) out->add_labels(label);
  // This runs on the put path with op_mutex_ held, so a server that does not
  // answer must not hold the puts (and Close) behind it: two seconds at most,
  // by the one thread that took the turn, and the next turn ten seconds on.
  constexpr int64_t kProbeDeadlineMs = 2000;
  constexpr int64_t kProbeAgainNs = 10'000'000'000;
  const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t at = pool_rules_probe_at_.load(std::memory_order_relaxed);
  if (now < at || !pool_rules_probe_at_.compare_exchange_strong(at, now + kProbeAgainNs)) return;
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(kProbeDeadlineMs));
  ::umbp::Empty req;
  ::umbp::PoolRulesStateResponse resp;
  const grpc::Status status = stub_->GetPoolRulesState(&ctx, req, &resp);
  // Any other failure (the server not up yet, the deadline) settles nothing.
  if (!status.ok() && status.error_code() != grpc::StatusCode::UNIMPLEMENTED) return;
  pool_rules_probe_at_.store(std::numeric_limits<int64_t>::max(), std::memory_order_relaxed);
  if (!status.ok()) {
    MORI_UMBP_WARN(
        "[StandaloneProcessClient] server {} predates pool rules; the classes puts carry are "
        "ignored",
        address_);
  }
}

template <typename Method, typename Request, typename Response>
grpc::Status StandaloneProcessClient::CallAttached(Method method, const Request& req,
                                                   Response& resp, bool ends_at_close) {
  ServerCall call(*this, ends_at_close);
  const grpc::Status status = ((*stub_).*method)(&call.context, req, &resp);
  if (status.ok() && resp.client_unknown()) {
    std::lock_guard<std::mutex> lock(registration_mu_);
    if (!regions_.empty()) attached_ = false;  // else there is nothing it should know
  }
  // The server died over this call. Remote data it had asked for can go on arriving
  // in the caller's memory, for as long as its NIC queues exist, and another node may
  // still be reading what was to be put there. The caller reuses that memory as soon as
  // it has the answer. Nobody asks for more, so what is under way is over soon.
  if (!ends_at_close && (status.error_code() == grpc::StatusCode::UNAVAILABLE ||
                         status.error_code() == grpc::StatusCode::CANCELLED)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  return status;
}

StandaloneProcessClient::ServerCall::ServerCall(const StandaloneProcessClient& client,
                                                bool ends_at_close)
    : client_(client) {
  std::lock_guard<std::mutex> lock(client_.calls_mu_);
  client_.calls_.emplace(&context, ends_at_close);
  if (client_.server_died_ || (ends_at_close && client_.closing_)) context.TryCancel();
}

StandaloneProcessClient::ServerCall::~ServerCall() {
  std::lock_guard<std::mutex> lock(client_.calls_mu_);
  client_.calls_.erase(&context);
}

bool StandaloneProcessClient::ServerDied() {
  std::lock_guard<std::mutex> lock(calls_mu_);
  if (death_notice_ && death_notice_->Given()) {
    death_notice_.reset();
    server_died_ = true;
    attached_ = false;
    for (const auto& [context, ends_at_close] : calls_) context->TryCancel();
  }
  return server_died_;
}

void StandaloneProcessClient::CancelRegistrations() {
  std::lock_guard<std::mutex> lock(calls_mu_);
  for (const auto& [context, ends_at_close] : calls_)
    if (ends_at_close) context->TryCancel();
}

void StandaloneProcessClient::SetPatience(std::optional<int> timeout_ms) {
  using Clock = std::chrono::steady_clock;
  const auto limit =
      timeout_ms ? Clock::now() + std::chrono::milliseconds(*timeout_ms) : Clock::time_point::max();
  give_up_ = [this, limit] {
    return closing_ || give_way_ || ServerDied() || Clock::now() >= limit;
  };
}

std::unique_lock<std::shared_timed_mutex> StandaloneProcessClient::LockAlone(int patience_ms) {
  using Clock = std::chrono::steady_clock;
  const auto limit = Clock::now() + std::chrono::milliseconds(patience_ms);
  std::unique_lock lock(op_mutex_, std::defer_lock);
  while (!lock.try_lock_for(ConnectionWatch::kPeriod)) {
    if (!attached_ && Clock::now() >= limit) break;
  }
  return lock;
}

void StandaloneProcessClient::WatchServer() {
  using Clock = std::chrono::steady_clock;
  constexpr auto kTick = ConnectionWatch::kPeriod;
  constexpr auto kRetry = std::chrono::seconds(1);
  const auto soon = [&] { return std::chrono::system_clock::now() + kTick; };
  // Looks now and then and does not wait in gRPC, where one thread at a time reads for
  // all: it would often be this one, which then has to wake the thread whose answer it
  // read. With 8 ranks that cost 5 % of the lookups.
  ConnectionWatch connection(static_cast<grpc::Channel&>(*channel_));
  std::future<void> restoring;  // not here: a server that hangs could die meanwhile
  auto next_restore = Clock::now();
  while (!closing_) {
    if (attached_ && !connection.Lost() && !ServerDied()) {
      if (external_kv_.Stale() && Clock::now() >= next_restore) {
        restoring = std::async(std::launch::async, [this] {
          external_kv_.Restore([this](const auto& change) { return SendExternalKv(change); });
        });
        next_restore = Clock::now() + kRetry;
      }
      std::this_thread::sleep_for(kTick);
      continue;
    }
    attached_ = false;
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] the server at {} went away or restarted; nothing is stored or "
        "found until it is back and has this client's memory again",
        address_);
    external_kv_.Lost();
    const auto since = Clock::now();
    auto next_attempt = since;
    while (!closing_ && !attached_) {
      if (!channel_->WaitForConnected(soon())) continue;
      if (Clock::now() < next_attempt) {
        std::this_thread::sleep_for(kTick);
        continue;
      }
      connection.Lost();  // what counts from here on is the connection Attach() uses
      attached_ = Attach();
      next_attempt = Clock::now() + kRetry;
    }
    if (attached_) {
      MORI_UMBP_WARN(
          "[StandaloneProcessClient] attached to the server at {} again after {} ms", address_,
          std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count());
    }
  }
}

bool StandaloneProcessClient::Attach() {
  // Keeps RegisterMemory, DeregisterMemory and Close out; calls go on, and miss.  Whoever
  // has it now may be waiting for a server that dies.
  std::shared_lock lk(op_mutex_, std::defer_lock);
  while (!lk.try_lock_for(ConnectionWatch::kPeriod)) {
    if (closing_ || ServerDied()) return false;
  }
  const bool ranged = supports_ranged_io_;
  std::vector<RegisteredRegion> regions;
  std::optional<::umbp::StandaloneKvIndexerConfig> kv_indexer;
  {
    std::lock_guard<std::mutex> lock(registration_mu_);
    regions = regions_;
    kv_indexer = kv_indexer_request_;
  }
  SetPatience(std::nullopt);
  try {
    ServerDied();  // the last one, not the one that answers now
    if (!Ping()) return false;
    {
      std::lock_guard<std::mutex> lock(calls_mu_);
      server_died_ = false;
    }
    EnsureLifeline();
    for (const auto& region : regions) {
      if (closing_ || give_way_) return false;
      if (ForgetIfFreed(region)) continue;
      const auto loc = region.device_id >= 0 ? mori::io::MemoryLocationType::GPU
                                             : mori::io::MemoryLocationType::CPU;
      if (!memory_exporter_->Register(*this, region.base, region.size, loc, region.device_id)) {
        MORI_UMBP_WARN("[StandaloneProcessClient] registering 0x{:x} again failed", region.base);
        return false;
      }
    }
  } catch (const std::exception& e) {
    MORI_UMBP_WARN("[StandaloneProcessClient] registering again failed: {}", e.what());
    return false;
  }
  if (kv_indexer) {
    ServerCall call(*this, /*ends_at_close=*/true);
    SetDeadline(&call.context, 5000);
    ::umbp::BoolResponse resp;
    if (!stub_->ConfigureKvIndexer(&call.context, *kv_indexer, &resp).ok() || !resp.ok()) {
      MORI_UMBP_WARN("[StandaloneProcessClient] configuring the KV Indexer again failed");
      return false;
    }
  }
  {
    std::lock_guard<std::mutex> lock(key_handle_mu_);
    key_handles_.clear();  // the old server's
  }
  if (ranged && !supports_ranged_io_) {
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] the restarted server at {} has no ranged I/O, which the one "
        "before had: ranged reads and writes will fail",
        address_);
  }
  return true;
}

bool StandaloneProcessClient::ForgetIfFreed(const RegisteredRegion& region) {
  if (memory_exporter_->StillThere(region)) return false;
  MORI_UMBP_ERROR(
      "[StandaloneProcessClient] the buffer at 0x{:x} ({} bytes) was freed while registered; it is "
      "not registered again",
      region.base, region.size);
  {
    std::lock_guard<std::mutex> lock(registration_mu_);
    regions_.erase(std::remove_if(regions_.begin(), regions_.end(),
                                  [&](const RegisteredRegion& r) {
                                    return r.base == region.base && r.kind == region.kind;
                                  }),
                   regions_.end());
  }
  if (region.kind == RegionKind::kHostShm) HostMemAllocator::ReleaseShmAllocation(region.base);
  return true;
}

bool StandaloneProcessClient::Put(const std::string& key, uintptr_t src, size_t size) {
  return Put(key, src, size, KeyClasses{});
}

bool StandaloneProcessClient::Put(const std::string& key, uintptr_t src, size_t size,
                                  const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "put", 1, size);
  if (kv_metadata_provider_) {
    const auto result = BatchPutImpl({key}, {src}, {size}, classes);
    return call.Result(!result.empty() && result.front());
  }
  if (Unavailable() || !classes.Fits(1)) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  uint64_t offset = 0;
  uint64_t region_base = 0;
  if (!OffsetFor(src, size, &offset, &region_base)) return false;
  ::umbp::PutRequest req;
  req.set_key(key);
  req.set_client_id(ClientId());
  req.set_shm_offset(offset);
  req.set_size(size);
  req.set_region_base(region_base);
  if (classes.Any()) EncodeClasses(classes, req.mutable_classes());
  ::umbp::BoolResponse resp;
  grpc::Status status = CallAttached(&Stub::Put, req, resp);
  return call.Result(status.ok() && resp.ok());
}

bool StandaloneProcessClient::Get(const std::string& key, uintptr_t dst, size_t size) {
  SimCall call(sim_trace_.get(), "get", 1, size);
  if (Unavailable()) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  uint64_t offset = 0;
  uint64_t region_base = 0;
  if (!OffsetFor(dst, size, &offset, &region_base)) return false;
  ::umbp::GetRequest req;
  req.set_key(key);
  req.set_client_id(ClientId());
  req.set_shm_offset(offset);
  req.set_size(size);
  req.set_region_base(region_base);
  ::umbp::BoolResponse resp;
  grpc::Status status = CallAttached(&Stub::Get, req, resp);
  return call.Result(status.ok() && resp.ok());
}

bool StandaloneProcessClient::Exists(const std::string& key) const {
  SimCall call(sim_trace_.get(), "exists", 1, 0);
  if (Unavailable()) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  ServerCall rpc(*this);
  SetDeadline(&rpc.context, standalone_config_.lookup_timeout_ms);
  ::umbp::KeyRequest req;
  req.set_key(key);
  ::umbp::BoolResponse resp;
  grpc::Status status = stub_->Exists(&rpc.context, req, &resp);
  if (!status.ok()) WarnLookupFailure("Exists", status, standalone_config_.lookup_timeout_ms);
  return call.Result(status.ok() && resp.ok());
}

std::vector<bool> StandaloneProcessClient::BatchPut(const std::vector<std::string>& keys,
                                                    const std::vector<uintptr_t>& srcs,
                                                    const std::vector<size_t>& sizes) {
  return BatchPut(keys, srcs, sizes, KeyClasses{});
}

std::vector<bool> StandaloneProcessClient::BatchPut(const std::vector<std::string>& keys,
                                                    const std::vector<uintptr_t>& srcs,
                                                    const std::vector<size_t>& sizes,
                                                    const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put", keys.size(), sizes);
  return call.Result(BatchPutImpl(keys, srcs, sizes, classes));
}

std::vector<bool> StandaloneProcessClient::BatchPutImpl(const std::vector<std::string>& keys,
                                                        const std::vector<uintptr_t>& srcs,
                                                        const std::vector<size_t>& sizes,
                                                        const KeyClasses& classes) {
  if (Unavailable()) return std::vector<bool>(keys.size(), false);
  ::umbp::BatchDataRequest req;
  if (kv_metadata_provider_)
    for (const auto& block : kv_metadata_provider_(keys)) EncodeKvBlock(block, req.add_kv_blocks());
  std::shared_lock lk(op_mutex_);
  if ((closed_ || closing_) && req.kv_blocks_size()) throw std::logic_error("client is closed");
  if (closed_ || keys.size() != srcs.size() || keys.size() != sizes.size() ||
      !classes.Fits(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  req.set_client_id(ClientId());
  for (size_t i = 0; i < keys.size(); ++i) {
    uint64_t offset = 0;
    uint64_t region_base = 0;
    if (!OffsetFor(srcs[i], sizes[i], &offset, &region_base)) {
      return std::vector<bool>(keys.size(), false);
    }
    req.add_keys(keys[i]);
    req.add_shm_offsets(offset);
    req.add_region_bases(region_base);
    req.add_sizes(sizes[i]);
  }
  if (classes.Any()) EncodeClasses(classes, req.mutable_classes());
  ::umbp::BatchBoolResponse resp;
  grpc::Status status = CallAttached(&Stub::BatchPut, req, resp);
  CheckKvMetadataStatus(status);
  if (!status.ok() || resp.ok_size() != static_cast<int>(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  return std::vector<bool>(resp.ok().begin(), resp.ok().end());
}

std::vector<bool> StandaloneProcessClient::BatchPutWithDepth(const std::vector<std::string>& keys,
                                                             const std::vector<uintptr_t>& srcs,
                                                             const std::vector<size_t>& sizes,
                                                             const std::vector<int>& depths) {
  return BatchPutWithDepth(keys, srcs, sizes, depths, KeyClasses{});
}

std::vector<bool> StandaloneProcessClient::BatchPutWithDepth(const std::vector<std::string>& keys,
                                                             const std::vector<uintptr_t>& srcs,
                                                             const std::vector<size_t>& sizes,
                                                             const std::vector<int>& depths,
                                                             const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put_with_depth", keys.size(), sizes);
  if (Unavailable()) return std::vector<bool>(keys.size(), false);
  ::umbp::BatchDataWithDepthRequest req;
  if (kv_metadata_provider_)
    for (const auto& block : kv_metadata_provider_(keys)) EncodeKvBlock(block, req.add_kv_blocks());
  std::shared_lock lk(op_mutex_);
  if ((closed_ || closing_) && req.kv_blocks_size()) throw std::logic_error("client is closed");
  if (closed_ || keys.size() != srcs.size() || keys.size() != sizes.size() ||
      !classes.Fits(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  req.set_client_id(ClientId());
  for (size_t i = 0; i < keys.size(); ++i) {
    uint64_t offset = 0;
    uint64_t region_base = 0;
    if (!OffsetFor(srcs[i], sizes[i], &offset, &region_base)) {
      return std::vector<bool>(keys.size(), false);
    }
    req.add_keys(keys[i]);
    req.add_shm_offsets(offset);
    req.add_region_bases(region_base);
    req.add_sizes(sizes[i]);
    req.add_depths(i < depths.size() ? depths[i] : -1);
  }
  if (classes.Any()) EncodeClasses(classes, req.mutable_classes());
  ::umbp::BatchBoolResponse resp;
  grpc::Status status = CallAttached(&Stub::BatchPutWithDepth, req, resp);
  CheckKvMetadataStatus(status);
  if (!status.ok() || resp.ok_size() != static_cast<int>(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  return call.Result(std::vector<bool>(resp.ok().begin(), resp.ok().end()));
}

std::vector<bool> StandaloneProcessClient::BatchGet(const std::vector<std::string>& keys,
                                                    const std::vector<uintptr_t>& dsts,
                                                    const std::vector<size_t>& sizes) {
  SimCall call(sim_trace_.get(), "batch_get", keys.size(), sizes);
  if (Unavailable()) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_ || keys.size() != dsts.size() || keys.size() != sizes.size()) {
    return std::vector<bool>(keys.size(), false);
  }
  ::umbp::BatchDataRequest req;
  req.set_client_id(ClientId());
  for (size_t i = 0; i < keys.size(); ++i) {
    uint64_t offset = 0;
    uint64_t region_base = 0;
    if (!OffsetFor(dsts[i], sizes[i], &offset, &region_base)) {
      return std::vector<bool>(keys.size(), false);
    }
    req.add_keys(keys[i]);
    req.add_shm_offsets(offset);
    req.add_region_bases(region_base);
    req.add_sizes(sizes[i]);
  }
  ::umbp::BatchBoolResponse resp;
  grpc::Status status = CallAttached(&Stub::BatchGet, req, resp);
  if (!status.ok() || resp.ok_size() != static_cast<int>(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  return call.Result(std::vector<bool>(resp.ok().begin(), resp.ok().end()));
}

uint64_t StandaloneProcessClient::LookupKeyHandle(const std::vector<std::string>& keys,
                                                  uint64_t* fingerprint) {
  // Nothing to name, and nothing worth remembering: a zero fingerprint tells
  // the server not to mint a handle for it.
  if (keys.empty()) {
    *fingerprint = 0;
    return 0;
  }
  // When the client cache is off, suppress server caching too by sending a zero fingerprint.
  if (KeyHandleSlots() == 0) {
    *fingerprint = 0;
    return 0;
  }
  {
    std::lock_guard<std::mutex> lock(key_handle_mu_);
    for (size_t i = 0; i < key_handles_.size(); ++i) {
      // Size and endpoints are cheap filters. Compare every key before accepting a hit.
      const KeyHandle& entry = key_handles_[i];
      if (entry.keys.size() != keys.size()) continue;
      if (entry.keys.front() != keys.front() || entry.keys.back() != keys.back()) continue;
      if (entry.keys != keys) continue;
      *fingerprint = entry.fingerprint;
      return entry.handle;
    }
  }
  *fingerprint = FingerprintKeys(keys);
  return 0;
}

size_t StandaloneProcessClient::KeyHandleSlots() {
  static const size_t slots = [] {
    size_t configured = 128;
    if (const char* raw = std::getenv("UMBP_KEY_HANDLE_SLOTS")) {
      char* end = nullptr;
      const unsigned long long parsed = std::strtoull(raw, &end, 10);
      if (end != raw && *end == '\0') configured = static_cast<size_t>(parsed);
    }
    return configured;
  }();
  return slots;
}

void StandaloneProcessClient::RememberKeyHandle(const std::vector<std::string>& keys,
                                                uint64_t handle, uint64_t fingerprint) {
  if (handle == 0) return;
  const size_t slots = KeyHandleSlots();
  if (slots == 0) return;  // a way to turn the mechanism off outright
  std::lock_guard<std::mutex> lock(key_handle_mu_);
  if (key_handles_.size() < slots) {
    key_handles_.push_back(KeyHandle{keys, handle, fingerprint});
    return;
  }
  key_handles_[key_handle_rng_() % key_handles_.size()] = KeyHandle{keys, handle, fingerprint};
}

void StandaloneProcessClient::ForgetKeyHandle(uint64_t handle) {
  std::lock_guard<std::mutex> lock(key_handle_mu_);
  key_handles_.erase(std::remove_if(key_handles_.begin(), key_handles_.end(),
                                    [handle](const KeyHandle& e) { return e.handle == handle; }),
                     key_handles_.end());
}

std::vector<bool> StandaloneProcessClient::BatchGetRanges(
    const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dsts,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets) {
  SimCall call(sim_trace_.get(), "batch_get_ranges", keys.size(), sizes);
  std::vector<bool> failed(keys.size(), false);
  if (Unavailable()) return failed;
  std::shared_lock lk(op_mutex_);
  if (closed_ || !RangeBatchShapeValid(keys.size(), dsts, sizes, src_offsets)) return failed;

  uint64_t fingerprint = 0;
  uint64_t handle = LookupKeyHandle(keys, &fingerprint);

  ::umbp::BatchRangeDataRequest req;
  req.set_client_id(ClientId());
  req.set_key_fingerprint(fingerprint);
  // The keys are deliberately NOT added here: whether they travel at all is
  // decided per attempt below, and registration_mu_ guards only the region
  // lookup that OffsetForLocked does.
  {
    std::lock_guard<std::mutex> registration_lock(registration_mu_);
    for (size_t i = 0; i < keys.size(); ++i) {
      if (dsts[i].size() > std::numeric_limits<uint32_t>::max()) return failed;
      req.add_range_counts(static_cast<uint32_t>(dsts[i].size()));
      for (size_t j = 0; j < dsts[i].size(); ++j) {
        uint64_t shm_offset = 0;
        uint64_t region_base = 0;
        if (!OffsetForLocked(dsts[i][j], sizes[i][j], &shm_offset, &region_base)) return failed;
        req.add_shm_offsets(shm_offset);
        req.add_region_bases(region_base);
        req.add_sizes(sizes[i][j]);
        req.add_object_offsets(src_offsets[i][j]);
      }
    }
  }

  // Retry an unknown handle once with the complete key list.
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (handle != 0) {
      req.set_key_handle(handle);
      req.clear_keys();
    } else {
      req.set_key_handle(0);
      req.mutable_keys()->Reserve(static_cast<int>(keys.size()));
      for (const auto& key : keys) req.add_keys(key);
    }

    ::umbp::BatchBoolResponse resp;
    const grpc::Status status = CallAttached(&Stub::BatchGetRanges, req, resp);
    if (!status.ok()) return failed;
    if (resp.key_handle_unknown()) {
      ForgetKeyHandle(handle);
      handle = 0;
      continue;
    }
    if (resp.ok_size() != static_cast<int>(keys.size())) return failed;
    RememberKeyHandle(keys, resp.key_handle(), fingerprint);
    return call.Result(std::vector<bool>(resp.ok().begin(), resp.ok().end()));
  }
  return failed;
}

std::vector<bool> StandaloneProcessClient::BatchPutRanges(
    const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
    const std::vector<std::vector<uintptr_t>>& srcs, const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& dst_offsets) {
  return BatchPutRanges(keys, object_sizes, srcs, sizes, dst_offsets, KeyClasses{});
}

std::vector<bool> StandaloneProcessClient::BatchPutRanges(
    const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
    const std::vector<std::vector<uintptr_t>>& srcs, const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& dst_offsets, const KeyClasses& classes) {
  SimCall call(sim_trace_.get(), "batch_put_ranges", keys.size(), sizes);
  std::vector<bool> failed(keys.size(), false);
  if (Unavailable()) return failed;
  ::umbp::BatchRangeDataRequest req;
  if (kv_metadata_provider_)
    for (const auto& block : kv_metadata_provider_(keys)) EncodeKvBlock(block, req.add_kv_blocks());
  std::shared_lock lk(op_mutex_);
  if ((closed_ || closing_) && req.kv_blocks_size()) throw std::logic_error("client is closed");
  if (closed_ || object_sizes.size() != keys.size() || !classes.Fits(keys.size()) ||
      !RangeBatchShapeValid(keys.size(), srcs, sizes, dst_offsets)) {
    return failed;
  }

  req.set_client_id(ClientId());
  if (classes.Any()) EncodeClasses(classes, req.mutable_classes());
  {
    std::lock_guard<std::mutex> registration_lock(registration_mu_);
    for (size_t i = 0; i < keys.size(); ++i) {
      if (srcs[i].size() > std::numeric_limits<uint32_t>::max()) return failed;
      req.add_keys(keys[i]);
      req.add_object_sizes(object_sizes[i]);
      req.add_range_counts(static_cast<uint32_t>(srcs[i].size()));
      for (size_t j = 0; j < srcs[i].size(); ++j) {
        uint64_t shm_offset = 0;
        uint64_t region_base = 0;
        if (!OffsetForLocked(srcs[i][j], sizes[i][j], &shm_offset, &region_base)) return failed;
        req.add_shm_offsets(shm_offset);
        req.add_region_bases(region_base);
        req.add_sizes(sizes[i][j]);
        req.add_object_offsets(dst_offsets[i][j]);
      }
    }
  }

  ::umbp::BatchBoolResponse resp;
  const grpc::Status status = CallAttached(&Stub::BatchPutRanges, req, resp);
  CheckKvMetadataStatus(status);
  if (!status.ok() || resp.ok_size() != static_cast<int>(keys.size())) return failed;
  return call.Result(std::vector<bool>(resp.ok().begin(), resp.ok().end()));
}

std::vector<bool> StandaloneProcessClient::BatchExists(const std::vector<std::string>& keys) const {
  SimCall call(sim_trace_.get(), "batch_exists", keys.size(), 0);
  if (Unavailable()) return std::vector<bool>(keys.size(), false);
  std::shared_lock lk(op_mutex_);
  if (closed_) return std::vector<bool>(keys.size(), false);
  ServerCall rpc(*this);
  SetDeadline(&rpc.context, standalone_config_.lookup_timeout_ms);
  ::umbp::BatchKeysRequest req;
  for (const auto& key : keys) req.add_keys(key);
  ::umbp::BatchBoolResponse resp;
  grpc::Status status = stub_->BatchExists(&rpc.context, req, &resp);
  if (!status.ok()) WarnLookupFailure("BatchExists", status, standalone_config_.lookup_timeout_ms);
  if (!status.ok() || resp.ok_size() != static_cast<int>(keys.size())) {
    return std::vector<bool>(keys.size(), false);
  }
  return call.Result(std::vector<bool>(resp.ok().begin(), resp.ok().end()));
}

size_t StandaloneProcessClient::BatchExistsConsecutive(const std::vector<std::string>& keys) const {
  SimCall call(sim_trace_.get(), "batch_exists_consecutive", keys.size(), 0);
  if (Unavailable()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  ServerCall rpc(*this);
  SetDeadline(&rpc.context, standalone_config_.lookup_timeout_ms);
  ::umbp::BatchKeysRequest req;
  for (const auto& key : keys) req.add_keys(key);
  ::umbp::CountResponse resp;
  grpc::Status status = stub_->BatchExistsConsecutive(&rpc.context, req, &resp);
  if (!status.ok())
    WarnLookupFailure("BatchExistsConsecutive", status, standalone_config_.lookup_timeout_ms);
  return call.Result(status.ok() ? static_cast<size_t>(resp.count()) : 0);
}

void StandaloneProcessClient::ConfigureKvIndexer(const KvIndexerConfig& config) {
  std::shared_lock lock(op_mutex_);
  if (closed_ || closing_) throw std::logic_error("client is closed");
  ::umbp::StandaloneKvIndexerConfig request;
  request.set_endpoint(config.endpoint);
  request.set_timeout_ms(config.timeout_ms);
  request.set_dram_pool_id(config.dram_pool_id);
  request.set_repair_interval_ms(config.repair_interval_ms);
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
  ::umbp::BoolResponse response;
  auto status = stub_->ConfigureKvIndexer(&context, request, &response);
  if (!status.ok()) throw std::runtime_error(status.error_message());
  if (!response.ok()) throw std::invalid_argument(response.error());
  if (!response.supports_kv_metadata())
    throw std::runtime_error("standalone owner requires an upgrade for batched KV metadata");
  kv_metadata_provider_ = config.metadata_provider;
  std::lock_guard<std::mutex> registration_lock(registration_mu_);
  kv_indexer_request_ = request;
}

size_t StandaloneProcessClient::BatchPrefetch(const std::vector<std::string>& keys) {
  if (Unavailable()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  ServerCall rpc(*this);
  ::umbp::BatchKeysRequest req;
  for (const auto& key : keys) req.add_keys(key);
  ::umbp::CountResponse resp;
  grpc::Status status = stub_->BatchPrefetch(&rpc.context, req, &resp);
  return status.ok() ? static_cast<size_t>(resp.count()) : 0;
}

size_t StandaloneProcessClient::BatchTouch(const std::vector<std::string>& keys) {
  if (Unavailable() || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  ServerCall rpc(*this);
  ::umbp::BatchKeysRequest req;
  for (const auto& key : keys) req.add_keys(key);
  ::umbp::CountResponse resp;
  // A server built before BatchTouch answers UNIMPLEMENTED: nothing touched.
  const grpc::Status status = stub_->BatchTouch(&rpc.context, req, &resp);
  if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
    static std::once_flag warned;
    std::call_once(warned, [this] {
      MORI_UMBP_WARN(
          "[StandaloneProcessClient] server {} predates BatchTouch; touches move nothing",
          address_);
    });
  }
  return status.ok() ? static_cast<size_t>(resp.count()) : 0;
}

size_t StandaloneProcessClient::BatchRemove(const std::vector<std::string>& keys) {
  if (closing_ || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  ServerCall rpc(*this);
  ::umbp::BatchKeysRequest req;
  for (const auto& key : keys) req.add_keys(key);
  ::umbp::CountResponse resp;
  // A server built before BatchRemove answers UNIMPLEMENTED: nothing removed.
  grpc::Status status = stub_->BatchRemove(&rpc.context, req, &resp);
  return status.ok() ? static_cast<size_t>(resp.count()) : 0;
}

size_t StandaloneProcessClient::BatchSetKeyClass(const std::string& pool,
                                                 const std::vector<std::string>& keys,
                                                 const std::vector<uint32_t>& tags,
                                                 const std::vector<uint64_t>& labels) {
  if (closing_ || keys.empty()) return 0;
  std::shared_lock lk(op_mutex_);
  if (closed_) return 0;
  ServerCall rpc(*this);
  ::umbp::KeyClassRequest req;
  req.set_pool(pool);
  for (const auto& key : keys) req.add_keys(key);
  for (uint32_t tag : tags) req.add_tags(tag);
  for (uint64_t label : labels) req.add_labels(label);
  ::umbp::CountResponse resp;
  // A server built before pool rules answers UNIMPLEMENTED: no key changes class.
  const grpc::Status status = stub_->BatchSetKeyClass(&rpc.context, req, &resp);
  if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
    static std::once_flag warned;
    std::call_once(warned, [this] {
      MORI_UMBP_WARN(
          "[StandaloneProcessClient] server {} predates pool rules; key classes are ignored",
          address_);
    });
  }
  return status.ok() ? static_cast<size_t>(resp.count()) : 0;
}

bool StandaloneProcessClient::SetPoolRules(const std::string& pool, const std::string& table_json,
                                           std::string* error) {
  const auto fail = [error](std::string reason) {
    if (error != nullptr) *error = std::move(reason);
    return false;
  };
  if (closing_) return fail("the client is closed");
  std::shared_lock lk(op_mutex_);
  if (closed_) return fail("the client is closed");
  ServerCall rpc(*this);
  ::umbp::PoolRulesRequest req;
  req.set_pool(pool);
  req.set_table_json(table_json);
  ::umbp::BoolResponse resp;
  const grpc::Status status = stub_->SetPoolRules(&rpc.context, req, &resp);
  if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
    return fail("the server predates pool rules");
  }
  if (!status.ok()) return fail(status.error_message());
  if (!resp.ok()) return fail(resp.error());
  return true;
}

std::string StandaloneProcessClient::GetPoolRulesState() {
  if (closing_) return {};
  std::shared_lock lk(op_mutex_);
  if (closed_) return {};
  ServerCall rpc(*this);
  ::umbp::Empty req;
  ::umbp::PoolRulesStateResponse resp;
  return stub_->GetPoolRulesState(&rpc.context, req, &resp).ok() ? resp.json() : std::string();
}

bool StandaloneProcessClient::ListPoolObjects(uint64_t cursor, uint64_t epoch, uint32_t max_objects,
                                              uint32_t slice_us, uint32_t gap_us,
                                              PoolObjectPage* page) {
  if (closing_ || page == nullptr) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  ServerCall rpc(*this);
  ::umbp::PoolObjectsRequest req;
  req.set_cursor(cursor);
  req.set_epoch(epoch);
  req.set_max_objects(max_objects);
  req.set_slice_us(slice_us);
  req.set_gap_us(gap_us);
  ::umbp::PoolObjectsResponse resp;
  const grpc::Status status = stub_->ListPoolObjects(&rpc.context, req, &resp);
  if (!status.ok()) {
    // UNIMPLEMENTED: an older server, or one without pool rules; the caller's "unsupported".
    // Anything else (the server shutting down, the call failing) is said, so that it is
    // not taken for a store that cannot list.
    if (status.error_code() != grpc::StatusCode::UNIMPLEMENTED) {
      MORI_UMBP_WARN("[StandaloneProcessClient] ListPoolObjects failed: {} ({})",
                     status.error_message(), static_cast<int>(status.error_code()));
    }
    return false;
  }
  if (resp.restarted()) page->records.clear();
  page->records.append(resp.records());
  page->cursor = resp.cursor();
  page->epoch = resp.epoch();
  page->done = resp.done();
  page->restarted = resp.restarted();
  page->pools.assign(resp.pools().begin(), resp.pools().end());
  page->now_unix_s = resp.now_unix_s();
  page->max_hold_ns = std::max<uint64_t>(page->max_hold_ns, resp.max_hold_ns());
  page->slices += resp.slices();
  return true;
}

bool StandaloneProcessClient::SetEvictionWatermarks(const std::string& tier, double high_watermark,
                                                    double low_watermark, std::string* error) {
  const auto fail = [error](std::string reason) {
    if (error != nullptr) *error = std::move(reason);
    return false;
  };
  if (closing_) return fail("the client is closed");
  std::shared_lock lk(op_mutex_);
  if (closed_) return fail("the client is closed");
  ServerCall rpc(*this);
  ::umbp::EvictionWatermarksRequest req;
  req.set_tier(tier);
  req.set_high_watermark(high_watermark);
  req.set_low_watermark(low_watermark);
  ::umbp::BoolResponse resp;
  const grpc::Status status = stub_->SetEvictionWatermarks(&rpc.context, req, &resp);
  if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
    return fail("the server predates run-time eviction watermarks");
  }
  if (!status.ok()) return fail(status.error_message());
  if (!resp.ok()) return fail(resp.error());
  return true;
}

bool StandaloneProcessClient::Clear() {
  SimCall call(sim_trace_.get(), "clear", 0, 0);
  if (closing_) return call.Result(true);
  const auto lk = LockAlone(/*patience_ms=*/0);
  if (!lk) return call.Result(false);
  if (closed_) return call.Result(true);
  ServerCall rpc(*this);
  ::umbp::Empty req;
  ::umbp::BoolResponse resp;
  grpc::Status status = stub_->Clear(&rpc.context, req, &resp);
  return call.Result(status.ok() && resp.ok());
}

bool StandaloneProcessClient::Flush() {
  SimCall call(sim_trace_.get(), "flush", 0, 0);
  if (closing_) return call.Result(true);
  std::shared_lock lk(op_mutex_);
  if (closed_) return call.Result(true);
  ServerCall rpc(*this);
  ::umbp::Empty req;
  ::umbp::BoolResponse resp;
  grpc::Status status = stub_->Flush(&rpc.context, req, &resp);
  return call.Result(status.ok() && resp.ok());
}

void StandaloneProcessClient::Close() {
  SimCall call(sim_trace_.get(), "close", 0, 0, -1);
  closing_ = true;
  CancelRegistrations();
  {
    std::lock_guard<std::mutex> lock(watcher_mu_);
    if (watcher_.joinable()) watcher_.join();
  }
  std::unique_lock lk(op_mutex_, std::defer_lock);
  // Nobody else looks for the server's death any more, which ends the data calls.
  while (!lk.try_lock_for(ConnectionWatch::kPeriod)) ServerDied();
  if (closed_) return;
  try {
    DeregisterMemoryLocked();
  } catch (const std::exception& error) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] deregistration during close failed: {}",
                    error.what());
  } catch (...) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] deregistration during close failed");
  }
  closed_ = true;
  if (lifeline_fd_ >= 0) close(lifeline_fd_);
  lifeline_fd_ = -1;
  stub_.reset();
  channel_.reset();
}

bool StandaloneProcessClient::RegisterMemory(uintptr_t ptr, size_t size,
                                             mori::io::MemoryLocationType loc, int device,
                                             MemoryRegistration /*mode*/) {
  SimCall call(sim_trace_.get(), "register_memory", 0, size);
  if (closing_) return false;
  const auto lk = LockAlone(standalone_config_.startup_timeout_ms);
  if (!lk) {
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] 0x{:x} is not registered: the server at {} restarted, and has "
        "not taken over in {} ms what it had before",
        ptr, address_, standalone_config_.startup_timeout_ms);
    return call.Result(false);
  }
  if (closed_) return false;
  SetPatience(standalone_config_.startup_timeout_ms);
  EnsureLifeline();
  const bool registered = memory_exporter_->Register(*this, ptr, size, loc, device);
  // A server that hung until now has the memory, and is to hear when this process ends.
  if (registered && lifeline_fd_ < 0) {
    SetPatience(standalone_config_.startup_timeout_ms);
    EnsureLifeline();
  }
  return call.Result(registered);
}

bool StandaloneProcessClient::RegisterDeviceMemory(uintptr_t ptr, size_t size, int device_id) {
  if (ptr == 0 || size == 0) return false;
  // A HIP GEM allocator buffer (mori.io.HipGemAllocator) has no IPC handle; the server
  // maps it through its dma-buf instead, on the device the allocator recorded for it.
  mori::application::HipGemBuffer gem;
  if (mori::application::HipGemLookup(reinterpret_cast<void*>(ptr), &gem, /*wantFd=*/true)) {
    return RegisterGemDeviceMemory(ptr, size, reinterpret_cast<uintptr_t>(gem.base), gem.size,
                                   gem.device, gem.dmabufFd);
  }
  ScopedHipDevice device_guard(device_id);
  if (!device_guard.IsValid()) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] failed to select GPU device {}", device_id);
    return false;
  }

  void* allocation_base = nullptr;
  size_t allocation_size = 0;
  const hipError_t range_status =
      hipMemGetAddressRange(reinterpret_cast<hipDeviceptr_t*>(&allocation_base), &allocation_size,
                            reinterpret_cast<hipDeviceptr_t>(ptr));
  if (range_status != hipSuccess || allocation_base == nullptr) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] hipMemGetAddressRange failed for ptr=0x{:x}: {}",
                    ptr, hipGetErrorString(range_status));
    (void)hipGetLastError();
    return false;
  }

  const uintptr_t allocation_address = reinterpret_cast<uintptr_t>(allocation_base);
  if (ptr < allocation_address) return false;
  const uint64_t ipc_offset = static_cast<uint64_t>(ptr - allocation_address);
  if (ipc_offset > allocation_size || size > allocation_size - ipc_offset) {
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] GPU registration range exceeds allocation: ptr=0x{:x} "
        "size={} alloc_base=0x{:x} alloc_size={}",
        ptr, size, allocation_address, allocation_size);
    return false;
  }

  hipIpcMemHandle_t handle{};
  const hipError_t handle_status = hipIpcGetMemHandle(&handle, allocation_base);
  if (handle_status != hipSuccess) {
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] hipIpcGetMemHandle failed for ptr=0x{:x}: {}. What containers "
        "need to share GPU memory is in docs/umbp-overview.md, \"Deploying the standalone server\"",
        ptr, hipGetErrorString(handle_status));
    (void)hipGetLastError();
    return false;
  }

  ::umbp::RegisterMemoryRequest req;
  req.set_client_id(ClientId());
  req.set_worker_base(ptr);
  req.set_size(size);
  req.set_worker_node_id(standalone_config_.worker_node_id);
  req.set_worker_node_address(standalone_config_.worker_node_address);
  for (const auto& tag : standalone_config_.tags) req.add_tags(tag);
  req.set_kind(::umbp::MEMORY_KIND_GPU_IPC);
  req.set_device_id(device_id);
  req.set_ipc_handle(reinterpret_cast<const char*>(&handle), sizeof(handle));
  req.set_ipc_offset(ipc_offset);
  req.set_alloc_base(allocation_address);

  ServerCall call(*this, /*ends_at_close=*/true);
  ::umbp::BoolResponse resp;
  const grpc::Status rpc_status = stub_->RegisterMemory(&call.context, req, &resp);
  if (!rpc_status.ok() || !resp.ok()) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] GPU RegisterMemory failed: {}",
                    rpc_status.ok() ? resp.error() : rpc_status.error_message());
    return false;
  }

  std::lock_guard<std::mutex> lock(registration_mu_);
  AddRegionLocked({ptr, size, RegionKind::kGpuIpc, device_id});
  return true;
}

bool StandaloneProcessClient::RegisterGemDeviceMemory(uintptr_t ptr, size_t size,
                                                      uintptr_t alloc_base, size_t alloc_size,
                                                      int device_id, int dmabuf_fd) {
  const uint64_t offset = static_cast<uint64_t>(ptr - alloc_base);
  if (ptr < alloc_base || offset > alloc_size || size > alloc_size - offset) {
    close(dmabuf_fd);
    MORI_UMBP_ERROR(
        "[StandaloneProcessClient] GPU registration range exceeds its HIP GEM buffer: "
        "ptr=0x{:x} size={} alloc_base=0x{:x} alloc_size={}",
        ptr, size, alloc_base, alloc_size);
    return false;
  }

  // The dma-buf goes over the fd socket first; the server maps it (once per buffer) and
  // holds it until the RegisterMemory below claims it.
  const std::string client_id = ClientId();
  FdRegistrationGpu gpu;
  gpu.device_id = device_id;
  gpu.alloc_base = alloc_base;
  std::string error;
  const int status = SendFdRegistration(fd_socket_path_, dmabuf_fd, client_id, ptr, alloc_size,
                                        /*timeout_ms=*/0, &error, &gpu, give_up_);
  close(dmabuf_fd);  // SCM_RIGHTS gave the server its own descriptor
  if (status != 0) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] dma-buf handoff for ptr=0x{:x} failed: {}", ptr,
                    error.empty() ? "the server could not map it" : error);
    return false;
  }

  ::umbp::RegisterMemoryRequest req;
  req.set_client_id(client_id);
  req.set_worker_base(ptr);
  req.set_size(size);
  req.set_worker_node_id(standalone_config_.worker_node_id);
  req.set_worker_node_address(standalone_config_.worker_node_address);
  for (const auto& tag : standalone_config_.tags) req.add_tags(tag);
  req.set_kind(::umbp::MEMORY_KIND_GPU_DMABUF);
  req.set_device_id(device_id);
  req.set_ipc_offset(offset);
  req.set_alloc_base(alloc_base);

  ServerCall call(*this, /*ends_at_close=*/true);
  ::umbp::BoolResponse resp;
  const grpc::Status rpc_status = stub_->RegisterMemory(&call.context, req, &resp);
  if (!rpc_status.ok() || !resp.ok()) {
    MORI_UMBP_ERROR("[StandaloneProcessClient] GPU dma-buf RegisterMemory failed: {}",
                    rpc_status.ok() ? resp.error() : rpc_status.error_message());
    return false;
  }

  // Bookkept like an IPC region: the server tears both down with the client.
  std::lock_guard<std::mutex> lock(registration_mu_);
  AddRegionLocked({ptr, size, RegionKind::kGpuIpc, device_id});
  return true;
}

bool StandaloneProcessClient::RegisterHostShmMemory(uintptr_t ptr, size_t size) {
  auto allocation = HostMemAllocator::AcquireShmAllocation(ptr, size);
  if (!allocation.has_value()) {
    throw std::runtime_error(
        "StandaloneProcessClient::RegisterMemory requires an AnonymousShm-backed host buffer");
  }

  bool acquired_kept = false;
  const std::string client_id = ClientId();
  try {
    std::string error;
    int status = SendFdRegistration(
        fd_socket_path_, allocation->fd, client_id, reinterpret_cast<uintptr_t>(allocation->base),
        allocation->mapped_size, /*timeout_ms=*/0, &error, /*gpu=*/nullptr, give_up_);
    if (status != 0) {
      throw std::runtime_error("fd handoff failed: " + error);
    }

    ::umbp::RegisterMemoryRequest req;
    req.set_client_id(client_id);
    req.set_worker_base(reinterpret_cast<uintptr_t>(allocation->base));
    req.set_size(allocation->mapped_size);
    req.set_worker_node_id(standalone_config_.worker_node_id);
    req.set_worker_node_address(standalone_config_.worker_node_address);
    for (const auto& tag : standalone_config_.tags) req.add_tags(tag);
    ServerCall call(*this, /*ends_at_close=*/true);
    ::umbp::BoolResponse resp;
    const grpc::Status rpc_status = stub_->RegisterMemory(&call.context, req, &resp);
    if (!rpc_status.ok() || !resp.ok()) {
      throw std::runtime_error("standalone RegisterMemory RPC failed: " +
                               (rpc_status.ok() ? resp.error() : rpc_status.error_message()));
    }

    const uintptr_t base = reinterpret_cast<uintptr_t>(allocation->base);
    std::lock_guard<std::mutex> lock(registration_mu_);
    const bool again = std::any_of(regions_.begin(), regions_.end(), [&](const auto& r) {
      return r.base == base && r.kind == RegionKind::kHostShm;
    });
    AddRegionLocked({base, allocation->mapped_size, RegionKind::kHostShm});
    acquired_kept = true;
    if (again) HostMemAllocator::ReleaseShmAllocation(base);  // it holds it already
  } catch (...) {
    if (!acquired_kept) {
      HostMemAllocator::ReleaseShmAllocation(reinterpret_cast<uintptr_t>(allocation->base));
    }
    throw;
  }
  return true;
}

void StandaloneProcessClient::DeregisterMemoryLocked() {
  std::string client_id;
  std::vector<RegisteredRegion> regions;
  {
    std::lock_guard<std::mutex> lock(registration_mu_);
    if (regions_.empty()) return;
    client_id = client_id_;
    regions = regions_;
  }

  // One RPC tears down all of this client's regions server-side (UnmapClient),
  // so a single DeregisterMemory call covers every region.
  ServerCall call(*this);
  // No data call is under way, so nothing uses the memory.
  SetDeadline(&call.context, standalone_config_.startup_timeout_ms);
  ::umbp::DeregisterMemoryRequest req;
  req.set_client_id(client_id);
  ::umbp::Empty resp;
  if (!stub_) throw std::runtime_error("standalone DeregisterMemory RPC has no active stub");
  const grpc::Status status = stub_->DeregisterMemory(&call.context, req, &resp);
  // A server that is gone holds nothing, and its successor is not to be given
  // these regions.
  if (!status.ok() && status.error_code() != grpc::StatusCode::UNAVAILABLE &&
      status.error_code() != grpc::StatusCode::CANCELLED &&
      status.error_code() != grpc::StatusCode::DEADLINE_EXCEEDED) {
    throw std::runtime_error("standalone DeregisterMemory RPC failed: " + status.error_message());
  }

  // One that hangs may come to this later, or never. It releases the memory when the
  // lifeline ends, and what is registered from now on belongs to another client.
  const bool hangs = status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED;
  if (hangs && lifeline_fd_ >= 0) close(std::exchange(lifeline_fd_, -1));
  {
    std::lock_guard<std::mutex> lock(registration_mu_);
    regions_.clear();
    if (hangs) client_id_.clear();
  }
  external_kv_.Lost();  // the server forgets the client as well
  for (const auto& region : regions) {
    if (region.kind == RegionKind::kHostShm) {
      HostMemAllocator::ReleaseShmAllocation(region.base);
    }
  }
}

void StandaloneProcessClient::DeregisterMemory(uintptr_t /*ptr*/) {
  SimCall call(sim_trace_.get(), "deregister_memory", 0, 0, -1);
  if (closing_) return;
  std::unique_lock lk(op_mutex_, std::defer_lock);
  // A restarted server may hang over taking the memory back. Attach() gives way then: it
  // has nothing to hand over any more.
  while (!lk.try_lock_for(ConnectionWatch::kPeriod)) {
    if (!attached_) give_way_ = true;
    if (give_way_) CancelRegistrations();
  }
  give_way_ = false;
  if (closed_) return;
  DeregisterMemoryLocked();
}

bool StandaloneProcessClient::SendExternalKv(const ExternalKvReports::Change& change,
                                             bool* master_knows) {
  using Kind = ExternalKvReports::Change::Kind;
  if (Unavailable()) return false;
  std::shared_lock lk(op_mutex_);
  if (closed_) return false;
  ::umbp::BoolResponse resp;
  const auto revoke_tier = [&](TierType tier) {
    ::umbp::StandaloneExternalKvTierRequest req;
    req.set_tier(TierToProto(tier));
    req.set_client_id(ClientId());
    return CallAttached(&Stub::RevokeAllExternalKvBlocksAtTier, req, resp, /*ends_at_close=*/true)
               .ok() &&
           !resp.client_unknown();
  };
  bool arrived;
  if (change.kind == Kind::kRevokeAll) {
    arrived =
        revoke_tier(TierType::HBM) && revoke_tier(TierType::DRAM) && revoke_tier(TierType::SSD);
  } else if (change.kind == Kind::kRevokeTier) {
    arrived = revoke_tier(change.tier);
  } else {
    ::umbp::StandaloneExternalKvMutationRequest req;
    for (const auto& hash : change.hashes) req.add_hashes(hash);
    req.set_tier(TierToProto(change.tier));
    req.set_client_id(ClientId());
    const auto method = change.kind == Kind::kReport ? &Stub::ReportExternalKvBlocks
                                                     : &Stub::RevokeExternalKvBlocks;
    arrived =
        CallAttached(method, req, resp, /*ends_at_close=*/true).ok() && !resp.client_unknown();
  }
  if (master_knows != nullptr) *master_knows = arrived && resp.ok();
  return arrived;
}

bool StandaloneProcessClient::ChangeExternalKv(const ExternalKvReports::Change& change) {
  bool master_knows = false;
  external_kv_.Apply(change, [&](const auto&) { return SendExternalKv(change, &master_knows); });
  return master_knows;
}

bool StandaloneProcessClient::ReportExternalKvBlocks(const std::vector<std::string>& hashes,
                                                     TierType tier) {
  return ChangeExternalKv({ExternalKvReports::Change::Kind::kReport, hashes, tier});
}

bool StandaloneProcessClient::RevokeExternalKvBlocks(const std::vector<std::string>& hashes,
                                                     TierType tier) {
  return ChangeExternalKv({ExternalKvReports::Change::Kind::kRevoke, hashes, tier});
}

bool StandaloneProcessClient::RevokeAllExternalKvBlocksAtTier(TierType tier) {
  return ChangeExternalKv({ExternalKvReports::Change::Kind::kRevokeTier, {}, tier});
}

std::vector<IUMBPClient::ExternalKvMatch> StandaloneProcessClient::MatchExternalKv(
    const std::vector<std::string>& hashes, bool count_as_hit) {
  if (closing_) return {};
  std::shared_lock lk(op_mutex_);
  if (closed_) return {};
  ServerCall rpc(*this);
  SetDeadline(&rpc.context, standalone_config_.lookup_timeout_ms);
  ::umbp::StandaloneMatchExternalKvRequest req;
  for (const auto& hash : hashes) req.add_hashes(hash);
  req.set_count_as_hit(count_as_hit);
  req.set_client_id(ClientId());
  ::umbp::StandaloneMatchExternalKvResponse resp;
  grpc::Status status = stub_->MatchExternalKv(&rpc.context, req, &resp);
  if (!status.ok()) {
    WarnLookupFailure("MatchExternalKv", status, standalone_config_.lookup_timeout_ms);
    return {};
  }

  std::vector<IUMBPClient::ExternalKvMatch> out;
  out.reserve(resp.matches_size());
  for (const auto& m : resp.matches()) {
    IUMBPClient::ExternalKvMatch match;
    match.node_id = m.node_id();
    match.peer_address = m.peer_address();
    for (const auto& bucket : m.hashes_by_tier()) {
      std::vector<std::string> values(bucket.hashes().begin(), bucket.hashes().end());
      match.hashes_by_tier[TierFromProto(bucket.tier())] = std::move(values);
    }
    out.push_back(std::move(match));
  }
  return out;
}

std::vector<IUMBPClient::ExternalKvHitCountEntry> StandaloneProcessClient::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes) {
  if (closing_) return {};
  std::shared_lock lk(op_mutex_);
  if (closed_) return {};
  ServerCall rpc(*this);
  SetDeadline(&rpc.context, standalone_config_.lookup_timeout_ms);
  ::umbp::StandaloneExternalKvHitCountsRequest req;
  for (const auto& hash : hashes) req.add_hashes(hash);
  req.set_client_id(ClientId());
  ::umbp::StandaloneExternalKvHitCountsResponse resp;
  grpc::Status status = stub_->GetExternalKvHitCounts(&rpc.context, req, &resp);
  if (!status.ok()) {
    WarnLookupFailure("GetExternalKvHitCounts", status, standalone_config_.lookup_timeout_ms);
    return {};
  }
  std::vector<IUMBPClient::ExternalKvHitCountEntry> out;
  out.reserve(resp.entries_size());
  for (const auto& e : resp.entries()) {
    IUMBPClient::ExternalKvHitCountEntry entry;
    entry.hash = e.hash();
    entry.hit_count_total = e.hit_count_total();
    out.push_back(std::move(entry));
  }
  return out;
}

}  // namespace mori::umbp::standalone
