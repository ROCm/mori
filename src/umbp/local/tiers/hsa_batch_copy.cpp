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
#include "umbp/common/hsa_batch_copy.h"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

namespace {

// Whether every GPU of this host is a gfx12.5 (gfx1250).  Read from KFD's topology and not
// from HIP, so that it can be asked before the process makes its first HIP call, which is
// when ROCr reads HSA_SDMA_LINEAR_B2B.  The same test as AnvilLib::isGfx1250 in
// mori_application (src/application/transport/sdma/anvil.cpp), which umbp_core does not
// link and which is private to AnvilLib.
bool HostGpusAreGfx125() {
  static const bool result = [] {
    bool any_gpu = false;
    for (int node = 0;; ++node) {
      std::ifstream properties("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) +
                               "/properties");
      if (!properties) break;  // the nodes are numbered from 0 without gaps
      // Line by line: some kernels put a text line ("name gfx1250") among the numbers.
      std::string line;
      while (std::getline(properties, line)) {
        std::istringstream fields(line);
        std::string key;
        long version = 0;
        if (!(fields >> key >> version) || key != "gfx_target_version" || version == 0) continue;
        any_gpu = true;  // version 0 is a CPU node
        // libhsakmt's EngineId: major = v / 10000 % 100, minor = v / 100 % 100.
        if (version / 10000 % 100 != 12 || version / 100 % 100 != 5) return false;
      }
    }
    return any_gpu;
  }();
  return result;
}

}  // namespace

const char* HsaSdmaLinearB2bValue() { return HostGpusAreGfx125() ? "0" : "1"; }

// 4096 entries to an op.  Every op is a reservation in the engines' queues and a completion
// signal, so fewer ops cost less: against ops of 1024, about 15 % on gfx1250 and 2 to 4 % on
// gfx9 (one engine there) for fragments of 2 to 8 KiB.  Ops of 8192 or of all the fragments
// are slower again on gfx1250 for fragments over 4 KiB, because no engine starts before every
// fragment has been given to one.  ROCr 1.21 accepted ops of up to 8192 entries on gfx1250
// and of up to 8000 on gfx950.
size_t HsaBatchCopyEntriesPerOp() { return 4096; }

#ifndef HSA_AMD_MEMORY_COPY_OP_VERSION

// The installed ROCr headers predate hsa_amd_memory_async_batch_copy.
bool HsaBatchCopyEnabled() { return false; }
bool HsaBatchCopyAvailable() { return false; }
bool L1HsaBatchCopyRequested() { return false; }
bool HsaBatchCopyRequested() { return false; }
bool HsaBatchCopyAnyShape() { return false; }
std::vector<int> HsaBatchRelayCandidates(int, int, size_t) { return {}; }
std::vector<int> L1HsaBatchRelayCandidates(int, int, size_t) { return {}; }
HsaCopyStatus HsaBatchCopy(int, int, const HsaCopyList&, std::string* error,
                           const std::vector<int>&) {
  *error = "ROCr headers have no hsa_amd_memory_async_batch_copy";
  return HsaCopyStatus::kNotTaken;
}
uint64_t HsaBatchCopyCount() { return 0; }
uint64_t HsaBatchRelayCount() { return 0; }

#else

namespace {

// One op carries up to HsaBatchCopyEntriesPerOp() fragments.  A call with several ops in
// it hangs when ROCr is not in back-to-back mode and is slower than separate calls when
// it is, so every op is its own call.

// A batch not finished by then is given up on.
constexpr uint64_t kGiveUpSeconds = 30;

// HIP device ordinal -> HSA agent, and the host's agent.
struct Agents {
  bool ok = false;
  hsa_agent_t cpu{};
  std::vector<hsa_agent_t> gpu;
  uint64_t timestamp_hz = 0;
};

Agents BuildAgents() {
  Agents agents;
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
    (void)hipGetLastError();
    return agents;
  }
  // hipGetDeviceCount has brought ROCr up; hsa_init only adds a reference.
  if (hsa_init() != HSA_STATUS_SUCCESS) return agents;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &agents.timestamp_hz) !=
      HSA_STATUS_SUCCESS) {
    return agents;
  }

  // A bus address alone repeats across PCI segments, so the domain is matched too.
  std::vector<uint32_t> bdf(devices, UINT32_MAX);
  std::vector<uint32_t> domains(devices, UINT32_MAX);
  for (int device = 0; device < devices; ++device) {
    char bus[64];
    unsigned domain = 0, b = 0, d = 0, f = 0;
    if (hipDeviceGetPCIBusId(bus, sizeof(bus), device) != hipSuccess ||
        std::sscanf(bus, "%x:%x:%x.%x", &domain, &b, &d, &f) != 4) {
      (void)hipGetLastError();
      continue;
    }
    bdf[device] = (b << 8) | (d << 3) | f;
    domains[device] = domain;
  }

  agents.gpu.assign(devices, hsa_agent_t{});
  struct Walk {
    Agents* agents;
    const std::vector<uint32_t>* bdf;
    const std::vector<uint32_t>* domains;
  } walk{&agents, &bdf, &domains};
  hsa_iterate_agents(
      [](hsa_agent_t agent, void* data) {
        auto* w = static_cast<Walk*>(data);
        hsa_device_type_t type;
        hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
        if (type == HSA_DEVICE_TYPE_CPU && w->agents->cpu.handle == 0) w->agents->cpu = agent;
        if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
        uint32_t id = 0, domain = 0;
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &id);
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN),
                           &domain);
        for (size_t device = 0; device < w->bdf->size(); ++device) {
          if ((*w->bdf)[device] == id && (*w->domains)[device] == domain) {
            w->agents->gpu[device] = agent;
          }
        }
        return HSA_STATUS_SUCCESS;
      },
      &walk);
  agents.ok = agents.cpu.handle != 0;
  return agents;
}

const Agents& GetAgents() {
  static const Agents agents = BuildAgents();
  return agents;
}

// Completion signals, reused: creating one costs more than the copies it waits
// for are worth when a batch is small.  Called from many threads.  They raise no
// interrupt: WaitFor polls them anyway, and on gfx1250 ROCr ends a batch whose signal
// raises one with a step of its own (it polls every engine's part, then a fence and a
// trap), which costs 1 to 5 us a call.
class SignalPool {
 public:
  bool Acquire(hsa_signal_t* signal) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!idle_.empty()) {
        *signal = idle_.back();
        idle_.pop_back();
        return true;
      }
    }
    return hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, signal) ==
           HSA_STATUS_SUCCESS;
  }
  void Release(hsa_signal_t signal) {
    std::lock_guard<std::mutex> lock(mutex_);
    idle_.push_back(signal);
  }

 private:
  std::mutex mutex_;
  std::vector<hsa_signal_t> idle_;
};

SignalPool& Signals() {
  // Never destroyed: worker threads can still be copying during static teardown.
  static SignalPool* pool = new SignalPool();
  return *pool;
}

// Latches on the first batch that could not be accounted for.  Whatever stopped
// one will stop the next, and the callers still have hipMemcpy.
std::atomic<bool>& Latched() {
  static std::atomic<bool> latched{false};
  return latched;
}

std::atomic<uint64_t>& Completed() {
  static std::atomic<uint64_t> completed{0};
  return completed;
}

std::atomic<uint64_t>& Relayed() {
  static std::atomic<uint64_t> relayed{0};
  return relayed;
}

// One op: a run of up to HsaBatchCopyEntriesPerOp() fragments for one copy engine.
struct Op {
  hsa_signal_t signal{};  // kept from call to call; 0 until the op first goes out
  bool submitted = false;
};

// What a thread keeps for the path it submits, between calls.  The ops keep their signals,
// so that a call takes none from the pool: two paths' threads taking signals at the same
// time wait for each other on the pool's mutex.  They go back to the pool with the thread.
struct PathOps {
  PathOps() = default;
  PathOps(const PathOps&) = delete;
  PathOps& operator=(const PathOps&) = delete;
  ~PathOps() {
    for (const Op& op : ops) {
      if (op.signal.handle != 0) Signals().Release(op.signal);
    }
  }

  std::vector<Op> ops;
  size_t used = 0;  // ops this call started on
  // dst_agent_list for every op: the destination's agent in every entry.
  std::vector<hsa_agent_t> dst_agents;
};

// 0 = finished with the copy done, -1 = finished with an error, 1 = not finished.
int WaitFor(hsa_signal_t signal, uint64_t timestamp_hz,
            std::chrono::steady_clock::time_point give_up) {
  const uint64_t slice = timestamp_hz / 10;  // wake up now and then to look at the clock
  for (;;) {
    const auto ready = hsa_signal_load_scacquire(signal);
    if (ready < 0) return -1;
    if (ready < 1) return 0;
    if (std::chrono::steady_clock::now() >= give_up) return 1;
    const hsa_signal_value_t value =
        hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, slice, HSA_WAIT_STATE_ACTIVE);
    if (value < 0) return -1;
    if (value < 1) return 0;
    if (std::chrono::steady_clock::now() >= give_up) return 1;
  }
}

// One path of a batch: fragments [first, first + count) of `list` for the copy engine of
// `src_agent`, up to HsaBatchCopyEntriesPerOp() to an op.  ROCr reads every op's entries
// straight from `list`.  Sets path->used to the ops this call started on; one that did not
// go out has `submitted` false.  Stops at the first op that does not go out and returns why;
// "" when all went out.
std::string SubmitPath(const HsaCopyList& list, size_t first, size_t count, hsa_agent_t src_agent,
                       hsa_agent_t dst_agent, PathOps* path) {
  const size_t per_op = HsaBatchCopyEntriesPerOp();
  if (path->dst_agents.size() < per_op || path->dst_agents[0].handle != dst_agent.handle) {
    path->dst_agents.assign(per_op, dst_agent);
  }
  path->used = 0;
  for (size_t at = first; at < first + count; at += per_op) {
    if (path->ops.size() == path->used) path->ops.emplace_back();
    Op& op = path->ops[path->used++];
    op.submitted = false;
    if (op.signal.handle == 0 && !Signals().Acquire(&op.signal)) {
      return "hsa_amd_signal_create failed";
    }
    hsa_signal_store_relaxed(op.signal, 1);
    hsa_amd_memory_copy_op_t copy{};
    copy.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    copy.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    copy.num_entries = static_cast<uint16_t>(std::min(per_op, first + count - at));
    copy.completion_signal = op.signal;
    // ROCr only reads the lists; its struct does not say const.
    copy.src_list = const_cast<void**>(list.src() + at);
    copy.src_agent = src_agent;
    copy.dst_list = const_cast<void**>(list.dst() + at);
    copy.dst_agent_list = path->dst_agents.data();
    copy.size_list = const_cast<size_t*>(list.bytes() + at);
    const hsa_status_t status = hsa_amd_memory_async_batch_copy(&copy, 1, 0, nullptr);
    if (status != HSA_STATUS_SUCCESS) {
      return "hsa_amd_memory_async_batch_copy status " + std::to_string(status);
    }
    op.submitted = true;
  }
  return {};
}

inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

// How long a submit helper keeps polling for its next path after one, before it sleeps.
// Waking a sleeping thread costs tens of microseconds, about what handing a few thousand
// fragments to ROCr costs, so a caller that copies batch after batch should find it awake.
constexpr auto kHelperSpin = std::chrono::microseconds(50);

// A thread that hands one path's ops to ROCr for the thread that owns it.  Handing a
// fragment to ROCr costs CPU time (about 22 ns on gfx1250, where a batch of small fragments
// takes longer to submit than to copy), and ROCr takes the ops of different agents in
// parallel, so the paths are submitted by as many threads.
class SubmitHelper {
 public:
  SubmitHelper() : thread_([this] { Run(); }) {}
  ~SubmitHelper() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_.store(true);
    }
    wake_.notify_one();
    thread_.join();
  }
  SubmitHelper(const SubmitHelper&) = delete;
  SubmitHelper& operator=(const SubmitHelper&) = delete;

  // Starts on one path (see SubmitPath).  `list` must stay as it is until Finish() returns.
  void Post(const HsaCopyList* list, size_t first, size_t count, hsa_agent_t src_agent,
            hsa_agent_t dst_agent) {
    list_ = list;
    first_ = first;
    count_ = count;
    src_agent_ = src_agent;
    dst_agent_ = dst_agent;
    posted_.store(posted_.load(std::memory_order_relaxed) + 1);
    // With posted_ and sleeping_ both sequentially consistent, either the helper sees the
    // new job before it waits or this sees it waiting: no wake-up is lost.
    if (sleeping_.load()) {
      std::lock_guard<std::mutex> lock(mutex_);
      wake_.notify_one();
    }
  }

  // Waits for the posted path to be submitted; returns what SubmitPath returned.
  const std::string& Finish() {
    const uint64_t posted = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != posted) CpuRelax();
    return failure_;
  }

  // The ops of the last path, after Finish().
  PathOps& path() { return path_; }

 private:
  void Run() {
    uint64_t seen = 0;
    for (;;) {
      const auto spin_until = std::chrono::steady_clock::now() + kHelperSpin;
      while (posted_.load() == seen && !stop_.load() &&
             std::chrono::steady_clock::now() < spin_until) {
        CpuRelax();
      }
      if (posted_.load() == seen) {
        std::unique_lock<std::mutex> lock(mutex_);
        sleeping_.store(true);
        wake_.wait(lock, [&] { return stop_.load() || posted_.load() != seen; });
        sleeping_.store(false);
      }
      if (posted_.load() == seen) return;  // stopped, with nothing posted
      seen = posted_.load();
      failure_ = SubmitPath(*list_, first_, count_, src_agent_, dst_agent_, &path_);
      done_.store(seen, std::memory_order_release);
    }
  }

  const HsaCopyList* list_ = nullptr;
  size_t first_ = 0;
  size_t count_ = 0;
  hsa_agent_t src_agent_{};
  hsa_agent_t dst_agent_{};
  PathOps path_;
  std::string failure_;
  std::atomic<uint64_t> posted_{0};
  std::atomic<uint64_t> done_{0};
  std::atomic<bool> sleeping_{false};
  std::atomic<bool> stop_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::thread thread_;  // last: it starts on members that must exist already
};

}  // namespace

namespace {

// Set, and not "", "0", "off" or "false".
bool EnvAsks(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) return false;
  const std::string text(value);
  return !text.empty() && text != "0" && text != "off" && text != "false";
}

}  // namespace

bool HsaBatchCopyRequested() { return EnvAsks("UMBP_HBM_COPY_HSA"); }
bool L1HsaBatchCopyRequested() { return EnvAsks("UMBP_L1_HSA_BATCH"); }

bool HsaBatchCopyAnyShape() { return EnvAsks("UMBP_HBM_COPY_HSA_FORCE"); }

bool HsaBatchCopyEnabled() { return HsaBatchCopyRequested() && HsaBatchCopyAvailable(); }

bool HsaBatchCopyAvailable() {
  static const bool enabled = [] {
    // gfx9 needs ROCr's back-to-back mode (HSA_SDMA_LINEAR_B2B=1).  On gfx1250 the mode that
    // fans the fragments out over the engines, HSA_SDMA_LINEAR_B2B=0, is about twice as fast
    // for fragments of 2 to 8 KiB, and back-to-back still works, only slower.
    const char* want = HsaSdmaLinearB2bValue();
    const char* b2b = std::getenv("HSA_SDMA_LINEAR_B2B");
    const bool fan_out_host = std::strcmp(want, "0") == 0;
    const bool acceptable = b2b != nullptr && (std::strcmp(b2b, want) == 0 ||
                                               (fan_out_host && std::strcmp(b2b, "1") == 0));
    if (!acceptable) {
      MORI_UMBP_WARN(
          "[HsaBatchCopy] a caller asked for the batch copy but HSA_SDMA_LINEAR_B2B={} is not "
          "in the environment: ROCr's other modes are slower than hipMemcpy or hang on this "
          "GPU, keeping hipMemcpy",
          want);
      return false;
    }
    if (fan_out_host && std::strcmp(b2b, want) != 0) {
      MORI_UMBP_WARN(
          "[HsaBatchCopy] HSA_SDMA_LINEAR_B2B=1 on gfx1250: the batch copy works but is "
          "about twice as slow as with HSA_SDMA_LINEAR_B2B=0 for fragments of 2 to 8 KiB");
    }
    if (!GetAgents().ok) {
      MORI_UMBP_WARN("[HsaBatchCopy] no HSA agents, keeping hipMemcpy");
      return false;
    }
    MORI_UMBP_INFO("[HsaBatchCopy] SDMA batch copies enabled");
    return true;
  }();
  return enabled && !Latched().load(std::memory_order_relaxed);
}

uint64_t HsaBatchCopyCount() { return Completed().load(std::memory_order_relaxed); }

uint64_t HsaBatchRelayCount() { return Relayed().load(std::memory_order_relaxed); }

namespace {

// UMBP_HBM_COPY_HSA_RELAY and UMBP_HBM_COPY_HSA_RELAY_MIN_BYTES, or the L1 pair
// UMBP_L1_HSA_RELAY and UMBP_L1_HSA_RELAY_MIN_BYTES, read once.
struct RelayConfig {
  bool on = false;
  bool all = false;
  bool pull = false;  // the destination's own engines as well
  std::vector<int> devices;
  size_t min_bytes = 1ULL << 20;
};

RelayConfig ParseRelayConfig(const char* name, const char* min_name) {
  RelayConfig config;
  if (!EnvAsks(name)) return config;
  const std::string text(std::getenv(name));
  size_t start = 0;
  while (start <= text.size()) {
    const size_t comma = text.find(',', start);
    const std::string token =
        text.substr(start, comma == std::string::npos ? comma : comma - start);
    char* end = nullptr;
    const long device = std::strtol(token.c_str(), &end, 10);
    if (token == "all") {
      config.all = true;
    } else if (token == "pull") {
      config.pull = true;
    } else if (!token.empty() && end != nullptr && *end == '\0' && device >= 0) {
      config.devices.push_back(static_cast<int>(device));
    } else {
      MORI_UMBP_WARN("[HsaBatchCopy] {}: '{}' is not 'all', 'pull' or a device ordinal, ignored",
                     name, token);
    }
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  config.on = config.all || config.pull || !config.devices.empty();
  if (const char* min = std::getenv(min_name)) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(min, &end, 10);
    if (end != min && *end == '\0') config.min_bytes = static_cast<size_t>(value);
  }
  return config;
}

const RelayConfig& Relays() {
  static const RelayConfig config =
      ParseRelayConfig("UMBP_HBM_COPY_HSA_RELAY", "UMBP_HBM_COPY_HSA_RELAY_MIN_BYTES");
  return config;
}

const RelayConfig& L1Relays() {
  static const RelayConfig config =
      ParseRelayConfig("UMBP_L1_HSA_RELAY", "UMBP_L1_HSA_RELAY_MIN_BYTES");
  return config;
}

std::vector<int> RelayCandidates(const RelayConfig& config, bool enabled, int src_device,
                                 int dst_device, size_t bytes) {
  std::vector<int> candidates;
  if (src_device < 0 || dst_device < 0 || src_device == dst_device) return candidates;
  if (!config.on || bytes < config.min_bytes || !enabled) return candidates;
  const Agents& agents = GetAgents();
  const auto has_agent = [&](int device) {
    return device >= 0 && static_cast<size_t>(device) < agents.gpu.size() &&
           agents.gpu[device].handle != 0;
  };
  if (config.pull && has_agent(dst_device)) candidates.push_back(dst_device);
  auto add = [&](int device) {
    if (has_agent(device) && device != src_device && device != dst_device &&
        std::find(candidates.begin(), candidates.end(), device) == candidates.end()) {
      candidates.push_back(device);
    }
  };
  if (config.all) {
    for (size_t device = 0; device < agents.gpu.size(); ++device) add(static_cast<int>(device));
  }
  for (const int device : config.devices) add(device);
  return candidates;
}

}  // namespace

std::vector<int> HsaBatchRelayCandidates(int src_device, int dst_device, size_t bytes) {
  return RelayCandidates(Relays(), HsaBatchCopyEnabled(), src_device, dst_device, bytes);
}

std::vector<int> L1HsaBatchRelayCandidates(int src_device, int dst_device, size_t bytes) {
  return RelayCandidates(L1Relays(), L1HsaBatchCopyRequested() && HsaBatchCopyAvailable(),
                         src_device, dst_device, bytes);
}

HsaCopyStatus HsaBatchCopy(int src_device, int dst_device, const HsaCopyList& fragments,
                           std::string* error, const std::vector<int>& relay_devices) {
  const size_t count = fragments.size();
  const Agents& agents = GetAgents();
  auto agent_of = [&agents](int device, hsa_agent_t* agent) {
    if (device < 0) {
      *agent = agents.cpu;
    } else if (static_cast<size_t>(device) < agents.gpu.size() && agents.gpu[device].handle != 0) {
      *agent = agents.gpu[device];
    } else {
      return false;
    }
    return true;
  };
  hsa_agent_t src_agent{}, dst_agent{};
  if (!agents.ok || !agent_of(src_device, &src_agent) || !agent_of(dst_device, &dst_agent)) {
    *error = "no HSA agent for device " + std::to_string(src_device) + " -> " +
             std::to_string(dst_device);
    return HsaCopyStatus::kNotTaken;
  }

  // The paths a batch goes over: the source's own engine, then one per relay
  // (GPU -> GPU only; the destination's own engine at most once, never the source, and
  // never a repeat).
  thread_local std::vector<hsa_agent_t> path_agent;
  path_agent.assign(1, src_agent);
  if (src_device >= 0 && dst_device >= 0 && !relay_devices.empty()) {
    std::vector<int> used{src_device};
    for (const int relay : relay_devices) {
      hsa_agent_t agent{};
      if (relay < 0 || std::find(used.begin(), used.end(), relay) != used.end() ||
          !agent_of(relay, &agent)) {
        continue;
      }
      used.push_back(relay);
      path_agent.push_back(agent);
    }
  }
  const size_t paths = std::max<size_t>(1, std::min(path_agent.size(), count));

  // Fragments are dealt out in order, evenly, one run to a path.  Path 0 is submitted by
  // this thread, every other path by a helper thread of this thread, all at once.  The
  // helpers and this thread's ops are made on first use and live as long as this thread.
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(kGiveUpSeconds);
  thread_local PathOps own;
  thread_local std::vector<std::unique_ptr<SubmitHelper> > helpers;
  while (helpers.size() + 1 < paths) helpers.push_back(std::make_unique<SubmitHelper>());
  const size_t own_count = count / paths + (count % paths > 0 ? 1 : 0);
  size_t begin = own_count;
  for (size_t path = 1; path < paths; ++path) {
    const size_t share = count / paths + (path < count % paths ? 1 : 0);
    helpers[path - 1]->Post(&fragments, begin, share, path_agent[path], dst_agent);
    begin += share;
  }
  std::string failure = SubmitPath(fragments, 0, own_count, path_agent[0], dst_agent, &own);
  for (size_t path = 1; path < paths; ++path) {
    const std::string& theirs = helpers[path - 1]->Finish();
    if (failure.empty()) failure = theirs;
  }

  // Every op that went out is waited for, whatever happened to the others: a
  // destination is not free to be rewritten until its copy has finished.
  bool timed_out = false;
  auto wait_for = [&](PathOps& path) {
    for (size_t o = 0; o < path.used; ++o) {
      Op& op = path.ops[o];
      if (!op.submitted) continue;
      const int outcome = WaitFor(op.signal, agents.timestamp_hz, give_up);
      if (outcome == 1) {
        timed_out = true;
        op.signal = hsa_signal_t{};  // leaked on purpose: the copy may still write to it
      } else if (outcome < 0 && failure.empty()) {
        failure = "a copy finished with an error";
      }
    }
  };
  wait_for(own);
  for (size_t path = 1; path < paths; ++path) wait_for(helpers[path - 1]->path());

  if (timed_out) {
    Latched().store(true, std::memory_order_relaxed);
    *error = "gave up waiting " + std::to_string(kGiveUpSeconds) + " s for a copy";
    MORI_UMBP_ERROR("[HsaBatchCopy] {}, disabling the HSA copy path", *error);
    return HsaCopyStatus::kFailed;
  }
  if (!failure.empty()) {
    *error = failure;
    return HsaCopyStatus::kNotTaken;
  }
  Completed().fetch_add(1, std::memory_order_relaxed);
  if (paths > 1) {
    static std::once_flag logged;
    std::call_once(logged, [&] {
      MORI_UMBP_INFO(
          "[HsaBatchCopy] first batch over relays: GPU {} -> GPU {} on {} copy engines (the "
          "source's and {} relay GPU(s))",
          src_device, dst_device, paths, paths - 1);
    });
    Relayed().fetch_add(1, std::memory_order_relaxed);
  }
  return HsaCopyStatus::kDone;
}

#endif  // HSA_AMD_MEMORY_COPY_OP_VERSION

}  // namespace mori::umbp
