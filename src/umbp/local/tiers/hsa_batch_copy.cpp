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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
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
bool HsaBatchCopyRequested() { return false; }
bool HsaBatchCopyAnyShape() { return false; }
std::vector<int> HsaBatchRelayCandidates(int, int, size_t) { return {}; }
HsaCopyStatus HsaBatchCopy(int, int, const HsaCopyFragment*, size_t, std::string* error,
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
// for are worth when a batch is small.  Called from many threads.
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
    return hsa_signal_create(1, 0, nullptr, signal) == HSA_STATUS_SUCCESS;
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

// One op's arrays.  They are sized for a full op once and kept by the thread that made them,
// so a call fills them by index and allocates nothing once they exist.  Growing four vectors
// with push_back on every call cost about 14 ns a fragment on the host that was measured,
// about as much as ROCr spends on the fragment itself.
struct Op {
  hsa_agent_t src_agent{};  // the agent whose copy engine runs the op
  std::vector<void*> src;
  std::vector<void*> dst;
  std::vector<size_t> bytes;
  std::vector<hsa_agent_t> dst_agent;
  // What dst_agent holds, so that it is rewritten only when it changes.
  hsa_agent_t dst_agent_filled{};
  size_t count = 0;  // entries in use this call
  hsa_signal_t signal{};
  bool submitted = false;
};

// 0 = finished with the copy done, -1 = finished with an error, 1 = not finished.
int WaitFor(hsa_signal_t signal, uint64_t timestamp_hz) {
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(kGiveUpSeconds);
  const uint64_t slice = timestamp_hz / 10;  // wake up now and then to look at the clock
  for (;;) {
    const hsa_signal_value_t value =
        hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, slice, HSA_WAIT_STATE_ACTIVE);
    if (value < 0) return -1;
    if (value < 1) return 0;
    if (std::chrono::steady_clock::now() >= give_up) return 1;
  }
}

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

bool HsaBatchCopyAnyShape() { return EnvAsks("UMBP_HBM_COPY_HSA_FORCE"); }

bool HsaBatchCopyEnabled() {
  static const bool enabled = [] {
    if (!HsaBatchCopyRequested()) return false;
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
          "[HsaBatchCopy] UMBP_HBM_COPY_HSA is set but HSA_SDMA_LINEAR_B2B={} is not in the "
          "environment: ROCr's other modes are slower than hipMemcpy or hang on this GPU, "
          "keeping hipMemcpy",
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

// UMBP_HBM_COPY_HSA_RELAY and UMBP_HBM_COPY_HSA_RELAY_MIN_BYTES, read once.
struct RelayConfig {
  bool on = false;
  bool all = false;
  std::vector<int> devices;
  size_t min_bytes = 1ULL << 20;
};

RelayConfig ParseRelayConfig() {
  RelayConfig config;
  if (!EnvAsks("UMBP_HBM_COPY_HSA_RELAY")) return config;
  const std::string text(std::getenv("UMBP_HBM_COPY_HSA_RELAY"));
  config.on = true;
  if (text == "all") {
    config.all = true;
  } else {
    size_t start = 0;
    while (start <= text.size()) {
      const size_t comma = text.find(',', start);
      const std::string token =
          text.substr(start, comma == std::string::npos ? comma : comma - start);
      char* end = nullptr;
      const long device = std::strtol(token.c_str(), &end, 10);
      if (!token.empty() && end != nullptr && *end == '\0' && device >= 0) {
        config.devices.push_back(static_cast<int>(device));
      } else {
        MORI_UMBP_WARN(
            "[HsaBatchCopy] UMBP_HBM_COPY_HSA_RELAY: '{}' is not a device ordinal, ignored", token);
      }
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
    config.on = !config.devices.empty();
  }
  if (const char* min = std::getenv("UMBP_HBM_COPY_HSA_RELAY_MIN_BYTES")) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(min, &end, 10);
    if (end != min && *end == '\0') config.min_bytes = static_cast<size_t>(value);
  }
  return config;
}

const RelayConfig& Relays() {
  static const RelayConfig config = ParseRelayConfig();
  return config;
}

}  // namespace

std::vector<int> HsaBatchRelayCandidates(int src_device, int dst_device, size_t bytes) {
  std::vector<int> candidates;
  if (src_device < 0 || dst_device < 0 || src_device == dst_device) return candidates;
  const RelayConfig& config = Relays();
  if (!config.on || bytes < config.min_bytes || !HsaBatchCopyEnabled()) return candidates;
  const Agents& agents = GetAgents();
  auto add = [&](int device) {
    if (device >= 0 && static_cast<size_t>(device) < agents.gpu.size() &&
        agents.gpu[device].handle != 0 && device != src_device && device != dst_device &&
        std::find(candidates.begin(), candidates.end(), device) == candidates.end()) {
      candidates.push_back(device);
    }
  };
  if (config.all) {
    for (size_t device = 0; device < agents.gpu.size(); ++device) add(static_cast<int>(device));
  } else {
    for (const int device : config.devices) add(device);
  }
  return candidates;
}

HsaCopyStatus HsaBatchCopy(int src_device, int dst_device, const HsaCopyFragment* fragments,
                           size_t count, std::string* error,
                           const std::vector<int>& relay_devices) {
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
  // (GPU -> GPU only; never the source or destination, and never a repeat).
  thread_local std::vector<hsa_agent_t> path_agent;
  path_agent.assign(1, src_agent);
  if (src_device >= 0 && dst_device >= 0 && !relay_devices.empty()) {
    std::vector<int> used{src_device, dst_device};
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

  // This thread's ops, kept between calls.  Only the first op_count are used by this call.
  // Fragments are dealt out in order, evenly, one run to a path; an op holds the
  // fragments of one path, because one op has one source agent.
  const size_t per_op = HsaBatchCopyEntriesPerOp();
  thread_local std::vector<Op> op_buffers;
  size_t op_count = 0;
  size_t begin = 0;
  for (size_t path = 0; path < paths; ++path) {
    const size_t end = begin + count / paths + (path < count % paths ? 1 : 0);
    bool new_path = true;
    for (size_t i = begin; i < end; ++i) {
      if (fragments[i].bytes == 0) continue;
      if (new_path || op_buffers[op_count - 1].count == per_op) {
        if (op_buffers.size() == op_count) op_buffers.emplace_back();
        Op& fresh = op_buffers[op_count++];
        fresh.src_agent = path_agent[path];
        fresh.count = 0;
        fresh.submitted = false;
        if (fresh.src.size() < per_op) {
          fresh.src.resize(per_op);
          fresh.dst.resize(per_op);
          fresh.bytes.resize(per_op);
          fresh.dst_agent.resize(per_op);
          fresh.dst_agent_filled = hsa_agent_t{};  // the new entries are not filled yet
        }
        if (fresh.dst_agent_filled.handle != dst_agent.handle) {
          std::fill(fresh.dst_agent.begin(), fresh.dst_agent.end(), dst_agent);
          fresh.dst_agent_filled = dst_agent;
        }
        new_path = false;
      }
      Op& op = op_buffers[op_count - 1];
      op.src[op.count] = const_cast<void*>(fragments[i].src);
      op.dst[op.count] = fragments[i].dst;
      op.bytes[op.count] = fragments[i].bytes;
      ++op.count;
    }
    begin = end;
  }

  std::string failure;
  for (size_t o = 0; o < op_count; ++o) {
    Op& op = op_buffers[o];
    if (!Signals().Acquire(&op.signal)) {
      failure = "hsa_signal_create failed";
      break;
    }
    hsa_signal_store_relaxed(op.signal, 1);
    hsa_amd_memory_copy_op_t copy{};
    copy.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    copy.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    copy.num_entries = static_cast<uint16_t>(op.count);
    copy.completion_signal = op.signal;
    copy.src_list = op.src.data();
    copy.src_agent = op.src_agent;
    copy.dst_list = op.dst.data();
    copy.dst_agent_list = op.dst_agent.data();
    copy.size_list = op.bytes.data();
    const hsa_status_t status = hsa_amd_memory_async_batch_copy(&copy, 1, 0, nullptr);
    if (status != HSA_STATUS_SUCCESS) {
      Signals().Release(op.signal);
      failure = "hsa_amd_memory_async_batch_copy status " + std::to_string(status);
      break;
    }
    op.submitted = true;
  }

  // Every op that went out is waited for, whatever happened to the others: a
  // destination is not free to be rewritten until its copy has finished.
  bool timed_out = false;
  for (size_t o = 0; o < op_count; ++o) {
    Op& op = op_buffers[o];
    if (!op.submitted) continue;
    const int outcome = WaitFor(op.signal, agents.timestamp_hz);
    if (outcome == 1) {
      timed_out = true;  // the signal is leaked on purpose: the copy may still write to it
    } else {
      Signals().Release(op.signal);
      if (outcome < 0 && failure.empty()) failure = "a copy finished with an error";
    }
  }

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
