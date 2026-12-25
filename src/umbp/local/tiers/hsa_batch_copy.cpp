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
#include <memory>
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
bool HsaBatchCopyAvailable() { return false; }
bool L1HsaBatchCopyRequested() { return false; }
bool HsaBatchCopyRequested() { return false; }
bool HsaBatchCopyAnyShape() { return false; }
HsaCopyStatus HsaBatchCopy(int, int, const HsaCopyFragment*, size_t, std::string* error) {
  *error = "ROCr headers have no hsa_amd_memory_async_batch_copy";
  return HsaCopyStatus::kNotTaken;
}
void HsaBatchCopyMany(HsaCopyBatch* batches, size_t count) {
  for (size_t b = 0; b < count; ++b) {
    batches[b].status = HsaCopyStatus::kNotTaken;
    batches[b].error = "ROCr headers have no hsa_amd_memory_async_batch_copy";
    batches[b].seconds = 0;
  }
}
uint64_t HsaBatchCopyCount() { return 0; }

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

// One op's arrays.  They are sized for a full op once and kept by the thread that made them,
// so a call fills them by index and allocates nothing once they exist.  Growing four vectors
// with push_back on every call cost about 14 ns a fragment on the host that was measured,
// about as much as ROCr spends on the fragment itself.
struct Op {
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
bool L1HsaBatchCopyRequested() { return EnvAsks("UMBP_L1_HSA_BATCH"); }

bool HsaBatchCopyAnyShape() { return EnvAsks("UMBP_HBM_COPY_HSA_FORCE"); }

bool HsaBatchCopyEnabled() { return HsaBatchCopyRequested() && HsaBatchCopyAvailable(); }

bool HsaBatchCopyAvailable() {
  static const bool enabled = [] {
    // ROCm 10 has no shader fallback when the recommended SDMA engine is
    // disabled. Keep ordinary HIP D2D rather than claiming an SDMA copy landed.
    for (const char* name : {"HSA_ENABLE_SDMA", "HSA_ENABLE_SDMA_RECOMMENDED_ENG"}) {
      const char* value = std::getenv(name);
      if (value != nullptr && std::strcmp(value, "0") == 0) {
        MORI_UMBP_WARN("[HsaBatchCopy] {}=0; keeping HIP copies", name);
        return false;
      }
    }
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
          "[HsaBatchCopy] a caller requested HSA copies but HSA_SDMA_LINEAR_B2B={} (expected {}): "
          "ROCr's other modes are slower than hipMemcpy or hang on this GPU, "
          "keeping hipMemcpy",
          b2b == nullptr ? "(unset)" : b2b, want);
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

HsaCopyStatus HsaBatchCopy(int src_device, int dst_device, const HsaCopyFragment* fragments,
                           size_t count, std::string* error) {
  HsaCopyBatch batch;
  batch.src_device = src_device;
  batch.dst_device = dst_device;
  batch.fragments = fragments;
  batch.count = count;
  HsaBatchCopyMany(&batch, 1);
  if (batch.status != HsaCopyStatus::kDone) *error = batch.error;
  return batch.status;
}

void HsaBatchCopyMany(HsaCopyBatch* batches, size_t count) {
  const auto started = std::chrono::steady_clock::now();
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

  // This thread's ops, kept between calls.  Only the first op_count are used by this call;
  // batch b has ops [op_first[b], op_first[b + 1]).  An op never mixes batches: its agents
  // are the batch's.
  const size_t per_op = HsaBatchCopyEntriesPerOp();
  // Keep descriptors alive when completion is unknown, including at thread exit.
  struct PendingOps {
    std::unique_ptr<std::vector<Op> > storage = std::make_unique<std::vector<Op> >();
    bool may_be_in_flight = false;
    ~PendingOps() {
      if (may_be_in_flight) (void)storage.release();
    }
  };
  thread_local PendingOps pending;
  if (pending.may_be_in_flight) {
    (void)pending.storage.release();
    pending.storage = std::make_unique<std::vector<Op> >();
    pending.may_be_in_flight = false;
  }
  auto& op_buffers = *pending.storage;
  thread_local std::vector<size_t> op_first;
  op_first.assign(count + 1, 0);
  size_t op_count = 0;

  // Post every batch before waiting for any.
  for (size_t b = 0; b < count; ++b) {
    HsaCopyBatch& batch = batches[b];
    op_first[b] = op_count;
    batch.status = HsaCopyStatus::kNotTaken;
    batch.error.clear();
    batch.seconds = 0;
    hsa_agent_t src_agent{}, dst_agent{};
    if (!agents.ok || !agent_of(batch.src_device, &src_agent) ||
        !agent_of(batch.dst_device, &dst_agent)) {
      batch.error = "no HSA agent for device " + std::to_string(batch.src_device) + " -> " +
                    std::to_string(batch.dst_device);
      continue;
    }

    for (size_t i = 0; i < batch.count; ++i) {
      const HsaCopyFragment& fragment = batch.fragments[i];
      if (fragment.bytes == 0) continue;
      if (op_count == op_first[b] || op_buffers[op_count - 1].count == per_op) {
        if (op_buffers.size() == op_count) op_buffers.emplace_back();
        Op& fresh = op_buffers[op_count++];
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
      }
      Op& op = op_buffers[op_count - 1];
      op.src[op.count] = const_cast<void*>(fragment.src);
      op.dst[op.count] = fragment.dst;
      op.bytes[op.count] = fragment.bytes;
      ++op.count;
    }

    // A batch that could not post all its ops is not taken; the ops it did post are still
    // waited for below.  The other batches go on: they are other pairs of devices.
    for (size_t o = op_first[b]; o < op_count; ++o) {
      Op& op = op_buffers[o];
      if (!Signals().Acquire(&op.signal)) {
        batch.error = "hsa_signal_create failed";
        break;
      }
      hsa_signal_store_relaxed(op.signal, 1);
      hsa_amd_memory_copy_op_t copy{};
      copy.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      copy.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      copy.num_entries = static_cast<uint16_t>(op.count);
      copy.completion_signal = op.signal;
      copy.src_list = op.src.data();
      copy.src_agent = src_agent;
      copy.dst_list = op.dst.data();
      copy.dst_agent_list = op.dst_agent.data();
      copy.size_list = op.bytes.data();
      const hsa_status_t status = hsa_amd_memory_async_batch_copy(&copy, 1, 0, nullptr);
      if (status != HSA_STATUS_SUCCESS) {
        Signals().Release(op.signal);
        batch.error = "hsa_amd_memory_async_batch_copy status " + std::to_string(status);
        break;
      }
      op.submitted = true;
      pending.may_be_in_flight = true;
    }
  }
  op_first[count] = op_count;

  // Every op that went out is waited for, whatever happened to the others: a
  // destination is not free to be rewritten until its copy has finished.
  bool any_timed_out = false;
  for (size_t b = 0; b < count; ++b) {
    HsaCopyBatch& batch = batches[b];
    bool timed_out = false, errored = false;
    for (size_t o = op_first[b]; o < op_first[b + 1]; ++o) {
      Op& op = op_buffers[o];
      if (!op.submitted) continue;
      const int outcome = WaitFor(op.signal, agents.timestamp_hz);
      if (outcome == 1) {
        timed_out = true;  // the signal is leaked on purpose: the copy may still write to it
      } else {
        Signals().Release(op.signal);
        if (outcome < 0) errored = true;
      }
    }
    batch.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (timed_out) {
      any_timed_out = true;
      batch.status = HsaCopyStatus::kFailed;
      batch.error = "gave up waiting " + std::to_string(kGiveUpSeconds) + " s for a copy";
    } else if (!batch.error.empty() || errored) {
      batch.status = HsaCopyStatus::kNotTaken;
      if (batch.error.empty()) batch.error = "a copy finished with an error";
    } else {
      batch.status = HsaCopyStatus::kDone;
      Completed().fetch_add(1, std::memory_order_relaxed);
    }
  }

  pending.may_be_in_flight = any_timed_out;
  if (any_timed_out) {
    Latched().store(true, std::memory_order_relaxed);
    MORI_UMBP_ERROR("[HsaBatchCopy] gave up waiting {} s for a copy, disabling the HSA copy path",
                    kGiveUpSeconds);
  }
}

#endif  // HSA_AMD_MEMORY_COPY_OP_VERSION

}  // namespace mori::umbp
