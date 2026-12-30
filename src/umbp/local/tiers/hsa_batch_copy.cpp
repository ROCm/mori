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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "src/io/fabric/copy_plan.hpp"
#include "src/io/fabric/hsa_agents.hpp"

namespace mori::umbp {

namespace {

// What every GPU of this host is: a gfx12.5, and among those a gfx1250.  Read from KFD's
// topology and not from HIP, so that it can be asked before the process makes its first HIP
// call, which is when ROCr reads HSA_SDMA_LINEAR_B2B.  The same test for gfx12.5 as
// AnvilLib::isGfx1250 in mori_application (src/application/transport/sdma/anvil.cpp), which
// umbp_core does not link and which is private to AnvilLib.
struct HostGpus {
  bool gfx125 = false;
  bool gfx1250 = false;
};
const HostGpus& EveryHostGpu() {
  static const HostGpus result = [] {
    bool any_gpu = false;
    bool gfx1250 = true;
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
        // libhsakmt's EngineId: major = v / 10000 % 100, minor = v / 100 % 100,
        // stepping = v % 100.
        if (version / 10000 % 100 != 12 || version / 100 % 100 != 5) return HostGpus{};
        gfx1250 = gfx1250 && version % 100 == 0;
      }
    }
    return HostGpus{any_gpu, any_gpu && gfx1250};
  }();
  return result;
}

// With HSA_ENABLE_SDMA=0 ROCr runs every fragment of a batch copy as a kernel of its own.
bool SdmaIsOff(const char* enable_sdma) {
  return enable_sdma != nullptr && std::strcmp(enable_sdma, "0") == 0;
}

void MarkNotTaken(HsaCopyBatch* batches, size_t count, const char* why) {
  for (size_t b = 0; b < count; ++b) {
    batches[b].status = HsaCopyStatus::kNotTaken;
    batches[b].error = why;
    batches[b].seconds = 0;
  }
}

}  // namespace

const char* HsaSdmaLinearB2bValue() { return EveryHostGpu().gfx125 ? "0" : "1"; }

bool HbmSdmaByDefault(bool every_gpu_is_gfx1250, const char* enable_sdma, const char* linear_b2b) {
  return every_gpu_is_gfx1250 && !SdmaIsOff(enable_sdma) &&
         (linear_b2b == nullptr || std::strcmp(linear_b2b, "0") == 0);
}

bool HbmSdmaByDefault() {
  return io::fabric::RocrHasBatchCopy() &&
         HbmSdmaByDefault(EveryHostGpu().gfx1250, std::getenv("HSA_ENABLE_SDMA"),
                          std::getenv("HSA_SDMA_LINEAR_B2B"));
}

bool FabricSdmaByDefault(bool every_gpu_is_gfx1250, const char* kernel_path,
                         const char* enable_sdma, const char* linear_b2b) {
  return kernel_path != nullptr && *kernel_path != '\0' &&
         HbmSdmaByDefault(every_gpu_is_gfx1250, enable_sdma, linear_b2b);
}

bool FabricSdmaByDefault() {
  if (!io::fabric::RocrHasBatchCopy()) return false;
  const bool gfx1250 = EveryHostGpu().gfx1250;
  const char* kernel_path = std::getenv("UMBP_FABRIC_KERNEL_PATH");
  const char* enable_sdma = std::getenv("HSA_ENABLE_SDMA");
  const char* linear_b2b = std::getenv("HSA_SDMA_LINEAR_B2B");
  if (FabricSdmaByDefault(gfx1250, kernel_path, enable_sdma, linear_b2b)) return true;
  // For a start script that has set the mode since before there was a better one.
  const std::string unset = UnsetFabricSdmaSwitches();
  if (!unset.empty() && FabricSdmaByDefault(gfx1250, kernel_path, enable_sdma, nullptr)) {
    static std::once_flag said;
    std::call_once(said, [&] {
      MORI_UMBP_WARN(
          "[HsaBatchCopy] HSA_SDMA_LINEAR_B2B={} keeps {} off; with 0, or with the mode unset, "
          "copies over the fabric would run on the SDMA engines by default",
          linear_b2b, unset);
    });
  }
  return false;
}

std::string UnsetFabricSdmaSwitches() {
  std::string names;
  for (const char* name : {"MORI_IO_FABRIC_COPY_SDMA", "UMBP_L1_FABRIC_COPY_SDMA"}) {
    if (std::getenv(name) == nullptr) names += (names.empty() ? "" : " and ") + std::string(name);
  }
  return names;
}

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
  MarkNotTaken(batches, count, "ROCr headers have no hsa_amd_memory_async_batch_copy");
}
uint64_t HsaBatchCopyCount() { return 0; }

#else

// The agent table, the completion signals and the switch parsing are shared with
// the SDMA fabric copy (src/io/fabric); how a batch is cut into ops, submitted,
// waited for and given up on is this file's own.
using mori::io::fabric::EnvAsks;
using mori::io::fabric::GetHsaAgents;
using mori::io::fabric::HsaAgents;
using mori::io::fabric::HsaSignals;
using mori::io::fabric::RocrBatchCopy;
using mori::io::fabric::RocrHasBatchCopy;

namespace {

// One op carries up to HsaBatchCopyEntriesPerOp() fragments.  A call with several ops in
// it hangs when ROCr is not in back-to-back mode and is slower than separate calls when
// it is, so every op is its own call.

// A batch not finished by then is given up on.
constexpr uint64_t kGiveUpSeconds = 30;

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

bool HsaBatchCopyRequested() { return EnvAsks("UMBP_HBM_COPY_HSA"); }
bool L1HsaBatchCopyRequested() { return EnvAsks("UMBP_L1_HSA_BATCH"); }

bool HsaBatchCopyAnyShape() { return EnvAsks("UMBP_HBM_COPY_HSA_FORCE"); }

bool HsaBatchCopyEnabled() { return HsaBatchCopyRequested() && HsaBatchCopyAvailable(); }

bool HsaBatchCopyAvailable() {
  static const bool enabled = [] {
    if (!RocrHasBatchCopy()) {
      MORI_UMBP_WARN(
          "[HsaBatchCopy] a caller requested HSA copies but this ROCr has no "
          "hsa_amd_memory_async_batch_copy, keeping HIP copies");
      return false;
    }
    // With SDMA disabled there is no engine for the batch copy to run on.
    // Keep ordinary HIP D2D rather than claiming an SDMA copy landed.
    if (SdmaIsOff(std::getenv("HSA_ENABLE_SDMA"))) {
      MORI_UMBP_WARN("[HsaBatchCopy] HSA_ENABLE_SDMA=0; keeping HIP copies");
      return false;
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
    if (!GetHsaAgents().ok) {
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
  if (!RocrHasBatchCopy()) {
    MarkNotTaken(batches, count, "this ROCr has no hsa_amd_memory_async_batch_copy");
    return;
  }
  const auto started = std::chrono::steady_clock::now();
  const HsaAgents& agents = GetHsaAgents();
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
      if (!HsaSignals().Acquire(&op.signal)) {
        batch.error = "hsa_signal_create failed";
        break;
      }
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
      const hsa_status_t status = RocrBatchCopy(&copy);
      if (status != HSA_STATUS_SUCCESS) {
        HsaSignals().Release(op.signal);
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
        HsaSignals().Release(op.signal);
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
