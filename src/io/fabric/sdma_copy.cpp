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
#include "src/io/fabric/sdma_copy.hpp"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>

#include "mori/io/logging.hpp"

namespace mori::io::fabric {

#ifndef HSA_AMD_MEMORY_COPY_OP_VERSION

// The installed ROCr headers predate hsa_amd_memory_async_batch_copy.
struct SdmaCopy::Impl {
  std::string error;
};
SdmaCopy::SdmaCopy(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SdmaCopy::~SdmaCopy() = default;
std::unique_ptr<SdmaCopy> SdmaCopy::Submit(int, const std::vector<CopySegment>&, std::string* error,
                                           Stalled) {
  *error = "ROCr headers have no hsa_amd_memory_async_batch_copy";
  return nullptr;
}
SdmaCopy::State SdmaCopy::Poll() { return State::kFailed; }
SdmaCopy::State SdmaCopy::Wait() { return State::kFailed; }
const std::string& SdmaCopy::error() const { return impl_->error; }
bool SdmaCopyUsable() { return false; }

#else

namespace {

// A copy not finished by then is given up on, or reported once and waited for.
constexpr uint64_t kGiveUpSeconds = 30;

// HIP device ordinal -> HSA agent.
struct Agents {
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
  return agents;
}

const Agents& GetAgents() {
  static const Agents agents = BuildAgents();
  return agents;
}

// Completion signals, reused. Called from many threads.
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
  // Never destroyed: a copy can still be in flight during static teardown.
  static SignalPool* pool = new SignalPool();
  return *pool;
}

std::atomic<bool>& Latched() {
  static std::atomic<bool> latched{false};
  return latched;
}

void Latch(const std::string& why) {
  if (!Latched().exchange(true, std::memory_order_relaxed)) {
    MORI_IO_ERROR("FABRIC: SDMA copy {}; later copies use the copy kernel", why);
  }
}

}  // namespace

struct SdmaCopy::Impl {
  // What the ops point into, kept until none of them is in flight.
  std::vector<SdmaOp> ops;
  std::vector<hsa_agent_t> dst_agents;
  std::vector<hsa_signal_t> pending;  // one per op still in flight
  uint64_t timestamp_hz = 0;
  std::chrono::steady_clock::time_point give_up;
  bool incomplete = false;  // an op was not submitted, or finished with an error
  bool keep_waiting = false;
  State state = State::kPending;
  std::string error;

  // Looks at every op in flight once, for at most `slice` each.
  State Step(uint64_t slice) {
    if (state != State::kPending) return state;
    for (size_t i = 0; i < pending.size();) {
      const hsa_signal_value_t value =
          slice == 0 ? hsa_signal_load_scacquire(pending[i])
                     : hsa_signal_wait_scacquire(pending[i], HSA_SIGNAL_CONDITION_LT, 1, slice,
                                                 HSA_WAIT_STATE_ACTIVE);
      if (value >= 1) {
        ++i;
        continue;
      }
      if (value < 0) {
        incomplete = true;
        if (error.empty()) error = "an SDMA copy finished with an error";
      }
      Signals().Release(pending[i]);
      pending[i] = pending.back();
      pending.pop_back();
    }
    if (pending.empty()) {
      state = incomplete ? State::kFailed : State::kDone;
      if (incomplete) Latch("failed (" + error + ")");
    } else if (std::chrono::steady_clock::now() >= give_up) {
      if (keep_waiting) {
        Latch("is still in flight after " + std::to_string(kGiveUpSeconds) + " s");
        return state;
      }
      // The signals and the arrays are leaked on purpose: the copies may
      // still use them.
      pending.clear();
      (void)new std::vector<SdmaOp>(std::move(ops));
      (void)new std::vector<hsa_agent_t>(std::move(dst_agents));
      state = State::kUnknown;
      error = "gave up waiting " + std::to_string(kGiveUpSeconds) + " s for an SDMA copy";
      Latch("was given up on after " + std::to_string(kGiveUpSeconds) + " s");
    }
    return state;
  }
};

SdmaCopy::SdmaCopy(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
// A copy dropped while pending keeps its signals out of the pool for good.
SdmaCopy::~SdmaCopy() = default;

std::unique_ptr<SdmaCopy> SdmaCopy::Submit(int device, const std::vector<CopySegment>& segments,
                                           std::string* error, Stalled stalled) {
  if (!SdmaCopyUsable()) {
    *error = "the SDMA copy path is latched off";
    return nullptr;
  }
  const Agents& agents = GetAgents();
  if (device < 0 || static_cast<size_t>(device) >= agents.gpu.size() ||
      agents.gpu[device].handle == 0) {
    *error = "no HSA agent for device " + std::to_string(device);
    Latch("has " + *error);
    return nullptr;
  }
  const hsa_agent_t agent = agents.gpu[device];

  auto impl = std::make_unique<Impl>();
  impl->ops = PlanSdmaOps(segments);
  size_t entries = 0;
  for (const SdmaOp& op : impl->ops) entries = std::max(entries, op.size.size());
  impl->dst_agents.assign(entries, agent);
  impl->timestamp_hz = agents.timestamp_hz;
  impl->keep_waiting = stalled == Stalled::kKeepWaiting;
  // Every op is its own call: a call with several ops in it hangs when ROCr is
  // not in back-to-back mode and is slower than separate calls when it is.
  for (SdmaOp& op : impl->ops) {
    hsa_signal_t signal{};
    if (!Signals().Acquire(&signal)) {
      impl->error = "hsa_signal_create failed";
      break;
    }
    hsa_signal_store_relaxed(signal, 1);
    hsa_amd_memory_copy_op_t copy{};
    copy.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    copy.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    copy.num_entries = static_cast<uint16_t>(op.size.size());
    copy.completion_signal = signal;
    copy.src_list = op.src.data();
    copy.src_agent = agent;
    copy.dst_list = op.dst.data();
    copy.dst_agent_list = impl->dst_agents.data();
    copy.size_list = op.size.data();
    const hsa_status_t status = hsa_amd_memory_async_batch_copy(&copy, 1, 0, nullptr);
    if (status != HSA_STATUS_SUCCESS) {
      Signals().Release(signal);
      impl->error = "hsa_amd_memory_async_batch_copy status " + std::to_string(status);
      break;
    }
    impl->pending.push_back(signal);
  }
  if (!impl->error.empty()) {
    Latch("could not be started (" + impl->error + ")");
    if (impl->pending.empty()) {
      *error = impl->error;
      return nullptr;
    }
    // Some ops went out: the caller has to see them finish before it copies
    // these ranges another way.
    impl->incomplete = true;
  }
  if (impl->pending.empty()) impl->state = State::kDone;  // nothing to copy
  impl->give_up = std::chrono::steady_clock::now() + std::chrono::seconds(kGiveUpSeconds);
  return std::unique_ptr<SdmaCopy>(new SdmaCopy(std::move(impl)));
}

SdmaCopy::State SdmaCopy::Poll() { return impl_->Step(0); }

SdmaCopy::State SdmaCopy::Wait() {
  // Wake up now and then to look at the clock.
  const uint64_t slice = impl_->timestamp_hz / 10;
  while (impl_->Step(slice ? slice : 1) == State::kPending) {
  }
  return impl_->state;
}

const std::string& SdmaCopy::error() const { return impl_->error; }

bool SdmaCopyUsable() { return !Latched().load(std::memory_order_relaxed); }

#endif  // HSA_AMD_MEMORY_COPY_OP_VERSION

std::string SdmaModeAdviceFor(int device) {
  hipDeviceProp_t props;
  if (hipGetDeviceProperties(&props, device) != hipSuccess) {
    (void)hipGetLastError();
    return {};
  }
  return SdmaModeAdvice(std::getenv("HSA_SDMA_LINEAR_B2B"), props.gcnArchName);
}

}  // namespace mori::io::fabric
