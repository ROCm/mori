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
#include "src/io/xgmi/sdma_copy.hpp"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unordered_map>

#include "mori/io/logging.hpp"

namespace mori::io::xgmi {

namespace {

// A copy still in flight after this is reported and stops later transfers from using the path.
// It is waited for as long as it takes: its destination is not safe before.
constexpr double kStallSeconds = 30;
constexpr auto kSpin = std::chrono::microseconds(50);
constexpr auto kSleep = std::chrono::microseconds(20);

int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Agent {
  hsa_agent_t handle{};
  uint32_t engineCount{0};
  uint32_t index{0};
};

std::string LowerCase(std::string text) {
  for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

// Every GPU ROCr lists, by PCI bus id.
std::unordered_map<std::string, Agent> BuildAgents() {
  std::unordered_map<std::string, Agent> agents;
  int devices = 0;
  // Brings ROCr up; hsa_init then only adds a reference.
  if (hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
    (void)hipGetLastError();
    return agents;
  }
  if (hsa_init() != HSA_STATUS_SUCCESS) return agents;
  hsa_iterate_agents(
      [](hsa_agent_t handle, void* data) {
        hsa_device_type_t type;
        if (hsa_agent_get_info(handle, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
            type != HSA_DEVICE_TYPE_GPU) {
          return HSA_STATUS_SUCCESS;
        }
        auto get = [&](int attribute) {
          uint32_t value = 0;
          (void)hsa_agent_get_info(handle, static_cast<hsa_agent_info_t>(attribute), &value);
          return value;
        };
        const uint32_t bdf = get(HSA_AMD_AGENT_INFO_BDFID);
        char busId[24];
        std::snprintf(busId, sizeof(busId), "%04x:%02x:%02x.%x", get(HSA_AMD_AGENT_INFO_DOMAIN),
                      (bdf >> 8) & 0xff, (bdf >> 3) & 0x1f, bdf & 0x7);
        auto& byBusId = *static_cast<std::unordered_map<std::string, Agent>*>(data);
        Agent agent;
        agent.handle = handle;
        agent.engineCount =
            get(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG) + get(HSA_AMD_AGENT_INFO_NUM_SDMA_XGMI_ENG);
        agent.index = static_cast<uint32_t>(byBusId.size());
        byBusId.emplace(busId, agent);
        return HSA_STATUS_SUCCESS;
      },
      &agents);
  return agents;
}

const std::unordered_map<std::string, Agent>& Agents() {
  static const auto agents = BuildAgents();
  return agents;
}

uint32_t RecommendedEngines(hsa_agent_t local, hsa_agent_t peer) {
  uint32_t mask = 0;
  if (hsa_amd_memory_get_preferred_copy_engine(peer, local, &mask) != HSA_STATUS_SUCCESS) return 0;
  return mask;
}

// Completion signals, reused. They raise no interrupt: every waiter polls.
class SignalPool {
 public:
  bool Acquire(hsa_signal_t* signal) {
    {
      std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
    idle_.push_back(signal);
  }

 private:
  std::mutex mu_;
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
  if (!Latched().exchange(true)) {
    MORI_IO_ERROR("XGMI: SDMA copy {}; later transfers do not use SDMA", why);
  }
}

bool EnvIsZero(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && std::string(value) == "0";
}

}  // namespace

std::string SdmaUnavailableReason() {
  for (const char* name : {"HSA_ENABLE_SDMA", "HSA_ENABLE_PEER_SDMA"}) {
    if (EnvIsZero(name)) return std::string(name) + "=0 makes ROCr copy with kernels";
  }
  if (Latched().load()) return "an earlier SDMA copy failed or stalled";
  return {};
}

std::shared_ptr<const SdmaRoute> FindSdmaRoute(const std::string& localBusId,
                                               const std::string& peerBusId, std::string* error) {
  const auto& agents = Agents();
  const auto local = agents.find(LowerCase(localBusId));
  const auto peer = agents.find(LowerCase(peerBusId));
  if (local == agents.end() || peer == agents.end()) {
    *error = "no HSA agent for GPU " + (local == agents.end() ? localBusId : peerBusId);
    return nullptr;
  }
  if (local == peer) {
    *error = "both ends are on GPU " + localBusId;
    return nullptr;
  }
  uint32_t others = 0;
  for (const auto& [busId, agent] : agents) {
    if (busId == local->first || busId == peer->first) continue;
    others |= RecommendedEngines(local->second.handle, agent.handle);
  }
  auto route = std::make_shared<SdmaRoute>();
  route->localAgent = local->second.handle.handle;
  route->peerAgent = peer->second.handle.handle;
  route->engines = PickEngines(RecommendedEngines(local->second.handle, peer->second.handle),
                               others, local->second.engineCount, peer->second.index);
  if (route->engines.empty()) {
    *error = "ROCr recommends no SDMA engine from GPU " + localBusId + " to " + peerBusId;
    return nullptr;
  }
  return route;
}

std::shared_ptr<SdmaCopy> SdmaCopy::Submit(const SdmaRoute& route,
                                           const std::vector<CopySegment>& segments,
                                           std::string* error) {
  if (*error = SdmaUnavailableReason(); !error->empty()) return nullptr;
  std::shared_ptr<SdmaCopy> copy(new SdmaCopy());
  copy->startNs_ = NowNs();
  copy->pending_.reserve(segments.size());
  for (size_t i = 0; i < segments.size(); ++i) {
    hsa_signal_t signal{};
    if (!Signals().Acquire(&signal)) {
      copy->error_ = "hsa_amd_signal_create failed";
      break;
    }
    hsa_signal_store_relaxed(signal, 1);
    // Whole, not cut: one copy of 64 MiB is faster than eight on both engines.
    // ROCr copies on the source agent's engine: the local GPU's, also for a read.
    const hsa_status_t status = hsa_amd_memory_async_copy_on_engine(
        reinterpret_cast<void*>(segments[i].dst), hsa_agent_t{route.peerAgent},
        reinterpret_cast<const void*>(segments[i].src), hsa_agent_t{route.localAgent},
        segments[i].size, 0, nullptr, signal,
        static_cast<hsa_amd_sdma_engine_id_t>(route.engines[i % route.engines.size()]),
        /*force_copy_on_sdma=*/true);
    if (status != HSA_STATUS_SUCCESS) {
      Signals().Release(signal);
      copy->error_ = "hsa_amd_memory_async_copy_on_engine status " + std::to_string(status);
      break;
    }
    copy->pending_.push_back(signal.handle);
  }
  if (!copy->error_.empty()) {
    Latch("could not be started (" + copy->error_ + ")");
    if (copy->pending_.empty()) {
      *error = copy->error_;
      return nullptr;
    }
    copy->incomplete_ = true;  // the copies that went out have to finish first
  }
  return copy;
}

SdmaCopy::State SdmaCopy::Poll() {
  std::lock_guard<std::mutex> lock(mu_);
  if (state_ != State::kPending) return state_;
  // From the last one submitted, which usually finishes last.
  while (!pending_.empty()) {
    const hsa_signal_t signal{pending_.back()};
    const hsa_signal_value_t value = hsa_signal_load_scacquire(signal);
    if (value >= 1) {
      if (!stallReported_ && (NowNs() - startNs_) * 1e-9 > kStallSeconds) {
        stallReported_ = true;
        Latch("is still in flight after " + std::to_string(static_cast<int>(kStallSeconds)) + " s");
      }
      return state_;
    }
    if (value < 0) {
      incomplete_ = true;
      if (error_.empty()) error_ = "a copy finished with an error";
    }
    Signals().Release(signal);
    pending_.pop_back();
  }
  state_ = incomplete_ ? State::kFailed : State::kDone;
  if (incomplete_) Latch("failed (" + error_ + ")");
  return state_;
}

SdmaCopy::State SdmaCopy::Wait() {
  const auto spinUntil = std::chrono::steady_clock::now() + kSpin;
  for (;;) {
    const State state = Poll();
    if (state != State::kPending) return state;
    if (std::chrono::steady_clock::now() >= spinUntil) std::this_thread::sleep_for(kSleep);
  }
}

bool SdmaCopy::Drain(double seconds) {
  const int64_t until = NowNs() + static_cast<int64_t>(seconds * 1e9);
  while (Poll() == State::kPending) {
    if (NowNs() >= until) return false;
    std::this_thread::sleep_for(kSleep);
  }
  return true;
}

std::string SdmaCopy::error() const {
  std::lock_guard<std::mutex> lock(mu_);
  return error_;
}

void SdmaInFlight::Add(std::shared_ptr<SdmaCopy> copy) {
  std::lock_guard<std::mutex> lock(mu_);
  copies_.erase(std::remove_if(copies_.begin(), copies_.end(),
                               [](const std::shared_ptr<SdmaCopy>& c) {
                                 return c->Poll() != SdmaCopy::State::kPending;
                               }),
                copies_.end());
  copies_.push_back(std::move(copy));
}

bool SdmaInFlight::Drain(double seconds) {
  std::lock_guard<std::mutex> lock(mu_);
  const int64_t until = NowNs() + static_cast<int64_t>(seconds * 1e9);
  for (const auto& copy : copies_) {
    if (!copy->Drain(std::max(0.0, (until - NowNs()) * 1e-9))) return false;
  }
  copies_.clear();
  return true;
}

}  // namespace mori::io::xgmi
