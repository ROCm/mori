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
#include <map>
#include <thread>
#include <tuple>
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

void LatchStalled() {
  Latch("is still in flight after " + std::to_string(static_cast<int>(kStallSeconds)) + " s");
}

hsa_status_t PostCopy(const CopySegment& segment, const SdmaRoute& route, uint32_t engine,
                      hsa_signal_t signal) {
  // ROCr copies on an engine of the agent given as the source, whoever holds the memory.
  return hsa_amd_memory_async_copy_on_engine(
      reinterpret_cast<void*>(segment.dst), hsa_agent_t{route.other},
      reinterpret_cast<const void*>(segment.src), hsa_agent_t{route.gpu}, segment.size, 0, nullptr,
      signal, static_cast<hsa_amd_sdma_engine_id_t>(engine), /*force_copy_on_sdma=*/true);
}

// Makes the first copy on an engine and asks ROCr about it. An SDMA engine has a few hardware
// queues for all processes; when none is free ROCr copies with a kernel and does not say so. It
// lists an idle engine as free only if it runs on SDMA.
bool TryEngine(hsa_agent_t gpu, hsa_agent_t other, uint32_t engine) {
  static uint64_t* const scratch = [] {
    void* host = nullptr;
    if (hipHostMalloc(&host, 2 * sizeof(uint64_t), hipHostMallocDefault) != hipSuccess) {
      (void)hipGetLastError();
      host = nullptr;
    }
    return static_cast<uint64_t*>(host);
  }();
  hsa_signal_t signal{};
  if (scratch == nullptr || !Signals().Acquire(&signal)) return false;
  hsa_signal_store_relaxed(signal, 1);
  const CopySegment segment{reinterpret_cast<uintptr_t>(scratch),
                            reinterpret_cast<uintptr_t>(scratch + 1), sizeof(uint64_t)};
  SdmaRoute route;
  route.gpu = gpu.handle;
  route.other = other.handle;
  if (PostCopy(segment, route, engine, signal) != HSA_STATUS_SUCCESS) {
    Signals().Release(signal);
    return false;
  }
  // HIP's own copies may be ahead of it on the engine.
  const int64_t start = NowNs();
  while (hsa_signal_load_scacquire(signal) >= 1) {
    if ((NowNs() - start) * 1e-9 > kStallSeconds) {
      LatchStalled();
      return false;
    }
    std::this_thread::sleep_for(kSleep);
  }
  Signals().Release(signal);
  for (const int64_t until = NowNs() + 1000000000; NowNs() < until;) {
    uint32_t idle = 0;
    if (hsa_amd_memory_copy_engine_status(other, gpu, &idle) == HSA_STATUS_SUCCESS &&
        (idle & engine) != 0) {
      return true;
    }
    std::this_thread::sleep_for(kSleep);
  }
  return false;
}

// Asked once per engine, before the first copy of this library on it: those would keep it busy.
// Callers hold the mutex of route building.
bool RunsOnSdma(hsa_agent_t gpu, hsa_agent_t other, uint32_t engine) {
  static auto* known = new std::map<std::pair<uint64_t, uint32_t>, bool>();
  const auto [it, isNew] = known->try_emplace({gpu.handle, engine}, false);
  if (isNew) it->second = TryEngine(gpu, other, engine);
  return it->second;
}

bool EnvIs(const char* name, const char* wanted) {
  const char* value = std::getenv(name);
  return value != nullptr && std::string(value) == wanted;
}

}  // namespace

std::string SdmaUnavailableReason() {
  for (const char* name : {"HSA_ENABLE_SDMA", "HSA_ENABLE_PEER_SDMA"}) {
    if (EnvIs(name, "0")) return std::string(name) + "=0 makes ROCr copy with kernels";
  }
  // Not the one whose mappings and engines were looked up.
  if (EnvIs("HSA_REV_COPY_DIR", "1")) return "HSA_REV_COPY_DIR=1 makes ROCr copy on the other GPU";
  if (Latched().load()) return "an earlier SDMA copy failed or stalled";
  return {};
}

namespace {

std::shared_ptr<const SdmaRoute> BuildRoute(const std::string& gpu, const std::string& other,
                                            bool spareOnly, std::string* error) {
  const auto& agents = Agents();
  const auto from = agents.find(gpu);
  const auto to = agents.find(other);
  if (from == agents.end() || to == agents.end()) {
    *error = "no HSA agent for GPU " + (from == agents.end() ? gpu : other);
    return nullptr;
  }
  if (from == to) {
    *error = "both ends are on GPU " + gpu;
    return nullptr;
  }
  uint32_t others = 0;
  for (const auto& [busId, agent] : agents) {
    if (busId == gpu || busId == other) continue;
    others |= RecommendedEngines(from->second.handle, agent.handle);
  }
  std::vector<uint32_t> engines =
      PickEngines(RecommendedEngines(from->second.handle, to->second.handle), others,
                  from->second.engineCount, to->second.index);
  if (engines.empty()) {
    *error = "ROCr recommends no SDMA engine from GPU " + gpu + " to " + other;
    return nullptr;
  }
  if (spareOnly && engines.size() > 1) engines.erase(engines.begin());
  auto route = std::make_shared<SdmaRoute>();
  route->gpu = from->second.handle.handle;
  route->other = to->second.handle.handle;
  for (uint32_t engine : engines) {
    if (RunsOnSdma(from->second.handle, to->second.handle, engine))
      route->engines.push_back(engine);
  }
  if (route->engines.empty()) {
    *error = "no free SDMA queue on GPU " + gpu + " for the link to " + other;
    return nullptr;
  }
  return route;
}

}  // namespace

std::shared_ptr<const SdmaRoute> FindSdmaRoute(const std::string& gpu, const std::string& other,
                                               bool spareOnly, std::string* error) {
  struct Entry {
    std::shared_ptr<const SdmaRoute> route;
    std::string error;
  };
  static std::mutex mu;       // of `routes`
  static std::mutex buildMu;  // held while engines are tried, so that `mu` is free for the others
  static auto* routes = new std::map<std::tuple<std::string, std::string, bool>, Entry>();
  // Before a new route tries its engines: that is a copy too.
  if (*error = SdmaUnavailableReason(); !error->empty()) return nullptr;
  const auto key = std::make_tuple(LowerCase(gpu), LowerCase(other), spareOnly);
  Entry entry;
  auto known = [&] {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = routes->find(key);
    if (it != routes->end()) entry = it->second;
    return it != routes->end();
  };
  if (!known()) {
    std::lock_guard<std::mutex> build(buildMu);
    if (!known()) {
      entry.route = BuildRoute(std::get<0>(key), std::get<1>(key), spareOnly, &entry.error);
      MORI_IO_TRACE("XGMI: New SDMA route {} -> {}, engines={}", gpu, other,
                    entry.route ? entry.route->engines.size() : 0);
      std::lock_guard<std::mutex> lock(mu);
      routes->emplace(key, entry);
    }
  }
  *error = entry.error;
  return entry.route;
}

uint64_t GpuHandle(const std::string& busId) {
  const auto it = Agents().find(LowerCase(busId));
  return it == Agents().end() ? 0 : it->second.handle.handle;
}

std::vector<uint64_t> GpusMapping(const void* ptr, size_t size) {
  std::vector<uint64_t> gpus;
  const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + size;
  for (uintptr_t at = reinterpret_cast<uintptr_t>(ptr); at < end;) {
    hsa_amd_pointer_info_t info{};
    info.size = sizeof(info);
    uint32_t count = 0;
    hsa_agent_t* agents = nullptr;
    const bool known = hsa_amd_pointer_info(reinterpret_cast<void*>(at), &info, std::malloc, &count,
                                            &agents) == HSA_STATUS_SUCCESS &&
                       info.type != HSA_EXT_POINTER_TYPE_UNKNOWN && info.agentBaseAddress;
    std::vector<uint64_t> here;
    for (uint32_t i = 0; known && i < count; ++i) here.push_back(agents[i].handle);
    std::free(agents);
    if (at == reinterpret_cast<uintptr_t>(ptr)) {
      gpus = std::move(here);
    } else {
      gpus.erase(std::remove_if(gpus.begin(), gpus.end(),
                                [&](uint64_t gpu) {
                                  return std::find(here.begin(), here.end(), gpu) == here.end();
                                }),
                 gpus.end());
    }
    if (gpus.empty()) break;
    const uintptr_t next = reinterpret_cast<uintptr_t>(info.agentBaseAddress) + info.sizeInBytes;
    if (next <= at) return {};
    at = next;
  }
  return gpus;
}

std::shared_ptr<SdmaCopy> SdmaCopy::Submit(const std::vector<RoutedCopy>& copies,
                                           std::string* error) {
  if (*error = SdmaUnavailableReason(); !error->empty()) return nullptr;
  std::shared_ptr<SdmaCopy> copy(new SdmaCopy());
  copy->startNs_ = NowNs();
  copy->pending_.reserve(copies.size());
  std::unordered_map<const SdmaRoute*, size_t> posted;  // the engines of a route take turns
  for (const auto& [route, segment] : copies) {
    hsa_signal_t signal{};
    if (!Signals().Acquire(&signal)) {
      copy->error_ = "hsa_amd_signal_create failed";
      break;
    }
    hsa_signal_store_relaxed(signal, 1);
    // Whole, not cut: one copy of 64 MiB is faster than eight on both engines.
    const uint32_t engine = route->engines[posted[route]++ % route->engines.size()];
    const hsa_status_t status = PostCopy(segment, *route, engine, signal);
    if (status != HSA_STATUS_SUCCESS) {
      Signals().Release(signal);
      copy->error_ = "hsa_amd_memory_async_copy_on_engine status " + std::to_string(status);
      break;
    }
    copy->pending_.push_back(signal.handle);
  }
  if (!copy->error_.empty()) {
    Latch("could not be started (" + copy->error_ + ")");
    *error = copy->error_;
    // The caller may copy it all another way, so what went out has to finish first.
    if (copy->Drain(kStallSeconds)) return nullptr;
    copy->incomplete_ = true;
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
        LatchStalled();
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
  // The oldest only: looking at all of them each time adds up in a large batch.
  while (!copies_.empty() && copies_.front()->Poll() != SdmaCopy::State::kPending) {
    copies_.pop_front();
  }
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
