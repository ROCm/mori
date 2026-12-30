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
#include "src/io/fabric/hsa_agents.hpp"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdio>

namespace mori::io::fabric {

#ifndef HSA_AMD_MEMORY_COPY_OP_VERSION

// The installed ROCr headers predate hsa_amd_memory_async_batch_copy: nothing
// submits a copy, so there is nothing to look up or to wait for.
bool RocrHasBatchCopy() { return false; }
const HsaAgents& GetHsaAgents() {
  static const HsaAgents none;
  return none;
}

#else

// Weak, so that the library still loads on a ROCr without it.
#pragma weak hsa_amd_memory_async_batch_copy

namespace {

HsaAgents BuildAgents() {
  HsaAgents agents;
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
    HsaAgents* agents;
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

}  // namespace

bool RocrHasBatchCopy() { return hsa_amd_memory_async_batch_copy != nullptr; }

hsa_status_t RocrBatchCopy(hsa_amd_memory_copy_op_t* op) {
  return hsa_amd_memory_async_batch_copy(op, 1, 0, nullptr);
}

const HsaAgents& GetHsaAgents() {
  // Never destroyed, like the signal pool: a thread still copying during static
  // teardown looks its devices up here before it takes a signal.
  static const HsaAgents* agents = new HsaAgents(BuildAgents());
  return *agents;
}

#endif  // HSA_AMD_MEMORY_COPY_OP_VERSION

bool HsaSignalPool::Acquire(hsa_signal_t* signal) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!idle_.empty()) {
      *signal = idle_.back();
      idle_.pop_back();
      // A returned signal holds what its copy left: 0, or below 0 after an error.
      hsa_signal_store_relaxed(*signal, 1);
      return true;
    }
  }
  return hsa_amd_signal_create(1, 0, nullptr, gpuOnly_ ? HSA_AMD_SIGNAL_AMD_GPU_ONLY : 0, signal) ==
         HSA_STATUS_SUCCESS;
}

void HsaSignalPool::Release(hsa_signal_t signal) {
  std::lock_guard<std::mutex> lock(mutex_);
  idle_.push_back(signal);
}

HsaSignalPool& HsaSignals() {
  static HsaSignalPool* pool = new HsaSignalPool();
  return *pool;
}

HsaSignalPool& HsaGpuOnlySignals() {
  static HsaSignalPool* pool = new HsaSignalPool(/*gpuOnly=*/true);
  return *pool;
}

}  // namespace mori::io::fabric
