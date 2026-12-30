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
#pragma once

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <mutex>
#include <vector>

namespace mori::io::fabric {

// What a caller of ROCr's copies (hsa_amd_memory_async_batch_copy and
// ..._copy_on_engine) needs around the copy itself, kept once for the three
// that drive them directly: the SDMA fabric copy (sdma_copy.cpp), the XGMI
// backend's (src/io/xgmi/sdma_copy.cpp) and UMBP's batch copy inside a node
// (src/umbp/local/tiers/hsa_batch_copy.cpp). How a copy is cut into ops,
// submitted, waited for and given up on stays with each of them.

// Whether both the headers of this build and the running ROCr have the batch
// copy (ROCm 7.2's does not). Makes no HIP or HSA call.
bool RocrHasBatchCopy();

#ifdef HSA_AMD_MEMORY_COPY_OP_VERSION
// hsa_amd_memory_async_batch_copy for one op. Only where RocrHasBatchCopy(), and
// only through here: a direct call makes the library need the symbol to load.
hsa_status_t RocrBatchCopy(hsa_amd_memory_copy_op_t* op);
#endif

// HIP device ordinal -> HSA agent, and the host's agent.
struct HsaAgents {
  bool ok = false;  // the runtime answered and the host's agent was found
  hsa_agent_t cpu{};
  std::vector<hsa_agent_t> gpu;  // handle 0 for a device no agent matched
  uint64_t timestamp_hz = 0;     // the unit of the runtime's signal waits
};

// Built on the first call and kept for the life of the process: like the
// signal pool it is never destroyed, so a lookup during static teardown is
// still valid. That first call asks HIP for its devices, so it brings ROCr up
// when nothing has yet: whatever ROCr reads from the environment at that
// moment (HSA_SDMA_LINEAR_B2B) has to be set before it.
const HsaAgents& GetHsaAgents();

// Completion signals, reused: creating one costs more than the copies it waits
// for are worth when a batch is small. Called from many threads.
class HsaSignalPool {
 public:
  // `gpuOnly`: the signals raise no interrupt, so every waiter has to poll.
  explicit HsaSignalPool(bool gpuOnly = false) : gpuOnly_(gpuOnly) {}
  // A signal set to 1, ready to be a copy's completion signal, whether it is
  // new or one a finished copy gave back. False when none could be created.
  bool Acquire(hsa_signal_t* signal);
  // Only once nothing can still signal it.
  void Release(hsa_signal_t signal);

 private:
  const bool gpuOnly_;
  std::mutex mutex_;
  std::vector<hsa_signal_t> idle_;
};

// The process's pools. Never destroyed: a copy can still be in flight, and a
// worker thread still copying, during static teardown.
HsaSignalPool& HsaSignals();
HsaSignalPool& HsaGpuOnlySignals();

}  // namespace mori::io::fabric
