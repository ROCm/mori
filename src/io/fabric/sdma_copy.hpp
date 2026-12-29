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

#include <memory>
#include <string>
#include <vector>

#include "src/io/fabric/copy_plan.hpp"

namespace mori::io::fabric {

// A FABRIC copy on the SDMA engines of the GPU that would otherwise run the
// copy kernel, through ROCr's batch copy (hsa_amd_memory_async_batch_copy): no
// kernel is launched and no compute unit is used.
//
// Both ends are addresses that GPU maps -- its own memory, host memory
// registered with it, or a fabric import -- exactly what the kernel takes. The
// copy does not wait for work in any stream, as the kernel on its private
// stream does not.
//
// Whether the engines reach memory imported over the fabric is a property of
// the GPU and its driver that nothing here can ask: a caller keeps the kernel
// as the path to fall back to.
class SdmaCopy {
 public:
  enum class State {
    kPending,  // still copying
    kDone,     // every byte has landed
    kFailed,   // nothing is in flight; the destination is not complete
    kUnknown,  // gave up waiting: a copy may still write
  };
  // What a copy still in flight after 30 s becomes: kUnknown, for a caller
  // that can quarantine both ends, or kPending for as long as it takes, for one
  // that may not report a failure while a copy can still write.
  enum class Stalled { kGiveUp, kKeepWaiting };

  // Starts the copy of `segments` (as PlanCopy merged them) on `device`.
  // nullptr when nothing went out, with `*error` saying why.
  static std::unique_ptr<SdmaCopy> Submit(int device, const std::vector<CopySegment>& segments,
                                          std::string* error, Stalled stalled = Stalled::kGiveUp);
  ~SdmaCopy();
  SdmaCopy(const SdmaCopy&) = delete;
  SdmaCopy& operator=(const SdmaCopy&) = delete;

  // Poll returns at once; Wait returns when the copy is no longer kPending.
  // Not to be called from two threads at the same time.
  State Poll();
  State Wait();
  const std::string& error() const;

 private:
  struct Impl;
  explicit SdmaCopy(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// False once a copy failed or was given up on, and always on a ROCr without the
// batch copy: whatever stopped one will stop the next, and the callers still
// have the kernel.
bool SdmaCopyUsable();

// SdmaModeAdvice for this process's HSA_SDMA_LINEAR_B2B and HIP device
// `device`; empty when there is nothing to say or the device cannot be asked.
std::string SdmaModeAdviceFor(int device);

}  // namespace mori::io::fabric
