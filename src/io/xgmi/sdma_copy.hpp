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

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/io/xgmi/sdma_plan.hpp"

namespace mori::io::xgmi {

// Engines of one GPU for the link to another. The GPU has to map both ends of a copy it makes,
// and neither end has to be its own. Agents are HSA agent handles.
struct SdmaRoute {
  uint64_t gpu{0};    // whose engines
  uint64_t other{0};  // the other end of the link
  std::vector<uint32_t> engines;
  mutable std::atomic<uint32_t> turn{0};  // the engines take turns, over all transfers
};

// The route from GPU `gpu` to GPU `other`, given by PCI bus id ("0000:c1:00.0"), so a peer hidden
// from HIP by HIP_VISIBLE_DEVICES has one too. Null with `*error` when there is none. Routes are
// kept; the first call for a route starts its engines' queues. With `spareOnly`, for copies made
// for other GPUs, the engine ROCr recommends is left to the GPU's own when there is another.
std::shared_ptr<const SdmaRoute> FindSdmaRoute(const std::string& gpu, const std::string& other,
                                               bool spareOnly, std::string* error);

// The agent handle of the GPU with this PCI bus id; 0 when ROCr lists none.
uint64_t GpuHandle(const std::string& busId);

// The GPUs that map all of [ptr, ptr + size), as agent handles. The range can lie in several
// allocations: PyTorch's expandable segments put a tensor together from separately mapped ones,
// and other GPUs than the tensor's may map some of them only.
std::vector<uint64_t> GpusMapping(const void* ptr, size_t size);

// Whether several segments of this size to one peer go to ROCr in one submission. They run one
// after the other on one engine of the route's GPU, so a relay does not make them faster.
bool CopiesInBatch(size_t bytes);

struct RoutedCopy {
  const SdmaRoute* route;
  CopySegment segment;
};

// One transfer on SDMA engines, posted by the calling CPU thread: no kernel is launched and no
// compute unit is used, whatever the segment size.
//
// The copy does not wait for work in any stream. HIP does not know about it either: a mapping
// it uses must not be closed before Drain() (see SdmaInFlight).
//
// Thread-safe.
class SdmaCopy {
 public:
  enum class State {
    kPending,  // still copying
    kDone,     // every byte has landed
    kFailed,   // nothing is in flight; the destination is not complete
    kUnknown,  // never returned: a stalled copy stays kPending. For SdmaCompletion.
  };

  // Null when nothing is in flight, with `*error` saying why: a part that went out before an error
  // is waited for.
  static std::shared_ptr<SdmaCopy> Submit(const std::vector<RoutedCopy>& copies,
                                          std::string* error);
  SdmaCopy(const SdmaCopy&) = delete;
  SdmaCopy& operator=(const SdmaCopy&) = delete;

  State Poll();
  // Sleeps between looks after the first microseconds: it does not keep a core busy.
  State Wait();
  // Waits up to `seconds` until nothing is in flight. False when something still is.
  bool Drain(double seconds);
  std::string error() const;

 private:
  SdmaCopy() = default;

  mutable std::mutex mu_;
  std::vector<uint64_t> pending_;  // completion signals of the copies in flight
  bool incomplete_{false};         // a copy was not submitted, or finished with an error
  bool stallReported_{false};
  int64_t startNs_{0};
  State state_{State::kPending};
  std::string error_;
};

// The copies that may still use a peer's mappings. It owns them, so a status dropped before its
// transfer finished does not hide a copy in flight.
class SdmaInFlight {
 public:
  void Add(std::shared_ptr<SdmaCopy> copy);
  // Waits up to `seconds` for all of them. False when a copy is still in flight.
  bool Drain(double seconds);

 private:
  std::mutex mu_;
  std::deque<std::shared_ptr<SdmaCopy>> copies_;  // oldest first
};

// Empty when the SDMA path can be used in this process. Otherwise why not: ROCr is too old, was
// told not to use SDMA (it would run a blit kernel without saying so) or to copy on the other GPU,
// or an earlier copy failed or stalled.
std::string SdmaUnavailableReason();

}  // namespace mori::io::xgmi
