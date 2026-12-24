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

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/io/xgmi/sdma_plan.hpp"

namespace mori::io::xgmi {

// How a GPU's SDMA engines reach one peer. Agents are HSA agent handles.
struct SdmaRoute {
  uint64_t localAgent{0};
  uint64_t peerAgent{0};
  std::vector<uint32_t> engines;
};

// The route between two GPUs given by PCI bus id ("0000:c1:00.0"), so a peer hidden from HIP by
// HIP_VISIBLE_DEVICES has one too. Null with `*error` when there is none.
std::shared_ptr<const SdmaRoute> FindSdmaRoute(const std::string& localBusId,
                                               const std::string& peerBusId, std::string* error);

// One transfer on the SDMA engines of the local GPU, posted by the calling CPU thread: no kernel
// is launched and no compute unit is used, whatever the segment size. Reads run on the local
// GPU's engines too, so only that GPU has to map both ends.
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

  // Null when nothing went out, with `*error` saying why.
  static std::shared_ptr<SdmaCopy> Submit(const SdmaRoute& route,
                                          const std::vector<CopySegment>& segments,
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
  std::vector<std::shared_ptr<SdmaCopy>> copies_;
};

// Empty when the SDMA path can be used in this process. Otherwise why not: ROCr was told not to
// use SDMA (it would run a blit kernel without saying so), or an earlier copy failed or stalled.
std::string SdmaUnavailableReason();

}  // namespace mori::io::xgmi
