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

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace mori::io::fabric {

// What a transfer on the SDMA engines holds until its copy has finished, and
// how it is asked whether it has. Host-only, so that the lifetime and the
// locking can be tested without a GPU; `Copy` is SdmaCopy in the backend.
//
// `mapping` keeps the imported remote allocation mapped. The session that
// started the transfer is usually gone before the copy has finished, and the
// import cache may drop or replace its entry in between; the copy holds raw
// addresses only. The mapping is released once nothing is in flight, and kept
// for as long as this object lives after a copy that was given up on, which
// may still write.
//
// `settle(ok, error)` runs exactly once, when the copy is no longer pending.
template <class Copy>
class SdmaCompletion {
 public:
  using Settle = std::function<void(bool ok, const std::string& error)>;

  SdmaCompletion(std::unique_ptr<Copy> copy, std::shared_ptr<void> mapping, Settle settle)
      : copy_(std::move(copy)), mapping_(std::move(mapping)), settle_(std::move(settle)) {}

  // Waits for the copy.
  void FinalizeBlocking() {
    std::lock_guard<std::mutex> lock(mu_);
    Finalize(/*blocking=*/true);
  }

  // Looks once. Returns without an answer while another thread waits in
  // FinalizeBlocking: a status query or a bounded wait must not wait behind
  // it, and Copy is not to be polled while it is waited on.
  void FinalizeNonBlocking() {
    std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
    if (lock) Finalize(/*blocking=*/false);
  }

 private:
  void Finalize(bool blocking) {
    if (completed_) return;
    const auto state = blocking ? copy_->Wait() : copy_->Poll();
    if (state == Copy::State::kPending) return;
    completed_ = true;
    if (state != Copy::State::kUnknown) mapping_.reset();
    settle_(state == Copy::State::kDone, copy_->error());
  }

  std::unique_ptr<Copy> copy_;
  std::shared_ptr<void> mapping_;
  Settle settle_;
  std::mutex mu_;
  bool completed_{false};
};

}  // namespace mori::io::fabric
