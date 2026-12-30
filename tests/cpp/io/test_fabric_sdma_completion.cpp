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

// The completion of a transfer on the SDMA engines, against a copy the test
// finishes by hand: what it holds while the copy is pending, and who may wait.
#include <chrono>
#include <condition_variable>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/io/fabric/sdma_completion.hpp"

using mori::io::fabric::SdmaCompletion;

#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)

namespace {

// Stands in for SdmaCopy.
struct FakeCopy {
  enum class State { kPending, kDone, kFailed, kUnknown };

  struct Shared {
    std::mutex mu;
    std::condition_variable cv;
    State state{State::kPending};
    bool waiting{false};
    int polls{0};
  };

  explicit FakeCopy(std::shared_ptr<Shared> shared) : shared(std::move(shared)) {}

  State Poll() {
    std::lock_guard<std::mutex> lock(shared->mu);
    ++shared->polls;
    return shared->state;
  }

  State Wait() {
    std::unique_lock<std::mutex> lock(shared->mu);
    shared->waiting = true;
    shared->cv.notify_all();
    shared->cv.wait(lock, [&] { return shared->state != State::kPending; });
    shared->waiting = false;
    return shared->state;
  }

  const std::string& error() const { return message; }

  std::shared_ptr<Shared> shared;
  std::string message{"injected"};
};

using Shared = FakeCopy::Shared;

void Finish(const std::shared_ptr<Shared>& shared, FakeCopy::State state) {
  {
    std::lock_guard<std::mutex> lock(shared->mu);
    shared->state = state;
  }
  shared->cv.notify_all();
}

void WaitUntilWaiting(const std::shared_ptr<Shared>& shared) {
  std::unique_lock<std::mutex> lock(shared->mu);
  shared->cv.wait(lock, [&] { return shared->waiting; });
}

// One transfer: a pending copy, a mapping whose release is recorded, and what
// the completion reported.
struct Transfer {
  std::shared_ptr<Shared> shared{std::make_shared<Shared>()};
  std::shared_ptr<bool> released{std::make_shared<bool>(false)};
  std::shared_ptr<int> settled{std::make_shared<int>(0)};
  std::shared_ptr<bool> ok{std::make_shared<bool>(false)};
  std::shared_ptr<std::string> error{std::make_shared<std::string>()};
  std::shared_ptr<SdmaCompletion<FakeCopy>> completion;

  Transfer() {
    auto flag = released;
    // The only owner the test keeps is the completion: the session that
    // imported the allocation, and the import cache, have let go of it.
    std::shared_ptr<void> mapping(static_cast<void*>(flag.get()), [flag](void*) { *flag = true; });
    auto count = settled;
    auto good = ok;
    auto text = error;
    completion = std::make_shared<SdmaCompletion<FakeCopy>>(
        std::make_unique<FakeCopy>(shared), std::move(mapping),
        [count, good, text](bool success, const std::string& message) {
          ++*count;
          *good = success;
          *text = message;
        });
  }
};

void CaseMappingIsHeldWhileTheCopyIsPending() {
  Transfer t;
  CHECK(!*t.released);
  t.completion->FinalizeNonBlocking();
  CHECK(*t.settled == 0 && !*t.released);

  Finish(t.shared, FakeCopy::State::kDone);
  t.completion->FinalizeNonBlocking();
  CHECK(*t.settled == 1 && *t.ok && *t.released);

  // Settled once, however often it is asked afterwards.
  t.completion->FinalizeNonBlocking();
  t.completion->FinalizeBlocking();
  CHECK(*t.settled == 1);
}

void CaseFailedCopyReleasesTheMapping() {
  Transfer t;
  Finish(t.shared, FakeCopy::State::kFailed);
  t.completion->FinalizeBlocking();
  CHECK(*t.settled == 1 && !*t.ok && *t.error == "injected" && *t.released);
}

void CaseCopyGivenUpOnKeepsTheMapping() {
  Transfer t;
  Finish(t.shared, FakeCopy::State::kUnknown);
  t.completion->FinalizeNonBlocking();
  // It may still write: reported as failed, the allocation stays mapped.
  CHECK(*t.settled == 1 && !*t.ok && !*t.released);
  t.completion.reset();
  CHECK(*t.released);
}

void CaseNonBlockingDoesNotWaitBehindABlockingWaiter() {
  Transfer t;
  std::thread waiter([&] { t.completion->FinalizeBlocking(); });
  WaitUntilWaiting(t.shared);

  // Without the try-lock this call returns only when the copy has finished.
  auto probe = std::async(std::launch::async, [&] { t.completion->FinalizeNonBlocking(); });
  const bool returned = probe.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  const int settled_while_pending = *t.settled;
  const bool released_while_pending = *t.released;
  int polls = 0;
  {
    std::lock_guard<std::mutex> lock(t.shared->mu);
    polls = t.shared->polls;
  }

  Finish(t.shared, FakeCopy::State::kDone);
  waiter.join();
  probe.get();

  CHECK(returned);
  CHECK(settled_while_pending == 0 && !released_while_pending);
  CHECK(polls == 0);  // the copy is not polled while another thread waits on it
  CHECK(*t.settled == 1 && *t.ok && *t.released);
}

void CaseManyCallersSettleOnce() {
  Transfer t;
  Finish(t.shared, FakeCopy::State::kDone);
  std::vector<std::thread> callers;
  for (int i = 0; i < 8; ++i) {
    callers.emplace_back([&, i] {
      for (int round = 0; round < 100; ++round) {
        if (i % 2 == 0) {
          t.completion->FinalizeNonBlocking();
        } else {
          t.completion->FinalizeBlocking();
        }
      }
    });
  }
  for (auto& caller : callers) caller.join();
  CHECK(*t.settled == 1 && *t.ok && *t.released);
}

}  // namespace

int main() {
  try {
    CaseMappingIsHeldWhileTheCopyIsPending();
    CaseFailedCopyReleasesTheMapping();
    CaseCopyGivenUpOnKeepsTheMapping();
    CaseNonBlockingDoesNotWaitBehindABlockingWaiter();
    CaseManyCallersSettleOnce();
    std::cout << "PASS: SDMA transfer completion\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
