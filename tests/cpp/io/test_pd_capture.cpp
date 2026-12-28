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
// CPU tests. Use the actual IOEngineSession dispatch, TransferStatus and SdmaCompletion,
// with a backend whose fake copy completes on a selected poll. No HIP calls.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mori/io/engine.hpp"
#include "src/io/fabric/pd_capture.hpp"
#include "src/io/fabric/sdma_completion.hpp"

using namespace mori::io;
namespace pd = mori::io::fabric::pd;

namespace {
struct Copy {
  enum class State { kPending, kDone, kFailed, kUnknown };
  int* polls;
  int at;
  State outcome;
  State Poll() { return ++*polls >= at ? outcome : State::kPending; }
  State Wait() { return outcome; }
  std::string error() const { return "synthetic"; }
};

class Fake : public BackendSession {
 public:
  pd::Route route;
  int polls = 0, threshold = 2;
  Copy::State outcome = Copy::State::kDone;
  bool Alive() const override { return true; }
  void ReadWrite(size_t, size_t, size_t, TransferStatus* s, TransferUniqueId, bool) override {
    s->SetCode(StatusCode::SUCCESS);
  }
  void BatchReadWrite(const SizeVec&, const SizeVec&, const SizeVec& sizes, TransferStatus* status,
                      TransferUniqueId id, bool isRead) override {
    auto obs = isRead ? pd::Observation{} : route.Begin(sizes, id);
    pd::Scope scope{obs};
    polls = 0;
    auto completion = std::make_shared<fabric::SdmaCompletion<Copy>>(
        std::make_unique<Copy>(Copy{&polls, threshold, outcome}), nullptr,
        [obs, status](bool ok, const std::string& error) {
          obs.Settle(ok ? pd::Result::Success : pd::Result::Failed);
          if (ok)
            status->SetCode(StatusCode::SUCCESS);
          else
            status->Update(StatusCode::ERR_GPU_OP, error);
        });
    status->SetCode(StatusCode::IN_PROGRESS);
    status->SetWaitCallback([completion]() { completion->FinalizeBlocking(); });
    status->SetProgressCallback([completion]() { completion->FinalizeNonBlocking(); });
    obs.Submit(pd::Path::Sdma);
  }
};

class Session : public IOEngineSession {
 public:
  explicit Session(const std::shared_ptr<Fake>& backend) { backendSess = backend; }
};

MemoryDesc memory(unsigned id) {
  MemoryDesc m;
  m.loc = MemoryLocationType::GPU;
  m.id = 0;
  m.deviceBusId = "bus" + std::to_string(id);
  m.engineKey = id < 2 ? "atom:ip:writer+tp:0+dp:0+12345678"
                       : "atom:ip:reader+tp:0+dp:" + std::to_string(id - 2) + "+abababab";
  return m;
}

void RejectUnrelated(const char* dir) {
  pd::Capture diag(dir);
  auto a = memory(0), b = memory(2);
  assert(!diag.Select(b.engineKey, a, b).file);
  assert(!diag.Select(b.engineKey, b, a).file);
  auto wrong = b;
  wrong.id = 1;
  assert(!diag.Select(a.engineKey, a, wrong).file);
  wrong = b;
  wrong.loc = MemoryLocationType::CPU;
  assert(!diag.Select(a.engineKey, a, wrong).file);
  wrong = b;
  wrong.engineKey = "umbp";
  assert(!diag.Select(a.engineKey, a, wrong).file);
  wrong = b;
  wrong.deviceBusId = "other";
  assert(!diag.Select(a.engineKey, a, wrong).file);
  assert(diag.Select(a.engineKey, a, b).file);
  wrong = b;
  wrong.engineKey.back() = 'f';
  assert(!diag.Select(a.engineKey, a, wrong).file);
}

void Stress() {
  auto f = std::make_unique<pd::File>();
  pd::Route r{f.get(), 0, 1, getpid()};
  constexpr int n = 12;
  std::vector<std::thread> threads;
  auto op = r.Begin({15, 17}, 0);
  op.Submit(pd::Path::Kernel);
  for (int i = 0; i < n; ++i)
    threads.emplace_back([&, i]() {
      op.Settle(pd::Result::Success);
      for (int j = 0; j < 6000; ++j) {
        auto batch = r.Begin({1, 2, 3}, 1 + i * 6000 + j);
        pd::Scope scope{batch};
        batch.Submit(pd::Path::Memcpy);
        batch.Settle(pd::Result::Success);
      }
    });
  for (auto& t : threads) t.join();
  assert(f->attempts == n * 6000 + 1 && f->attempts > pd::kCapacity);
  auto first = f->entries[0].finishedNs;
  op.Settle(pd::Result::Failed);
  assert(f->entries[0].finishedNs == first);
  for (auto& row : f->entries) {
    assert(row.result == static_cast<pd::Word>(pd::Result::Success));
    assert(row.bytes == 6 || row.bytes == 32);
  }
  f = std::make_unique<pd::File>();
  r.file = f.get();
  assert(!r.Begin({SIZE_MAX, 1}, 1).e && f->invalid == 1);
  try {
    auto b = r.Begin({5}, 3);
    pd::Scope pending{b};
    throw std::runtime_error("post failed");
  } catch (const std::runtime_error&) {
  }
  assert(f->entries[1].result == static_cast<pd::Word>(pd::Result::Unknown));
}

// This measures the book-keeping cost in resident memory only. Device work,
// startup, real queueing, and any visibility into TTFT are outside its scope.
[[gnu::noinline]] double Cost(pd::Route route, const SizeVec& sizes) {
  const auto before = pd::Now();
  for (int i = 0; i < 16; ++i) {
    auto obs = route.Begin(sizes, i);
    pd::Scope scope{obs};
    obs.Submit(pd::Path::Kernel);
    obs.Settle(pd::Result::Success);
  }
  return (pd::Now() - before) / 16000.;
}

void Benchmark() {
  auto f = std::make_unique<pd::File>();
  pd::Route route{f.get(), 0, 1, getpid()};
  for (int segments : {1, 4096, 65536, 262144}) {
    SizeVec sizes(segments, 16384);
    std::vector<double> delta;
    for (int i = 0; i < 31; ++i) {
      double a = Cost(i % 2 ? route : pd::Route{}, sizes);
      double b = Cost(i % 2 ? pd::Route{} : route, sizes);
      delta.push_back(i % 2 ? a - b : b - a);
    }
    std::sort(delta.begin(), delta.end());
    std::cout << segments << " segments, median and P90 incremental us per batch " << delta[15]
              << " " << delta[27] << "\n";
  }
}

void EndToEnd(const char* dir, int pp) {
  pd::Capture diag(dir);
  auto a = memory(pp);
  auto backend = std::make_shared<Fake>();
  Session sess(backend);
  pd::File* f = nullptr;
  for (int d = 0; d < 4; ++d) {
    auto b = memory(2 + d);
    backend->route = diag.Select(a.engineKey, a, b);
    f = backend->route.file;
    assert(f && backend->route.src == unsigned(pp) && backend->route.dst == unsigned(d));
    TransferStatus r, s;
    sess.BatchRead({0}, {0}, {256}, &r, 88);
    r.Wait();
    sess.Write(0, 0, 256, &s, 89);
    assert(s.Succeeded());
    assert(f->attempts == unsigned(d));
    backend->threshold = d == 0 ? 1 : 4;
    backend->outcome = d == 2 ? Copy::State::kFailed : Copy::State::kDone;
    TransferStatus status;
    sess.BatchWrite({0, 512}, {1024, 2048}, {3, 5}, &status, d);
    auto& e = f->entries[d];
    assert(e.uid == unsigned(d) && e.bytes == 8 && e.segments == 2);
    assert(e.submittedNs >= e.beginNs && e.returnedNs >= e.submittedNs);
    // IOEngineSession checks Failed() itself. That call can complete a transfer.
    assert(backend->polls == 1);
    if (d == 0) {
      assert(e.finishedNs >= e.returnedNs && status.Succeeded());
    } else {
      assert(!status.Succeeded() && e.finishedNs == 0);
      if (d == 3)
        status.Wait();
      else
        assert(!status.Failed());
    }
    if (d == 2) {
      assert(!status.Succeeded() && status.Failed());
      assert(e.result == static_cast<pd::Word>(pd::Result::Failed));
    } else {
      assert(status.Succeeded() && !status.Failed());
      assert(e.result == static_cast<pd::Word>(pd::Result::Success));
    }
    auto count = backend->polls;
    auto finish = e.finishedNs;
    for (int i = 0; i < 10; ++i) {
      (void)status.Succeeded();
      (void)status.Failed();
    }
    assert(finish && e.finishedNs == finish && count == backend->polls);
  }
  assert(f->attempts == 4);
}
// A second process takes repeated snapshots while this producer is still live.
// Stretch the return and callback windows so both states can straddle a boundary.
void Publish(int pp) {
  auto a = memory(pp);
  std::array<pd::Route, 4> routes;
  for (int d = 0; d < 4; ++d) {
    routes[d] = pd::Select(a.engineKey, a, memory(2 + d));
    assert(routes[d].file);
  }
  for (int i = 0; i < 150; ++i) {
    auto b = routes[i % 4].Begin({7, 25}, i);
    {
      pd::Scope scope{b};
      b.Submit(pd::Path::Sdma);
      std::this_thread::sleep_for(std::chrono::milliseconds(9));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(11));
    b.Settle(i % 7 ? pd::Result::Success : pd::Result::Failed);
  }
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 3);
  if (std::string(argv[1]) == "--disabled") {
    auto a = memory(0);
    assert(!pd::Select(a.engineKey, a, memory(2)).file);
    return 0;
  }
  if (std::string(argv[1]) == "--publisher") {
    Publish(std::stoi(argv[2]));
    return 0;
  }
  auto a = memory(0), b = memory(2);
  pd::Capture off(nullptr);
  assert(!off.Select(a.engineKey, a, b).file);
  RejectUnrelated(argv[1]);
  Stress();
  if (std::getenv("PD_CAPTURE_BENCHMARK")) Benchmark();
  EndToEnd(argv[2], 0);
  EndToEnd(argv[2], 1);
  std::cout << "CPU session, status, route, callback and bounded capture tests passed\n";
}
