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

// Fencing through XgmiBackend, without a GPU: HIP is replaced by the stand-ins below, whose
// "GPU" is a thread of the process that submits, and copies when it is let. Memory is shared
// with child processes at the same address, which stands in for an IPC mapping.
#include <hip/hip_runtime_api.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mori/application/memory/hip_gem_allocator.hpp"
#include "mori/utils/host_utils.hpp"
#include "src/io/xgmi/backend_impl.hpp"

using namespace mori::io;
using namespace std::chrono_literals;

#define CHECK(x)                                                                                  \
  do {                                                                                            \
    if (!(x)) throw std::runtime_error(std::string(#x) + " at line " + std::to_string(__LINE__)); \
  } while (false)

namespace {

constexpr int kDevices = 2;

struct Shared {
  std::atomic<bool> gpuHeld{false};
  std::atomic<int> stage{0};
  std::atomic<int> command{0};
};
Shared* shared = nullptr;

// One queue for all streams, so work runs in the order it was submitted.
class Gpu {
 public:
  static Gpu& Get() {
    static Gpu* gpu = new Gpu();  // never destroyed: its thread runs to the end
    return *gpu;
  }
  uint64_t Submit(std::function<void()> work) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!started_) std::thread([this] { Run(); }).detach();
    started_ = true;
    work_.push_back(std::move(work));
    return ++submitted_;
  }
  uint64_t Submitted() {
    std::lock_guard<std::mutex> lock(mu_);
    return submitted_;
  }
  bool Done(uint64_t ticket) { return done_.load() >= ticket; }
  void Wait(uint64_t ticket) {
    while (!Done(ticket)) std::this_thread::sleep_for(100us);
  }

 private:
  void Run() {
    while (true) {
      std::function<void()> next;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (!work_.empty() && !shared->gpuHeld) {
          next = std::move(work_.front());
          work_.pop_front();
        }
      }
      if (!next) {
        std::this_thread::sleep_for(100us);
        continue;
      }
      next();
      ++done_;
    }
  }
  std::mutex mu_;
  std::deque<std::function<void()>> work_;
  uint64_t submitted_{0};
  std::atomic<uint64_t> done_{0};
  bool started_{false};
};

struct Event {
  std::atomic<uint64_t> ticket{0};
};
thread_local int currentDevice = 0;
std::atomic<int> copiesUntilFailure{-1};  // the copy that finds 0 fails
std::atomic<bool> queriesFail{false};
std::atomic<bool> synchronizeFails{false};
std::mutex allocationsMu;
std::map<uintptr_t, size_t> allocations;

hipError_t Copy(void* dst, const void* src, size_t size) {
  if (copiesUntilFailure >= 0 && copiesUntilFailure-- == 0) return hipErrorInvalidValue;
  Gpu::Get().Submit([=] { std::memcpy(dst, src, size); });
  return hipSuccess;
}

}  // namespace

extern "C" {
const char* hipGetErrorString(hipError_t) { return "stub HIP error"; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipGetDevice(int* device) {
  *device = currentDevice;
  return hipSuccess;
}
hipError_t hipSetDevice(int device) {
  currentDevice = device;
  return hipSuccess;
}
hipError_t hipGetDeviceCount(int* count) {
  *count = kDevices;
  return hipSuccess;
}
hipError_t hipDeviceGetPCIBusId(char* busId, int len, int device) {
  std::snprintf(busId, len, "0000:%02x:00.0", device + 1);
  return hipSuccess;
}
hipError_t hipDeviceCanAccessPeer(int* can, int, int) {
  *can = 1;
  return hipSuccess;
}
hipError_t hipDeviceEnablePeerAccess(int, unsigned) { return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned) {
  *stream = reinterpret_cast<hipStream_t>(new char);
  return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t stream) {
  delete reinterpret_cast<char*>(stream);
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
  if (synchronizeFails) return hipErrorUnknown;
  Gpu::Get().Wait(Gpu::Get().Submitted());
  return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned) {
  *event = reinterpret_cast<hipEvent_t>(new Event);
  return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t event) {
  delete reinterpret_cast<Event*>(event);
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t) {
  reinterpret_cast<Event*>(event)->ticket = Gpu::Get().Submitted();
  return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t event) {
  if (queriesFail) return hipErrorUnknown;
  return Gpu::Get().Done(reinterpret_cast<Event*>(event)->ticket) ? hipSuccess : hipErrorNotReady;
}
hipError_t hipEventSynchronize(hipEvent_t event) {
  Gpu::Get().Wait(reinterpret_cast<Event*>(event)->ticket);
  return hipSuccess;
}
hipError_t hipMalloc(void** ptr, size_t size) {
  void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return hipErrorOutOfMemory;
  std::lock_guard<std::mutex> lock(allocationsMu);
  allocations[reinterpret_cast<uintptr_t>(p)] = size;
  *ptr = p;
  return hipSuccess;
}
hipError_t hipFree(void* ptr) {
  std::lock_guard<std::mutex> lock(allocationsMu);
  auto it = allocations.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == allocations.end()) return hipErrorInvalidValue;
  (void)munmap(ptr, it->second);
  allocations.erase(it);
  return hipSuccess;
}
hipError_t hipHostMalloc(void** ptr, size_t size, unsigned) {
  *ptr = std::malloc(size);
  return hipSuccess;
}
hipError_t hipHostFree(void* ptr) {
  std::free(ptr);
  return hipSuccess;
}
hipError_t hipMemGetAddressRange(hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
  std::lock_guard<std::mutex> lock(allocationsMu);
  auto it = allocations.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == allocations.end()) return hipErrorInvalidValue;
  *base = ptr;
  *size = it->second;
  return hipSuccess;
}
hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* ptr) {
  std::memset(handle, 0, sizeof(*handle));
  std::memcpy(handle, &ptr, sizeof(ptr));
  return hipSuccess;
}
hipError_t hipIpcOpenMemHandle(void** ptr, hipIpcMemHandle_t handle, unsigned) {
  std::memcpy(ptr, &handle, sizeof(*ptr));
  return hipSuccess;
}
hipError_t hipIpcCloseMemHandle(void*) { return hipSuccess; }
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
  return Copy(dst, src, size);
}
hipError_t hipMemcpyPeerAsync(void* dst, int, const void* src, int, size_t size, hipStream_t) {
  return Copy(dst, src, size);
}
hipError_t hipModuleLoad(hipModule_t*, const char*) { return hipErrorInvalidValue; }
hipError_t hipModuleUnload(hipModule_t) { return hipSuccess; }
hipError_t hipModuleGetFunction(hipFunction_t*, hipModule_t, const char*) {
  return hipErrorInvalidValue;
}
hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, unsigned, hipStream_t, void**, void**) {
  return hipErrorInvalidValue;
}
}

namespace mori {
namespace application {
bool HipGemLookup(const void*, HipGemBuffer*, bool) { return false; }
}  // namespace application
}  // namespace mori

namespace {

constexpr size_t kBytes = 4096;

bool Eventually(const std::function<bool()>& condition, std::chrono::milliseconds limit = 5s) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (!condition()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

// A backend with one registered buffer.
struct Node {
  explicit Node(const std::string& key, int device,
                std::shared_ptr<XgmiFenceRecord> record = nullptr)
      : backend(key, IOEngineConfig{}, XgmiBackendConfig(2, 4), std::move(record)) {
    char hostname[HOST_NAME_MAX];
    gethostname(hostname, sizeof(hostname));
    desc.key = key;
    desc.hostname = hostname;
    desc.nodeId = mori::ResolveNodeId(desc.hostname);
    desc.pid = getpid();
    static uint64_t engines = 0;
    desc.incarnation = ++engines;
    desc.backendDescs[BackendType::XGMI] = backend.GetEngineDescBlob();
    void* p = nullptr;
    CHECK(hipMalloc(&p, kBytes) == hipSuccess);
    data = static_cast<uint8_t*>(p);
    mem.engineKey = key;
    mem.id = 1;
    mem.deviceId = device;
    char busId[32];
    (void)hipDeviceGetPCIBusId(busId, sizeof(busId), device);
    mem.deviceBusId = busId;
    mem.data = reinterpret_cast<uintptr_t>(p);
    mem.size = kBytes;
    mem.loc = MemoryLocationType::GPU;
    backend.RegisterMemory(mem);
  }
  void Write(const Node& to, TransferStatus* status) {
    backend.ReadWrite(mem, 0, to.mem, 0, kBytes, status, 1, /*isRead=*/false);
  }
  void Fill(uint8_t value) { std::memset(data, value, kBytes); }
  bool Holds(uint8_t value) const {
    for (size_t i = 0; i < kBytes; ++i) {
      if (data[i] != value) return false;
    }
    return true;
  }

  XgmiBackend backend;
  EngineDesc desc;
  MemoryDesc mem;
  uint8_t* data{nullptr};
};

struct Pair {
  Pair() {
    owner.backend.RegisterRemoteEngine(writer.desc);
    writer.backend.RegisterRemoteEngine(owner.desc);
  }
  FenceResult Fence() { return owner.backend.FenceRemoteEngine(writer.desc.key); }
  bool Unfence() { return owner.backend.UnfenceRemoteEngine(writer.desc.key); }

  Node owner{"owner", 0};
  Node writer{"writer", 1};
};

bool Refused(TransferStatus* status) {
  return status->Code() == StatusCode::ERR_BAD_STATE &&
         status->Message().find("fence") != std::string::npos;
}

void CaseFenceRefusesWritesUntilUnfenced() {
  Pair p;
  std::unique_ptr<BackendSession> session(
      p.writer.backend.CreateSession(p.writer.mem, p.owner.mem));
  CHECK(session && session->Alive());
  p.writer.Fill(1);
  TransferStatus first;
  p.writer.Write(p.owner, &first);
  first.Wait();
  CHECK(first.Succeeded() && p.owner.Holds(1));

  FenceResult result = p.Fence();
  CHECK(result.Ok() && result.endpointsFenced == 1 && result.endpointsFailed == 0);
  p.writer.Fill(2);
  TransferStatus refused, refusedBatch;
  p.writer.Write(p.owner, &refused);
  CHECK(Refused(&refused));
  session->BatchWrite({0}, {0}, {kBytes}, &refusedBatch, 1);
  CHECK(Refused(&refusedBatch));
  CHECK(!session->Alive());
  // The owner does not touch the memory of a peer it fenced either.
  TransferStatus own;
  p.owner.Write(p.writer, &own);
  CHECK(Refused(&own));
  CHECK(p.owner.Holds(1));
  CHECK(p.Fence().Ok());  // again

  CHECK(p.Unfence());
  CHECK(!p.Unfence());
  CHECK(session->Alive());
  TransferStatus after;
  p.writer.Write(p.owner, &after);
  after.Wait();
  CHECK(after.Succeeded() && p.owner.Holds(2));
  TransferStatus back;
  p.owner.Write(p.writer, &back);
  back.Wait();
  CHECK(back.Succeeded());
}

// The writer's application never looks at its transfer, as when it hangs.
void CaseFenceWaitsForACopyNobodyPolls() {
  Pair p;
  p.writer.Fill(1);
  shared->gpuHeld = true;
  TransferStatus status;
  p.writer.Write(p.owner, &status);
  FenceResult result = p.Fence();
  CHECK(!result.Ok() && result.supported && result.peerKnown && result.endpointsFailed == 1);
  CHECK(!result.message.empty());
  CHECK(p.owner.Holds(0));
  shared->gpuHeld = false;
  CHECK(p.Fence().Ok());
  CHECK(p.owner.Holds(1));  // it landed before the fence was granted
  CHECK(status.Succeeded());
}

void CaseDroppedStatusIsCountedOut() {
  Pair p;
  p.writer.Fill(1);
  auto writeAndDrop = [&] {
    shared->gpuHeld = true;
    TransferStatus status;
    p.writer.Write(p.owner, &status);
    CHECK(status.InProgress());
  };
  writeAndDrop();
  const bool early = p.Fence().Ok();
  shared->gpuHeld = false;
  CHECK(!early);
  CHECK(Eventually([&] { return p.Fence().Ok(); }));
  CHECK(p.owner.Holds(1));

  // At once when a fence asks for it, not at the monitor's next sweep.
  auto fastest = std::chrono::steady_clock::duration::max();
  for (int i = 0; i < 5; ++i) {
    CHECK(p.Unfence());
    writeAndDrop();
    shared->gpuHeld = false;
    const auto start = std::chrono::steady_clock::now();
    CHECK(Eventually([&] { return p.Fence().Ok(); }));
    fastest = std::min(fastest, std::chrono::steady_clock::now() - start);
  }
  CHECK(fastest < 25ms);

  // Again after the monitor went to sleep, and with no fence that asks for it.
  CHECK(p.Unfence());
  std::this_thread::sleep_for(300ms);
  p.writer.Fill(2);
  writeAndDrop();
  shared->gpuHeld = false;
  std::this_thread::sleep_for(300ms);
  CHECK(p.Fence().Ok());
  CHECK(p.owner.Holds(2));
}

// A batch whose second segment cannot be submitted fails, with the first one still running.
void CaseFailedBatchIsWaitedFor() {
  Pair p;
  p.writer.Fill(1);
  shared->gpuHeld = true;
  copiesUntilFailure = 1;
  TransferStatus status;
  std::thread submit([&] {
    p.writer.backend.BatchReadWrite(p.writer.mem, {0, 2048}, p.owner.mem, {0, 3072}, {1024, 1024},
                                    &status, 1, /*isRead=*/false);
  });
  CHECK(Eventually([&] { return copiesUntilFailure < 0; }));
  const bool early = p.Fence().Ok();
  shared->gpuHeld = false;
  submit.join();
  copiesUntilFailure = -1;
  CHECK(!early);
  CHECK(status.Failed());
  CHECK(p.Fence().Ok());
  CHECK(p.owner.data[0] == 1);

  // Its first segment cannot be waited for, so it may land at any time.
  Pair unknown;
  shared->gpuHeld = true;
  copiesUntilFailure = 1;
  synchronizeFails = true;
  TransferStatus failed;
  unknown.writer.backend.BatchReadWrite(unknown.writer.mem, {0, 2048}, unknown.owner.mem, {0, 3072},
                                        {1024, 1024}, &failed, 1, /*isRead=*/false);
  synchronizeFails = false;
  copiesUntilFailure = -1;
  shared->gpuHeld = false;
  CHECK(failed.Failed());
  CHECK(!unknown.Fence().Ok());
}

// Nothing tells whether the copy finished, so no fence may say so.
void CaseUnknownOutcomeIsNeverCutOff() {
  Pair p;
  shared->gpuHeld = true;
  TransferStatus status;
  p.writer.Write(p.owner, &status);
  queriesFail = true;
  shared->gpuHeld = false;
  CHECK(status.Failed());
  queriesFail = false;
  CHECK(!p.Fence().Ok());
  CHECK(!p.Fence().Ok());

  // The same when only the fence looks at the transfer.
  Pair unpolled;
  queriesFail = true;
  TransferStatus ignored;
  unpolled.writer.Write(unpolled.owner, &ignored);
  const bool granted = unpolled.Fence().Ok();
  queriesFail = false;
  CHECK(!granted);
}

// A read of the peer's memory writes into the owner's.
void CaseOwnReadHoldsTheFence() {
  Pair p;
  p.writer.Fill(3);
  shared->gpuHeld = true;
  TransferStatus status;
  p.owner.backend.ReadWrite(p.owner.mem, 0, p.writer.mem, 0, kBytes, &status, 1, /*isRead=*/true);
  CHECK(!p.Fence().Ok());
  shared->gpuHeld = false;
  CHECK(p.Fence().Ok());
  CHECK(p.owner.Holds(3));
}

// The deregistration waits for the read, which the fence must not take for done meanwhile.
void CaseOwnReadHoldsTheFenceWhileDeregistering() {
  Pair p;
  p.writer.Fill(3);
  shared->gpuHeld = true;
  TransferStatus status;
  p.owner.backend.ReadWrite(p.owner.mem, 0, p.writer.mem, 0, kBytes, &status, 1, /*isRead=*/true);
  std::thread deregister([&] { p.owner.backend.DeregisterRemoteEngine(p.writer.desc); });
  const bool begun =
      Eventually([&] { return !p.owner.backend.CanHandle(p.owner.mem, p.writer.mem); });
  const bool early = p.Fence().Ok();
  shared->gpuHeld = false;
  deregister.join();
  CHECK(begun);
  CHECK(!early);
  CHECK(p.Fence().Ok());
  CHECK(p.owner.Holds(3));
}

// The owner takes the writer at its gate for one that always uses it. So it has to, also when it
// is given a description of the owner from before that had a gate.
void CaseGateOnceUsedIsNeverGoneAround() {
  Pair p;
  p.writer.backend.DeregisterRemoteEngine(p.owner.desc);
  EngineDesc early = p.owner.desc;
  early.backendDescs.clear();
  p.writer.backend.RegisterRemoteEngine(early);
  p.writer.Fill(1);
  CHECK(p.Fence().Ok());
  TransferStatus status;
  p.writer.Write(p.owner, &status);
  status.Wait();
  CHECK(status.Failed());
  CHECK(!p.writer.backend.CanHandle(p.writer.mem, p.owner.mem));
  CHECK(p.owner.Holds(0));
  // With the right one it is back, and still fenced.
  p.writer.backend.RegisterRemoteEngine(p.owner.desc);
  TransferStatus refused;
  p.writer.Write(p.owner, &refused);
  CHECK(Refused(&refused));
  CHECK(p.Unfence());
  TransferStatus after;
  p.writer.Write(p.owner, &after);
  after.Wait();
  CHECK(after.Succeeded() && p.owner.Holds(1));
}

// Takes connections and never answers, like a stopped owner.
class SilentServer {
 public:
  SilentServer() {
    id_[0] = 0x42;
    const std::string name = "mori-io-xgmi-gate-42" + std::string(30, '0');
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path + 1, name.data(), name.size());
    fd_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    CHECK(fd_ >= 0);
    CHECK(bind(fd_, reinterpret_cast<sockaddr*>(&addr),
               static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size())) == 0);
    CHECK(listen(fd_, 8) == 0);
  }
  ~SilentServer() { close(fd_); }
  std::vector<uint8_t> Blob() const { return xgmi::EncodeGateBlob(id_); }

 private:
  xgmi::GateId id_{};
  int fd_{-1};
};

// While one peer does not answer, this engine still registers others, deregisters them, and
// copies to and from them, also to the peer itself as far as it could before.
void CaseStoppedPeerHoldsUpNobodyElse() {
  Pair p;
  Node other("other", 0), plain("plain", 0);
  EngineDesc early = plain.desc;
  early.backendDescs.clear();
  p.writer.backend.RegisterRemoteEngine(early);
  SilentServer silent;
  EngineDesc stopped = plain.desc;
  stopped.backendDescs[BackendType::XGMI] = silent.Blob();
  std::atomic<bool> registered{false};
  std::thread slow([&] {
    p.writer.backend.RegisterRemoteEngine(stopped);
    registered = true;
  });
  std::this_thread::sleep_for(100ms);
  int rounds = 0, failed = 0;
  auto longest = std::chrono::steady_clock::duration::zero();
  while (!registered) {
    const auto start = std::chrono::steady_clock::now();
    p.writer.backend.RegisterRemoteEngine(other.desc);
    for (Node* to : {&other, &p.owner, &plain}) {
      TransferStatus status;
      p.writer.Write(*to, &status);
      status.Wait();
      failed += !status.Succeeded() && !registered;
    }
    p.writer.backend.DeregisterRemoteEngine(other.desc);
    longest = std::max(longest, std::chrono::steady_clock::now() - start);
    ++rounds;
  }
  slow.join();
  CHECK(failed == 0);
  CHECK(rounds > 10);
  CHECK(longest < 1s);
  // It never gave its gate, so it is not used now, and the reason given is the right one.
  CHECK(!p.writer.backend.CanHandle(p.writer.mem, plain.mem));
  TransferStatus status;
  p.writer.Write(plain, &status);
  CHECK(status.Failed());
  CHECK(status.Message().find("did not hand out its transfer gate") != std::string::npos);
  CHECK(status.Message().find("deregistered") == std::string::npos);
  // Registered with a description that asks for none, it is used again.
  p.writer.backend.RegisterRemoteEngine(early);
  CHECK(p.writer.backend.CanHandle(p.writer.mem, plain.mem));
}

// Copies made without the gate finish while the writer registers the owner again: it waits for
// them and takes the gate, with nothing to repeat.
void CaseGateIsTakenWhenCopiesFinishMeanwhile() {
  Node owner("owner", 0), writer("writer", 1);
  EngineDesc early = owner.desc;
  early.backendDescs.clear();
  writer.backend.RegisterRemoteEngine(early);
  owner.backend.RegisterRemoteEngine(writer.desc);
  shared->gpuHeld = true;
  TransferStatus status;
  writer.Write(owner, &status);
  std::thread release([] {
    std::this_thread::sleep_for(20ms);
    shared->gpuHeld = false;
  });
  writer.backend.RegisterRemoteEngine(owner.desc);
  release.join();
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
}

// The owner does not answer a writer that asks for its gate again. While the writer waits, its
// other threads must not copy without one.
void CaseNothingPassesWhileTheGateIsAskedForAgain() {
  Pair p;
  p.writer.Fill(1);
  p.writer.backend.DeregisterRemoteEngine(p.owner.desc);
  SilentServer silent;
  EngineDesc stopped = p.owner.desc;
  stopped.backendDescs[BackendType::XGMI] = silent.Blob();
  p.writer.backend.RegisterRemoteEngine(stopped);
  CHECK(!p.writer.backend.CanHandle(p.writer.mem, p.owner.mem));

  std::atomic<bool> registered{false};
  std::thread again([&] {
    p.writer.backend.RegisterRemoteEngine(stopped);
    registered = true;
  });
  int passed = 0, tried = 0;
  while (!registered) {
    TransferStatus status;
    p.writer.Write(p.owner, &status);
    status.Wait();
    passed += status.Succeeded();
    ++tried;
    std::this_thread::sleep_for(1ms);
  }
  again.join();
  CHECK(passed == 0);
  CHECK(tried > 100);  // refused at once, not held up either
  CHECK(p.owner.Holds(0));
}

// Another engine took over the key while the first one still runs. A copy to the first one's
// memory would be counted on the second one's gate, where the first cannot see it.
void CaseMemoryOfAnotherEngineWithTheSameKey() {
  Pair p;
  Node second("owner", 0);
  p.writer.backend.DeregisterRemoteEngine(p.owner.desc);
  p.writer.backend.RegisterRemoteEngine(second.desc);
  p.writer.Fill(1);
  CHECK(p.Fence().Ok());
  TransferStatus stale, current;
  p.writer.Write(p.owner, &stale);
  stale.Wait();
  CHECK(stale.Failed());
  CHECK(p.writer.backend.CreateSession(p.writer.mem, p.owner.mem) == nullptr);
  p.writer.Write(second, &current);
  current.Wait();
  CHECK(current.Succeeded() && second.Holds(1));
  CHECK(p.owner.Holds(0));

  // Nor without any gate, when the second one offers none.
  EngineDesc plain = second.desc;
  plain.incarnation = 1003;
  plain.backendDescs.clear();
  p.writer.backend.DeregisterRemoteEngine(second.desc);
  p.writer.backend.RegisterRemoteEngine(plain);
  TransferStatus ungated;
  p.writer.Write(p.owner, &ungated);
  ungated.Wait();
  CHECK(ungated.Failed());
  CHECK(p.owner.Holds(0));
}

// The owner's XGMI backend is removed and created again while a writer still has a copy in flight
// through the gate it got from the first one. Another process takes over the writer's key.
void CaseRecreatedBackendKnowsItsPeers() {
  auto record = std::make_shared<XgmiFenceRecord>();
  Node first("writer", 1), successor("writer", 1);
  first.Fill(1);
  auto owner = std::make_unique<Node>("owner", 0, record);
  const EngineDesc before = owner->desc;
  const MemoryDesc buffer = owner->mem;
  uint8_t* data = owner->data;
  first.backend.RegisterRemoteEngine(before);
  shared->gpuHeld = true;
  TransferStatus status;
  first.Write(*owner, &status);
  owner.reset();
  owner = std::make_unique<Node>("owner", 0, record);
  owner->desc.incarnation = before.incarnation;
  CHECK(owner->desc.backendDescs == before.backendDescs);
  successor.backend.RegisterRemoteEngine(owner->desc);
  const bool early = owner->backend.FenceRemoteEngine("writer").Ok();
  const bool untouched = data[0] == 0;
  shared->gpuHeld = false;
  CHECK(untouched);
  CHECK(!early);
  CHECK(Eventually([&] { return owner->backend.FenceRemoteEngine("writer").Ok(); }));
  CHECK(data[0] == 1);
  // Nor is the fence itself forgotten.
  owner.reset();
  owner = std::make_unique<Node>("owner", 0, record);
  TransferStatus refused;
  first.backend.ReadWrite(first.mem, 0, buffer, 0, kBytes, &refused, 1, /*isRead=*/false);
  CHECK(Refused(&refused));
}

// Copies made without a gate whose end is not known. A gate handed out later cannot vouch for
// them.
void CaseGateDoesNotVouchForEarlierCopies() {
  Pair p;
  Node writer("writer", 1);
  EngineDesc early = p.owner.desc;
  early.backendDescs.clear();
  writer.backend.RegisterRemoteEngine(early);
  TransferStatus status;
  shared->gpuHeld = true;
  writer.Write(p.owner, &status);
  queriesFail = true;
  shared->gpuHeld = false;
  CHECK(status.Failed());
  queriesFail = false;
  writer.backend.DeregisterRemoteEngine(early);
  writer.backend.RegisterRemoteEngine(p.owner.desc);
  p.owner.backend.RegisterRemoteEngine(writer.desc);
  CHECK(!p.Fence().Ok());
}

// The same, without a deregistration in between.
void CaseGateIsNotTakenWithCopiesInFlight() {
  Node owner("owner", 0), writer("writer", 1);
  EngineDesc early = owner.desc;
  early.backendDescs.clear();
  writer.backend.RegisterRemoteEngine(early);
  owner.backend.RegisterRemoteEngine(writer.desc);
  shared->gpuHeld = true;
  TransferStatus status;
  writer.Write(owner, &status);
  writer.backend.RegisterRemoteEngine(owner.desc);
  const bool granted = owner.backend.FenceRemoteEngine("writer").Ok();
  shared->gpuHeld = false;
  status.Wait();
  CHECK(!granted);
  // Once they are over it gets the gate.
  writer.backend.RegisterRemoteEngine(owner.desc);
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
}

// Neither side may forget a transfer whose end is not known when its backend is destroyed.
void CaseDestroyedBackendLeavesUnknownTransfersBehind() {
  auto record = std::make_shared<XgmiFenceRecord>();
  auto owner = std::make_unique<Node>("owner", 0, record);
  auto writer = std::make_unique<Node>("writer", 1);
  owner->backend.RegisterRemoteEngine(writer->desc);
  writer->backend.RegisterRemoteEngine(owner->desc);
  auto loseTrack = [](const std::function<void(TransferStatus*)>& submit) {
    shared->gpuHeld = true;
    TransferStatus status;
    submit(&status);
    queriesFail = true;
    shared->gpuHeld = false;
    const bool failed = status.Failed();
    queriesFail = false;
    CHECK(failed);
  };
  loseTrack([&](TransferStatus* status) {
    owner->backend.ReadWrite(owner->mem, 0, writer->mem, 0, kBytes, status, 1, /*isRead=*/true);
  });
  owner.reset();
  CHECK(!record->Fence("writer").Ok());
  owner = std::make_unique<Node>("owner", 0, record);
  CHECK(!owner->backend.FenceRemoteEngine("writer").Ok());

  Node other("other", 0);
  writer->backend.RegisterRemoteEngine(other.desc);
  loseTrack([&](TransferStatus* status) { writer->Write(other, status); });
  writer.reset();
  CHECK(!other.backend.FenceRemoteEngine("writer").Ok());
}

// The key moved to another node while its first process, which the owner never registered, still
// has a copy in flight.
void CaseWriterAtTheGateCountsWhereverItsKeyIsNow() {
  Node owner("owner", 0), first("writer", 1), moved("writer", 1);
  first.backend.RegisterRemoteEngine(owner.desc);
  moved.desc.nodeId = "another_node";
  owner.backend.RegisterRemoteEngine(moved.desc);
  first.Fill(1);
  shared->gpuHeld = true;
  TransferStatus status;
  first.Write(owner, &status);
  FenceResult early = owner.backend.FenceRemoteEngine("writer");
  shared->gpuHeld = false;
  CHECK(early.supported && !early.Ok());
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
  CHECK(owner.Holds(1));
}

// The owner reads into memory it registered before it had an XGMI backend.
void CaseOwnReadIntoMemoryNeverExported() {
  Node peer("writer", 1);
  XgmiBackend owner("owner", IOEngineConfig{}, XgmiBackendConfig(2, 4));
  owner.RegisterRemoteEngine(peer.desc);
  void* p = nullptr;
  CHECK(hipMalloc(&p, kBytes) == hipSuccess);
  MemoryDesc mem;
  mem.engineKey = "owner";
  mem.id = 7;
  mem.deviceId = 0;
  mem.data = reinterpret_cast<uintptr_t>(p);
  mem.size = kBytes;
  mem.loc = MemoryLocationType::GPU;
  shared->gpuHeld = true;
  TransferStatus status;
  owner.ReadWrite(mem, 0, peer.mem, 0, kBytes, &status, 1, /*isRead=*/true);
  FenceResult early = owner.FenceRemoteEngine("writer");
  shared->gpuHeld = false;
  status.Wait();
  CHECK(status.Succeeded());
  CHECK(early.supported && !early.Ok());
}

// Another engine's memory as the local side would pass that engine's gate by.
void CaseLocalMemoryMustBeOwn() {
  Pair p;
  CHECK(!p.writer.backend.CanHandle(p.owner.mem, p.writer.mem));
  CHECK(p.writer.backend.CreateSession(p.owner.mem, p.writer.mem) == nullptr);
  p.writer.Fill(1);
  TransferStatus status;
  p.writer.backend.ReadWrite(p.owner.mem, 0, p.writer.mem, 0, kBytes, &status, 1, /*isRead=*/true);
  status.Wait();
  CHECK(status.Failed());
  CHECK(p.owner.Holds(0));
}

// While the owner has no XGMI backend, its record fences the peers that still map its memory.
void CaseFenceWithoutABackend() {
  auto record = std::make_shared<XgmiFenceRecord>();
  Node writer("writer", 1);
  auto owner = std::make_unique<Node>("owner", 0, record);
  const MemoryDesc buffer = owner->mem;
  uint8_t* data = owner->data;
  writer.backend.RegisterRemoteEngine(owner->desc);
  auto write = [&](TransferStatus* status) {
    writer.backend.ReadWrite(writer.mem, 0, buffer, 0, kBytes, status, 1, /*isRead=*/false);
  };
  writer.Fill(1);
  shared->gpuHeld = true;
  TransferStatus status, refused, after;
  write(&status);
  owner.reset();
  const bool early = record->Fence("writer").Ok();
  const bool untouched = data[0] == 0;
  shared->gpuHeld = false;
  CHECK(!early && untouched);
  CHECK(Eventually([&] { return record->Fence("writer").Ok(); }));
  CHECK(data[0] == 1);
  write(&refused);
  CHECK(Refused(&refused));
  CHECK(record->Unfence("writer"));
  CHECK(!record->Unfence("writer"));
  // Nor does a new backend go on with a fence that was lifted meanwhile.
  owner = std::make_unique<Node>("owner", 0, record);
  write(&after);
  after.Wait();
  CHECK(after.Succeeded());
}

// A peer described before it had an XGMI backend, and after. One of another incarnation that was
// only ever seen without a gate is not excused by that.
void CaseEarlyDescriptionOfAPeer() {
  Node owner("owner", 0), writer("writer", 1);
  EngineDesc early = writer.desc;
  early.backendDescs.clear();
  owner.backend.RegisterRemoteEngine(early);
  writer.backend.RegisterRemoteEngine(owner.desc);
  CHECK(!owner.backend.FenceRemoteEngine("writer").Ok());
  owner.backend.RegisterRemoteEngine(writer.desc);
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
  owner.backend.RegisterRemoteEngine(early);
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());

  EngineDesc old1 = early, old2 = early;
  old1.key = old2.key = "two";
  old1.incarnation = 1001;
  old2.incarnation = 1002;
  Node two("two", 1);
  two.desc.incarnation = 1001;
  for (const EngineDesc& desc : {old1, old2, two.desc}) owner.backend.RegisterRemoteEngine(desc);
  two.backend.RegisterRemoteEngine(owner.desc);
  CHECK(!owner.backend.FenceRemoteEngine("two").Ok());

  // Nor are engines from before there were incarnations told apart.
  Node three("three", 1);
  EngineDesc old3 = three.desc;
  three.desc.incarnation = old3.incarnation = 0;
  old3.backendDescs.clear();
  for (const EngineDesc& desc : {old3, three.desc}) owner.backend.RegisterRemoteEngine(desc);
  three.backend.RegisterRemoteEngine(owner.desc);
  CHECK(!owner.backend.FenceRemoteEngine("three").Ok());
}

// The owner exported nothing. A peer in its process can still copy to its GPU memory, by the
// pointer; that says nothing of other peers, and nothing if it has no GPU memory.
void CasePeerInTheSameProcess() {
  Node local("local", 1);
  EngineDesc early = local.desc;
  early.backendDescs.clear();
  auto record = std::make_shared<XgmiFenceRecord>();
  XgmiBackend owner("owner", IOEngineConfig{}, XgmiBackendConfig(2, 4), record);
  owner.RegisterRemoteEngine(early);
  CHECK(!owner.FenceRemoteEngine("local").supported);
  record->gpuMemory = true;
  FenceResult result = owner.FenceRemoteEngine("local");
  CHECK(result.supported && !result.Ok());
  CHECK(!owner.FenceRemoteEngine("never_registered").supported);
}

// A copy without a gate is over, but the application dropped its status.
void CaseGateIsTakenOnceEarlierCopiesAreOver() {
  for (const bool deregister : {false, true}) {
    Node owner("owner", 0), writer("writer", 1);
    EngineDesc early = owner.desc;
    early.backendDescs.clear();
    writer.backend.RegisterRemoteEngine(early);
    {
      TransferStatus status;
      writer.Write(owner, &status);
    }
    Gpu::Get().Wait(Gpu::Get().Submitted());
    if (deregister) writer.backend.DeregisterRemoteEngine(early);
    writer.backend.RegisterRemoteEngine(owner.desc);
    owner.backend.RegisterRemoteEngine(writer.desc);
    CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
  }
}

// The writer's backend is destroyed with a transfer nobody looked at. The owner must not go on
// waiting for it.
void CaseDestroyedBackendCountsOutWhatFinished() {
  Node owner("owner", 0);
  auto writer = std::make_unique<Node>("writer", 1);
  owner.backend.RegisterRemoteEngine(writer->desc);
  writer->backend.RegisterRemoteEngine(owner.desc);
  {
    TransferStatus status;
    writer->Write(owner, &status);
  }
  writer.reset();
  CHECK(owner.backend.FenceRemoteEngine("writer").Ok());
}

void CaseMonitor() {
  XgmiInFlightMonitor monitor;
  struct Transfer {
    std::shared_ptr<XgmiAdmission> admission;
    XgmiInFlightMonitor::Ticket ticket;
    std::atomic<int> polls{0};
  };
  auto add = [&](const std::shared_ptr<XgmiPeerState>& peer, bool finishes, bool known) {
    auto transfer = std::make_shared<Transfer>();
    transfer->admission = XgmiAdmission::Enter(peer);
    monitor.Add(
        transfer->admission,
        [transfer, finishes, known] {
          ++transfer->polls;
          if (finishes) transfer->admission->Finished();
          return known;
        },
        &transfer->ticket);
    return transfer;
  };
  // One nobody looks after is counted out and let go of, without a fence.
  auto peer = std::make_shared<XgmiPeerState>();
  std::weak_ptr<Transfer> dropped = add(peer, true, true);
  CHECK(!peer->ownGate.Drained());
  CHECK(Eventually([&] { return dropped.expired(); }, 1s));
  CHECK(peer->ownGate.Drained());
  // One the application sees finish is let go of at once, unpolled, and removing it twice is fine.
  auto seen = add(peer, true, true);
  monitor.Remove(&seen->ticket);
  monitor.Remove(&seen->ticket);
  CHECK(seen.use_count() == 1 && seen->polls == 0);
  // One that will never be known is not polled again, and stays counted in.
  auto unknown = add(peer, false, false);
  peer->ownGate.closed.store(1);
  CHECK(Eventually([&] { return unknown.use_count() == 1; }, 1s));
  CHECK(unknown->polls == 1);
  CHECK(!peer->ownGate.Drained());
}

// Signals, e.g. of a profiler, interrupt the calls of the handshake.
void CaseSignalsDoNotCostTheGate() {
  Node owner("owner", 0), writer("writer", 1);
  struct sigaction action{};
  action.sa_handler = [](int) {};
  action.sa_flags = SA_RESTART;
  CHECK(sigaction(SIGALRM, &action, nullptr) == 0);
  itimerval often{{0, 200}, {0, 200}}, never{};
  setitimer(ITIMER_REAL, &often, nullptr);
  int lost = 0;
  for (int i = 0; i < 1000; ++i) {
    writer.backend.RegisterRemoteEngine(owner.desc);
    lost += !writer.backend.CanHandle(writer.mem, owner.mem);
    writer.backend.DeregisterRemoteEngine(owner.desc);
  }
  setitimer(ITIMER_REAL, &never, nullptr);
  CHECK(lost == 0);
}

// Peers that connect to the gate server and say nothing do not cost the next one its gate.
void CaseSilentClientsDoNotStarveOthers() {
  Node owner("owner", 0), writer("writer", 1);
  const auto id = xgmi::DecodeGateBlob(owner.desc.backendDescs[BackendType::XGMI]);
  CHECK(id);
  std::string name = "mori-io-xgmi-gate-";
  for (uint8_t b : *id) {
    char hex[3];
    std::snprintf(hex, sizeof(hex), "%02x", b);
    name += hex;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path + 1, name.data(), name.size());
  int silent[2];
  for (int& fd : silent) {
    fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    CHECK(connect(fd, reinterpret_cast<sockaddr*>(&addr),
                  static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size())) == 0);
  }
  writer.backend.RegisterRemoteEngine(owner.desc);
  for (int fd : silent) close(fd);
  CHECK(writer.backend.CanHandle(writer.mem, owner.mem));
}

// A WRITE target need not register the writer, as in vLLM: it knows it by its gate.
void CaseUnregisteredWriterIsKnownByItsGate() {
  Node owner("owner", 0), writer("writer", 1);
  writer.backend.RegisterRemoteEngine(owner.desc);
  shared->gpuHeld = true;
  TransferStatus status, refused;
  writer.Write(owner, &status);
  CHECK(!owner.backend.FenceRemoteEngine("writer").Ok());
  shared->gpuHeld = false;
  FenceResult result = owner.backend.FenceRemoteEngine("writer");
  CHECK(result.Ok() && result.endpointsFenced == 1);
  writer.Write(owner, &refused);
  CHECK(Refused(&refused));
}

void CasePeersWithoutAGateAreNotCutOff() {
  Node owner("owner", 0), old("old", 1), unattached("unattached", 1), remote("remote", 1);
  old.desc.backendDescs.clear();  // as from a MORI without gates
  remote.desc.nodeId = "another_node";
  for (Node* n : {&old, &unattached, &remote}) owner.backend.RegisterRemoteEngine(n->desc);
  CHECK(!owner.backend.FenceRemoteEngine("old").Ok());
  CHECK(!owner.backend.FenceRemoteEngine("unattached").Ok());
  CHECK(!owner.backend.FenceRemoteEngine("never_registered").Ok());
  // One on another node has no way in over XGMI.
  FenceResult result = owner.backend.FenceRemoteEngine("remote");
  CHECK(!result.supported && result.endpointsFailed == 0);

  // Against an owner without gates, transfers work as they always did.
  EngineDesc plain = owner.desc;
  plain.backendDescs.clear();
  old.backend.RegisterRemoteEngine(plain);
  old.Fill(4);
  TransferStatus status;
  old.Write(owner, &status);
  status.Wait();
  CHECK(status.Succeeded() && owner.Holds(4));
}

void CaseFenceOutlivesDeregistration() {
  Pair p;
  TransferStatus first;
  p.writer.Write(p.owner, &first);
  first.Wait();
  // The writer lets go of the owner and comes back during the fence.
  CHECK(p.Fence().Ok());
  p.writer.backend.DeregisterRemoteEngine(p.owner.desc);
  CHECK(p.Fence().Ok());
  p.writer.backend.RegisterRemoteEngine(p.owner.desc);
  p.writer.Fill(5);
  TransferStatus refused;
  p.writer.Write(p.owner, &refused);
  CHECK(Refused(&refused));
  // Neither does the owner forget it by deregistering the writer.
  p.owner.backend.DeregisterRemoteEngine(p.writer.desc);
  p.owner.backend.RegisterRemoteEngine(p.writer.desc);
  TransferStatus stillRefused, own;
  p.writer.Write(p.owner, &stillRefused);
  CHECK(Refused(&stillRefused));
  p.owner.Write(p.writer, &own);
  CHECK(Refused(&own));
  CHECK(p.Fence().Ok());
  CHECK(p.Unfence());
  TransferStatus after;
  p.writer.Write(p.owner, &after);
  after.Wait();
  CHECK(after.Succeeded() && p.owner.Holds(5));
}

// The writer's process stops with a copy submitted and resumes later. The copy lands late, and
// not after a fence was granted.
void CaseStoppedProcessLandsNothingAfterTheFence() {
  // The child is forked before either backend starts a thread.
  void* p = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  CHECK(p != MAP_FAILED);
  int descPipe[2], ackPipe[2];
  CHECK(pipe(descPipe) == 0 && pipe(ackPipe) == 0);
  auto send = [](int fd, const auto& value) {
    msgpack::sbuffer buf;
    msgpack::pack(buf, value);
    uint32_t n = buf.size();
    CHECK(write(fd, &n, sizeof(n)) == sizeof(n) && write(fd, buf.data(), n) == n);
  };
  auto receive = [](int fd, auto* value) {
    uint32_t n = 0;
    CHECK(read(fd, &n, sizeof(n)) == sizeof(n));
    std::vector<char> buf(n);
    CHECK(read(fd, buf.data(), n) == n);
    msgpack::unpack(buf.data(), n).get().convert(*value);
  };
  shared->gpuHeld = true;
  shared->stage = 0;
  shared->command = 0;
  const pid_t child = fork();
  if (child == 0) {
    try {
      EngineDesc ownerDesc;
      MemoryDesc ownerMem;
      receive(descPipe[0], &ownerDesc);
      receive(descPipe[0], &ownerMem);
      Node writer("writer", 1);
      send(ackPipe[1], writer.desc);
      writer.backend.RegisterRemoteEngine(ownerDesc);
      writer.Fill(0xA5);
      TransferStatus status, late;
      writer.backend.ReadWrite(writer.mem, 0, ownerMem, 0, kBytes, &status, 1, false);
      shared->stage = 1;
      while (shared->command == 0) std::this_thread::sleep_for(1ms);
      writer.backend.ReadWrite(writer.mem, 0, ownerMem, 0, kBytes, &late, 2, false);
      shared->stage = Refused(&late) ? 2 : 3;
      while (true) pause();
    } catch (const std::exception& e) {
      std::printf("  child: %s\n", e.what());
    }
    _exit(1);
  }
  Node owner("owner", 0);
  // Memory both processes have, as an IPC mapping would give the child.
  owner.mem.data = reinterpret_cast<uintptr_t>(p);
  std::memcpy(owner.mem.ipcHandle.data(), &p, sizeof(p));
  auto holds = [&](uint8_t value) {
    for (size_t i = 0; i < kBytes; ++i) {
      if (static_cast<volatile uint8_t*>(p)[i] != value) return false;
    }
    return true;
  };
  send(descPipe[1], owner.desc);
  send(descPipe[1], owner.mem);
  EngineDesc writerDesc;
  receive(ackPipe[0], &writerDesc);
  owner.backend.RegisterRemoteEngine(writerDesc);
  const bool submitted = Eventually([&] { return shared->stage == 1; });
  kill(child, SIGSTOP);
  int st = 0;
  waitpid(child, &st, WUNTRACED);
  shared->gpuHeld = false;

  const bool whileStopped = owner.backend.FenceRemoteEngine("writer").Ok();
  const bool untouched = holds(0);
  kill(child, SIGCONT);
  const bool afterResume =
      Eventually([&] { return owner.backend.FenceRemoteEngine("writer").Ok(); });
  const bool landedFirst = holds(0xA5);
  std::memset(p, 0x11, kBytes);  // reused
  shared->command = 1;
  const bool lateRefused = Eventually([&] { return shared->stage >= 2; }) && shared->stage == 2;
  std::this_thread::sleep_for(50ms);
  const bool reusedIntact = holds(0x11);
  kill(child, SIGKILL);
  waitpid(child, &st, 0);
  for (int fd : {descPipe[0], descPipe[1], ackPipe[0], ackPipe[1]}) close(fd);
  CHECK(submitted);
  CHECK(!whileStopped && untouched);
  CHECK(afterResume && landedFirst);
  CHECK(lateRefused && reusedIntact);
}

// Transfers, fences and re-registrations at once. No write may land while the owner holds a
// granted fence.
void CaseRace() {
  Pair p;
  p.writer.Fill(1);
  std::atomic<bool> stop{false};
  std::atomic<int> done{0}, refused{0}, other{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&] {
      while (!stop) {
        TransferStatus status;
        p.writer.Write(p.owner, &status);
        status.Wait();
        if (status.Succeeded()) {
          ++done;
        } else if (Refused(&status)) {
          ++refused;
        } else {
          ++other;  // deregistered at the moment
        }
      }
    });
  }
  threads.emplace_back([&] {
    while (!stop) {
      p.writer.backend.DeregisterRemoteEngine(p.owner.desc);
      p.writer.backend.RegisterRemoteEngine(p.owner.desc);
      std::this_thread::sleep_for(2ms);
    }
  });
  // The owner's own reads of the writer's memory, and deregistrations of it, too.
  threads.emplace_back([&] {
    while (!stop) {
      TransferStatus status;
      p.owner.backend.ReadWrite(p.owner.mem, 0, p.writer.mem, 0, kBytes, &status, 1,
                                /*isRead=*/true);
      status.Wait();
    }
  });
  threads.emplace_back([&] {
    while (!stop) {
      p.owner.backend.DeregisterRemoteEngine(p.writer.desc);
      p.owner.backend.RegisterRemoteEngine(p.writer.desc);
      std::this_thread::sleep_for(3ms);
    }
  });
  int fences = 0, dirty = 0;
  const auto end = std::chrono::steady_clock::now() + 3s;
  while (std::chrono::steady_clock::now() < end) {
    if (p.Fence().Ok()) {
      ++fences;
      p.owner.Fill(9);
      std::this_thread::sleep_for(500us);
      if (!p.owner.Holds(9)) ++dirty;
    }
    p.Unfence();
    std::this_thread::sleep_for(1ms);
  }
  stop = true;
  for (auto& t : threads) t.join();
  std::printf("  (%d fences, %d writes, %d refused, %d while deregistered)\n", fences, done.load(),
              refused.load(), other.load());
  CHECK(dirty == 0);
  CHECK(fences > 50 && done > 50 && refused > 50);
}

}  // namespace

int main() {
  setenv("MORI_IO_XGMI_FENCE_TIMEOUT_MS", "100", 1);
  void* p =
      mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return 1;
  shared = new (p) Shared();
  const std::vector<std::pair<const char*, void (*)()>> cases = {
      // First: it forks, which is only sound while this process has one thread.
      {"stopped_process_lands_nothing_after_the_fence",
       CaseStoppedProcessLandsNothingAfterTheFence},
      {"fence_refuses_writes_until_unfenced", CaseFenceRefusesWritesUntilUnfenced},
      {"fence_waits_for_a_copy_nobody_polls", CaseFenceWaitsForACopyNobodyPolls},
      {"dropped_status_is_counted_out", CaseDroppedStatusIsCountedOut},
      {"failed_batch_is_waited_for", CaseFailedBatchIsWaitedFor},
      {"unknown_outcome_is_never_cut_off", CaseUnknownOutcomeIsNeverCutOff},
      {"own_read_holds_the_fence", CaseOwnReadHoldsTheFence},
      {"own_read_holds_the_fence_while_deregistering", CaseOwnReadHoldsTheFenceWhileDeregistering},
      {"gate_once_used_is_never_gone_around", CaseGateOnceUsedIsNeverGoneAround},
      {"nothing_passes_while_the_gate_is_asked_for_again",
       CaseNothingPassesWhileTheGateIsAskedForAgain},
      {"stopped_peer_holds_up_nobody_else", CaseStoppedPeerHoldsUpNobodyElse},
      {"gate_is_taken_when_copies_finish_meanwhile", CaseGateIsTakenWhenCopiesFinishMeanwhile},
      {"memory_of_another_engine_with_the_same_key", CaseMemoryOfAnotherEngineWithTheSameKey},
      {"recreated_backend_knows_its_peers", CaseRecreatedBackendKnowsItsPeers},
      {"gate_does_not_vouch_for_earlier_copies", CaseGateDoesNotVouchForEarlierCopies},
      {"gate_is_not_taken_with_copies_in_flight", CaseGateIsNotTakenWithCopiesInFlight},
      {"destroyed_backend_leaves_unknown_transfers_behind",
       CaseDestroyedBackendLeavesUnknownTransfersBehind},
      {"writer_at_the_gate_counts_wherever_its_key_is_now",
       CaseWriterAtTheGateCountsWhereverItsKeyIsNow},
      {"own_read_into_memory_never_exported", CaseOwnReadIntoMemoryNeverExported},
      {"local_memory_must_be_own", CaseLocalMemoryMustBeOwn},
      {"fence_without_a_backend", CaseFenceWithoutABackend},
      {"early_description_of_a_peer", CaseEarlyDescriptionOfAPeer},
      {"peer_in_the_same_process", CasePeerInTheSameProcess},
      {"gate_is_taken_once_earlier_copies_are_over", CaseGateIsTakenOnceEarlierCopiesAreOver},
      {"destroyed_backend_counts_out_what_finished", CaseDestroyedBackendCountsOutWhatFinished},
      {"monitor", CaseMonitor},
      {"signals_do_not_cost_the_gate", CaseSignalsDoNotCostTheGate},
      {"silent_clients_do_not_starve_others", CaseSilentClientsDoNotStarveOthers},
      {"unregistered_writer_is_known_by_its_gate", CaseUnregisteredWriterIsKnownByItsGate},
      {"peers_without_a_gate_are_not_cut_off", CasePeersWithoutAGateAreNotCutOff},
      {"fence_outlives_deregistration", CaseFenceOutlivesDeregistration},
      {"race", CaseRace},
  };
  int failed = 0;
  for (const auto& [name, run] : cases) {
    shared->gpuHeld = false;
    try {
      run();
      std::printf("[PASS] %s\n", name);
    } catch (const std::exception& e) {
      std::printf("[FAIL] %s: %s\n", name, e.what());
      ++failed;
    }
  }
  return failed == 0 ? 0 : 1;
}
