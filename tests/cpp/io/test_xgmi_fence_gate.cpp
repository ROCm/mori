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

// The gate behind the XGMI fence, without a GPU: the peer is a real process that is stopped,
// resumed and killed, and a directory stands in for KFD's list of processes.
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/io/xgmi/fence_gate.hpp"

using namespace mori::io::xgmi;
using namespace std::chrono_literals;

#define CHECK(x)                                                                                  \
  do {                                                                                            \
    if (!(x)) throw std::runtime_error(std::string(#x) + " at line " + std::to_string(__LINE__)); \
  } while (false)

namespace {

const std::string kPeer = "peer_engine";

GateId MakeId(uint8_t fill) {
  GateId id;
  id.fill(fill);
  return id;
}

bool Eventually(const std::function<bool()>& condition, std::chrono::milliseconds limit = 5s) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (!condition()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

// Stands in for /sys/class/kfd/kfd/proc.
class FakeKfd {
 public:
  FakeKfd() {
    char path[] = "/tmp/mori_fake_kfd_XXXXXX";
    if (mkdtemp(path) == nullptr) throw std::runtime_error("mkdtemp");
    dir_ = path;
  }
  ~FakeKfd() { std::filesystem::remove_all(dir_); }
  const std::string& Dir() const { return dir_; }
  void Add(pid_t pid) { std::filesystem::create_directory(Entry(pid)); }
  void Remove(pid_t pid) { std::filesystem::remove(Entry(pid)); }
  std::string Entry(pid_t pid) const { return dir_ + "/" + std::to_string(pid); }

 private:
  std::string dir_;
};

// What a child process and the test both see.
struct Shared {
  std::atomic<int> stage{0};
  std::atomic<int> command{0};
  std::atomic<uint64_t> writes{0};
  std::atomic<uint64_t> refused{0};
  // The "GPU memory" of the owner.
  std::atomic<uint64_t> buffer{0};
};

class SharedMemory {
 public:
  SharedMemory() {
    void* p =
        mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap");
    shared_ = new (p) Shared();
  }
  ~SharedMemory() { (void)munmap(shared_, sizeof(Shared)); }
  Shared* operator->() { return shared_; }

 private:
  Shared* shared_;
};

// Runs `body` in a child process, which is killed and reaped at the latest here.
class Child {
 public:
  explicit Child(const std::function<void()>& body) : pid_(fork()) {
    if (pid_ < 0) throw std::runtime_error("fork");
    if (pid_ == 0) {
      body();
      _exit(0);
    }
  }
  ~Child() { Kill(); }
  pid_t Pid() const { return pid_; }
  void Stop() {
    kill(pid_, SIGSTOP);
    int status = 0;
    waitpid(pid_, &status, WUNTRACED);
    CHECK(WIFSTOPPED(status));
  }
  void Resume() { kill(pid_, SIGCONT); }
  void Kill() {
    if (reaped_) return;
    kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
    reaped_ = true;
  }

 private:
  pid_t pid_;
  bool reaped_{false};
};

std::shared_ptr<GatePage> MustAttach(const GateServer& server, const GateId& self) {
  std::string error;
  auto page = AttachGate(server.Id(), self, kPeer, &error);
  if (!page) throw std::runtime_error("attach: " + error);
  page->attached.store(1);
  return page;
}

void CaseBlobRoundTrips() {
  const GateId id = MakeId(7);
  auto blob = EncodeGateBlob(id);
  CHECK(DecodeGateBlob(blob) == id);
  blob.push_back(1);  // appended by a later version
  CHECK(DecodeGateBlob(blob) == id);
  CHECK(!DecodeGateBlob({}));  // from a MORI without gates
  blob.resize(10);
  CHECK(!DecodeGateBlob(blob));
  blob = EncodeGateBlob(id);
  blob[0] = 0;
  CHECK(!DecodeGateBlob(blob));
}

void CaseIdlePeerIsCutOffAndLetBackIn() {
  GateServer server;
  CHECK(server.Running());
  const GateId id = MakeId(1);
  auto page = MustAttach(server, id);
  CHECK(page->Enter());
  page->Leave();

  server.Close(kPeer);
  auto verdict = server.Check(kPeer, {id});
  CHECK(verdict.safe && verdict.gatesClosed == 1 && verdict.gatesFailed == 0);
  CHECK(!page->Enter());
  CHECK(page->Drained());

  server.Open(kPeer);
  CHECK(page->Enter());
  page->Leave();
}

void CaseTransferInFlightHoldsTheFence() {
  GateServer server;
  const GateId id = MakeId(1);
  auto page = MustAttach(server, id);
  CHECK(page->Enter());
  server.Close(kPeer);
  auto verdict = server.Check(kPeer, {id});
  CHECK(!verdict.safe && verdict.gatesFailed == 1 && !verdict.reason.empty());
  page->Leave();
  CHECK(server.Check(kPeer, {id}).safe);
}

void CaseOnlyTheFencedPeerIsClosed() {
  GateServer server;
  std::string error;
  auto other = AttachGate(server.Id(), MakeId(2), "other_engine", &error);
  CHECK(other);
  auto page = MustAttach(server, MakeId(1));
  server.Close(kPeer);
  CHECK(!page->Enter());
  CHECK(other->Enter());
  other->Leave();
}

void CaseGateHandedOutDuringAFenceStartsClosed() {
  GateServer server;
  server.Close(kPeer);
  auto page = MustAttach(server, MakeId(1));
  CHECK(!page->Enter());
  server.Open(kPeer);
  CHECK(page->Enter());
  page->Leave();
}

// A peer that uses no gate, or is not known to use one, is never reported as cut off.
void CaseUngatedIncarnationIsNotSafe() {
  GateServer server;
  const GateId id = MakeId(1);
  server.Close(kPeer);
  CHECK(!server.Check(kPeer, {id}).safe);
  CHECK(!server.Check(kPeer, {std::nullopt}).safe);
  CHECK(!server.Check(kPeer, {}).safe);

  auto page = MustAttach(server, id);
  CHECK(server.Check(kPeer, {id}).safe);
  CHECK(server.Check(kPeer, {}).safe);  // known by its gate alone
  // The key was also registered for others.
  CHECK(!server.Check(kPeer, {id, MakeId(2)}).safe);
  CHECK(!server.Check(kPeer, {std::nullopt, id}).safe);
  auto second = MustAttach(server, MakeId(2));
  CHECK(server.Check(kPeer, {id, MakeId(2)}).safe);
  // A gate the peer was handed but does not take vouches for nothing.
  std::string error;
  auto third = AttachGate(server.Id(), MakeId(3), kPeer, &error);
  CHECK(third && third->attached.load() == 0);
  CHECK(!server.Check(kPeer, {MakeId(3)}).safe);
}

void CaseDetachedGateIsSafeAndStaysKnown() {
  GateServer server;
  const GateId id = MakeId(1);
  auto page = MustAttach(server, id);
  page->detached.store(1);
  // Attaching again drops the old gate from the list, not what is known of the peer.
  auto next = MustAttach(server, MakeId(2));
  server.Close(kPeer);
  auto verdict = server.Check(kPeer, {id, MakeId(2)});
  CHECK(verdict.safe && verdict.gatesClosed == 1);
}

void CaseAttachFailsWithoutAServer() {
  GateId gone;
  {
    GateServer server;
    gone = server.Id();
  }
  std::string error;
  bool unreachable = false;
  CHECK(!AttachGate(gone, MakeId(1), kPeer, &error, &unreachable));
  CHECK(!error.empty() && unreachable);

  // One that is there but does not answer is another matter.
  SharedMemory shared;
  int ids[2];
  CHECK(pipe(ids) == 0);
  Child child([&] {
    GateServer server;
    (void)!write(ids[1], server.Id().data(), sizeof(GateId));
    pause();
  });
  GateId stopped;
  CHECK(read(ids[0], stopped.data(), sizeof(stopped)) == sizeof(stopped));
  child.Stop();
  error.clear();
  CHECK(!AttachGate(stopped, MakeId(1), kPeer, &error, &unreachable));
  CHECK(!error.empty() && !unreachable);
  close(ids[0]);
  close(ids[1]);
}

size_t OpenHandles() {
  size_t count = 0;
  for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    ++count;
  }
  return count;
}

// A server that answers with another number of handles than one is refused, and none of them is
// left open here.
void CaseMalformedReplyLeaksNoHandles() {
  const GateId id = MakeId(0x5a);
  std::string name = "mori-io-xgmi-gate-";
  for (size_t i = 0; i < id.size(); ++i) name += "5a";
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path + 1, name.data(), name.size());
  const int listener = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  CHECK(listener >= 0);
  CHECK(bind(listener, reinterpret_cast<sockaddr*>(&addr),
             static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size())) == 0);
  CHECK(listen(listener, 8) == 0);
  constexpr int kMaxHandles = 3;
  constexpr int kRounds = 10;
  std::thread server([&] {
    for (int i = 0; i < (kMaxHandles + 1) * kRounds; ++i) {
      const int handles = i / kRounds;
      const int conn = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
      char hello[1024];
      (void)!recv(conn, hello, sizeof(hello), 0);
      char ok = 1;
      iovec iov{&ok, sizeof(ok)};
      alignas(cmsghdr) char control[CMSG_SPACE(kMaxHandles * sizeof(int))] = {};
      msghdr msg{};
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      if (handles > 0) {
        msg.msg_control = control;
        msg.msg_controllen = CMSG_SPACE(handles * sizeof(int));
        cmsghdr* header = CMSG_FIRSTHDR(&msg);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(handles * sizeof(int));
        const int fds[kMaxHandles] = {listener, listener, listener};
        std::memcpy(CMSG_DATA(header), fds, handles * sizeof(int));
      }
      (void)!sendmsg(conn, &msg, MSG_NOSIGNAL);
      close(conn);
    }
  });
  const size_t before = OpenHandles();
  int attached = 0;
  for (int i = 0; i < (kMaxHandles + 1) * kRounds; ++i) {
    std::string error;
    attached += AttachGate(id, MakeId(1), kPeer, &error) != nullptr;
  }
  server.join();
  const size_t after = OpenHandles();
  close(listener);
  CHECK(attached == 0);
  CHECK(after == before);
}

void CaseKfdWatch() {
  FakeKfd kfd;
  const pid_t pid = 4242;
  CHECK(!KfdProcessWatch::Open(kfd.Dir(), pid));  // unseen, so nothing can be told from it
  CHECK(!KfdProcessWatch::Open(kfd.Dir(), 0));
  kfd.Add(pid);
  auto watch = KfdProcessWatch::Open(kfd.Dir(), pid);
  CHECK(watch && !watch->Gone());
  // The pid is reused: created before the old one goes, so that the inode number differs.
  const std::string next = kfd.Dir() + "/next";
  std::filesystem::create_directory(next);
  kfd.Remove(pid);
  CHECK(watch->Gone());
  std::filesystem::rename(next, kfd.Entry(pid));
  CHECK(watch->Gone());
  // The whole listing gone says nothing about the process.
  auto again = KfdProcessWatch::Open(kfd.Dir(), pid);
  CHECK(again);
  std::filesystem::rename(kfd.Dir(), kfd.Dir() + ".moved");
  CHECK(!again->Gone());
  std::filesystem::rename(kfd.Dir() + ".moved", kfd.Dir());
  CHECK(!again->Gone());
}

// The pid the server sees the child under, if it can.
bool HostPidsVisible() {
  struct stat st;
  return stat("/proc/self/ns/pid", &st) == 0 && st.st_ino == 0xEFFFFFFC;
}

// The peer stops with a transfer admitted and resumes later: no fence may succeed in between,
// and once one has, nothing more is written.
void CaseStoppedPeerWithATransferInFlight() {
  GateServer server;
  SharedMemory shared;
  const GateId id = MakeId(1);
  Child child([&] {
    auto page = MustAttach(server, id);
    CHECK(page->Enter());
    shared->stage = 1;  // stopped here, between the check and the copy
    while (shared->command == 0) usleep(100);
    shared->buffer = 0xA5;
    page->Leave();
    shared->stage = 2;
    if (page->Enter()) shared->buffer = 0xBAD;
    shared->stage = 3;
    pause();
  });
  CHECK(Eventually([&] { return shared->stage == 1; }));
  child.Stop();
  server.Close(kPeer);
  for (int i = 0; i < 20; ++i) {
    CHECK(!server.Check(kPeer, {id}).safe);
    std::this_thread::sleep_for(1ms);
  }
  shared->command = 1;
  child.Resume();
  CHECK(Eventually([&] { return server.Check(kPeer, {id}).safe; }));
  CHECK(shared->buffer == 0xA5);  // landed before the fence was granted
  shared->buffer = 0;             // handed to someone else
  CHECK(Eventually([&] { return shared->stage == 3; }));
  CHECK(shared->buffer == 0);
}

// The peer stops with nothing in flight: the fence needs no answer from it.
void CaseStoppedIdlePeerIsCutOff() {
  GateServer server;
  SharedMemory shared;
  const GateId id = MakeId(1);
  Child child([&] {
    auto page = MustAttach(server, id);
    shared->stage = 1;
    while (shared->command == 0) usleep(100);
    if (page->Enter()) shared->buffer = 0xBAD;
    shared->stage = 2;
    pause();
  });
  CHECK(Eventually([&] { return shared->stage == 1; }));
  child.Stop();
  server.Close(kPeer);
  CHECK(server.Check(kPeer, {id}).safe);
  shared->command = 1;
  child.Resume();
  CHECK(Eventually([&] { return shared->stage == 2; }));
  CHECK(shared->buffer == 0);
}

// The peer is killed with a transfer in flight. Its exit is no proof, only the end of its KFD
// entry is.
void CaseKilledPeer() {
  if (!HostPidsVisible()) {
    std::puts("  (skipped: not in the host pid namespace)");
    return;
  }
  FakeKfd kfd;
  GateServer server(kfd.Dir());
  SharedMemory shared;
  const GateId id = MakeId(1);
  Child child([&] {
    while (shared->command == 0) usleep(100);
    auto page = MustAttach(server, id);
    CHECK(page->Enter());
    shared->stage = 1;
    pause();
  });
  kfd.Add(child.Pid());
  shared->command = 1;
  CHECK(Eventually([&] { return shared->stage == 1; }));
  server.Close(kPeer);
  CHECK(!server.Check(kPeer, {id}).safe);
  child.Kill();
  CHECK(!server.Check(kPeer, {id}).safe);
  kfd.Remove(child.Pid());
  CHECK(server.Check(kPeer, {id}).safe);
  CHECK(server.Check(kPeer, {id}).gatesClosed == 1);
  // It restarts under the same key.
  auto page = MustAttach(server, MakeId(2));
  CHECK(!page->Enter());
  CHECK(server.Check(kPeer, {id, MakeId(2)}).safe);
}

// Without a KFD entry to watch, a dead peer with a transfer in flight is never cut off.
void CaseKilledPeerThatCannotBeWatched() {
  FakeKfd kfd;
  GateServer server(kfd.Dir());
  SharedMemory shared;
  const GateId id = MakeId(1);
  Child child([&] {
    auto page = MustAttach(server, id);
    CHECK(page->Enter());
    shared->stage = 1;
    pause();
  });
  CHECK(Eventually([&] { return shared->stage == 1; }));
  child.Kill();
  server.Close(kPeer);
  CHECK(!server.Check(kPeer, {id}).safe);
}

// Threads of another process write as fast as they can while the owner fences, reuses the
// buffer and unfences, over and over. No write may land in the buffer while it is reused.
void CaseFenceRacesWriters() {
  constexpr int kThreads = 3;
  GateServer server;
  SharedMemory shared;
  const GateId id = MakeId(1);
  Child child([&] {
    auto page = MustAttach(server, id);
    std::vector<std::thread> writers;
    for (int t = 0; t < kThreads; ++t) {
      writers.emplace_back([&] {
        while (shared->command == 0) {
          if (page->Enter()) {
            shared->buffer.store(1, std::memory_order_relaxed);
            page->Leave();
            shared->writes.fetch_add(1);
          } else {
            shared->refused.fetch_add(1);
          }
        }
      });
    }
    shared->stage = 1;
    for (auto& w : writers) w.join();
    shared->stage = 2;
    pause();
  });
  CHECK(Eventually([&] { return shared->stage == 1; }));
  int fences = 0;
  const auto end = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < end) {
    server.Close(kPeer);
    CHECK(Eventually([&] { return server.Check(kPeer, {id}).safe; }));
    shared->buffer.store(2);
    for (int i = 0; i < 200; ++i) CHECK(shared->buffer.load() == 2);
    ++fences;
    server.Open(kPeer);
    std::this_thread::sleep_for(20us);
  }
  shared->command = 1;
  CHECK(Eventually([&] { return shared->stage == 2; }));
  std::printf("  (%d fences, %llu writes, %llu refused)\n", fences,
              static_cast<unsigned long long>(shared->writes.load()),
              static_cast<unsigned long long>(shared->refused.load()));
  CHECK(fences > 100 && shared->writes > 100 && shared->refused > 100);
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> cases = {
      {"blob_round_trips", CaseBlobRoundTrips},
      {"idle_peer_is_cut_off_and_let_back_in", CaseIdlePeerIsCutOffAndLetBackIn},
      {"transfer_in_flight_holds_the_fence", CaseTransferInFlightHoldsTheFence},
      {"only_the_fenced_peer_is_closed", CaseOnlyTheFencedPeerIsClosed},
      {"gate_handed_out_during_a_fence_starts_closed", CaseGateHandedOutDuringAFenceStartsClosed},
      {"ungated_incarnation_is_not_safe", CaseUngatedIncarnationIsNotSafe},
      {"detached_gate_is_safe_and_stays_known", CaseDetachedGateIsSafeAndStaysKnown},
      {"attach_fails_without_a_server", CaseAttachFailsWithoutAServer},
      {"malformed_reply_leaks_no_handles", CaseMalformedReplyLeaksNoHandles},
      {"kfd_watch", CaseKfdWatch},
      {"stopped_peer_with_a_transfer_in_flight", CaseStoppedPeerWithATransferInFlight},
      {"stopped_idle_peer_is_cut_off", CaseStoppedIdlePeerIsCutOff},
      {"killed_peer", CaseKilledPeer},
      {"killed_peer_that_cannot_be_watched", CaseKilledPeerThatCannotBeWatched},
      {"fence_races_writers", CaseFenceRacesWriters},
  };
  int failed = 0;
  for (const auto& [name, run] : cases) {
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
