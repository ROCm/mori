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
#include "src/io/xgmi/fence_gate.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <new>
#include <random>
#include <utility>

namespace mori {
namespace io {
namespace xgmi {

namespace {

constexpr size_t kPageBytes = 4096;
static_assert(sizeof(GatePage) <= kPageBytes);
constexpr size_t kMaxKeyBytes = 4096;
// Both ends are on this node and answer at once unless one is stopped. The server takes one peer
// at a time, so it gives up on a silent one well before those behind it give up on the server.
constexpr std::chrono::milliseconds kServerTimeout{500};
constexpr std::chrono::milliseconds kPeerTimeout{2000};

struct Hello {
  uint32_t magic{GatePage::kMagic};
  uint32_t version{GatePage::kVersion};
  GateId peer{};
  // The sender's pid if it runs in the initial pid namespace, else 0.
  int32_t hostPid{0};
  uint32_t keyBytes{0};
  // The engine key follows.
};

std::string Errno(const std::string& what) { return what + ": " + std::strerror(errno); }

class Fd {
 public:
  explicit Fd(int fd) : fd_(fd) {}
  ~Fd() {
    if (fd_ >= 0) close(fd_);
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int get() const { return fd_; }
  int release() { return std::exchange(fd_, -1); }

 private:
  int fd_;
};

// KFD names its entries by host pid, which only the initial pid namespace shows. That
// namespace has a fixed inode number (PROC_PID_INIT_INO).
bool InInitialPidNamespace() {
  constexpr ino_t kInitialPidNamespaceInode = 0xEFFFFFFC;
  struct stat st;
  return stat("/proc/self/ns/pid", &st) == 0 && st.st_ino == kInitialPidNamespaceInode;
}

// Abstract, so that nothing is left behind, and in reach wherever ROCr's own dma-buf IPC,
// which uses an abstract socket too, is.
socklen_t GateAddress(const GateId& id, sockaddr_un* addr) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string name = "mori-io-xgmi-gate-";
  for (uint8_t b : id) {
    name += kHex[b >> 4];
    name += kHex[b & 0xf];
  }
  *addr = {};
  addr->sun_family = AF_UNIX;
  std::memcpy(addr->sun_path + 1, name.data(), name.size());
  return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size());
}

void SetHandshakeTimeout(int fd, std::chrono::milliseconds timeout) {
  timeval tv{timeout.count() / 1000, (timeout.count() % 1000) * 1000};
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// `call`, again while a signal interrupts it. That it does even with SA_RESTART, as the socket has
// a timeout. The time limit is for signals that keep coming, each of which starts it anew.
template <typename Call>
auto Uninterrupted(std::chrono::milliseconds timeout, Call call) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto result = call();
  while (result < 0 && errno == EINTR && std::chrono::steady_clock::now() < deadline) {
    result = call();
  }
  return result;
}

std::shared_ptr<GatePage> MapGate(int fd) {
  void* addr = mmap(nullptr, kPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (addr == MAP_FAILED) return nullptr;
  return std::shared_ptr<GatePage>(static_cast<GatePage*>(addr),
                                   [](GatePage* page) { (void)munmap(page, kPageBytes); });
}

bool SendGate(int sock, int gateFd) {
  char ok = 1;
  iovec iov{&ok, sizeof(ok)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);
  cmsghdr* header = CMSG_FIRSTHDR(&msg);
  header->cmsg_level = SOL_SOCKET;
  header->cmsg_type = SCM_RIGHTS;
  header->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(header), &gateFd, sizeof(int));
  return Uninterrupted(kServerTimeout, [&] { return sendmsg(sock, &msg, MSG_NOSIGNAL); }) ==
         static_cast<ssize_t>(sizeof(ok));
}

int ReceiveGate(int sock) {
  char ok = 0;
  iovec iov{&ok, sizeof(ok)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);
  if (Uninterrupted(kPeerTimeout, [&] { return recvmsg(sock, &msg, MSG_CMSG_CLOEXEC); }) !=
      static_cast<ssize_t>(sizeof(ok))) {
    return -1;
  }
  // Every handle that came along is ours to close, also those of a reply that is not understood.
  std::vector<int> fds;
  for (cmsghdr* header = CMSG_FIRSTHDR(&msg); header != nullptr;
       header = CMSG_NXTHDR(&msg, header)) {
    if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS) continue;
    const size_t count = (header->cmsg_len - CMSG_LEN(0)) / sizeof(int);
    const size_t before = fds.size();
    fds.resize(before + count);
    std::memcpy(fds.data() + before, CMSG_DATA(header), count * sizeof(int));
  }
  if (fds.size() == 1 && (msg.msg_flags & MSG_CTRUNC) == 0) return fds[0];
  for (int fd : fds) close(fd);
  return -1;
}

}  // namespace

/* ---------------------------------------------------------------------------------------------- */
/*                                         KfdProcessWatch                                        */
/* ---------------------------------------------------------------------------------------------- */

std::optional<KfdProcessWatch> KfdProcessWatch::Open(const std::string& kfdProcDir, pid_t hostPid) {
  if (hostPid <= 0) return std::nullopt;
  struct stat st;
  if (stat((kfdProcDir + "/" + std::to_string(hostPid)).c_str(), &st) != 0) return std::nullopt;
  KfdProcessWatch watch;
  watch.kfdProcDir_ = kfdProcDir;
  watch.hostPid_ = hostPid;
  watch.inode_ = st.st_ino;
  return watch;
}

bool KfdProcessWatch::Gone() const {
  struct stat st;
  if (stat((kfdProcDir_ + "/" + std::to_string(hostPid_)).c_str(), &st) == 0) {
    return st.st_ino != inode_;
  }
  // Not when the whole listing went away: that says nothing about the process.
  return errno == ENOENT && stat(kfdProcDir_.c_str(), &st) == 0;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           GateServer                                           */
/* ---------------------------------------------------------------------------------------------- */

GateServer::GateServer(std::string kfdProcDir) : kfdProcDir_(std::move(kfdProcDir)) {
  try {
    std::random_device random;
    for (uint8_t& b : id_) b = static_cast<uint8_t>(random());
  } catch (const std::exception&) {
    return;  // not Running
  }

  Fd listener(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
  Fd stop(eventfd(0, EFD_CLOEXEC));
  if (listener.get() < 0 || stop.get() < 0) return;
  sockaddr_un addr;
  const socklen_t len = GateAddress(id_, &addr);
  if (bind(listener.get(), reinterpret_cast<sockaddr*>(&addr), len) != 0 ||
      listen(listener.get(), 128) != 0) {
    return;
  }
  listenFd_ = listener.get();
  stopFd_ = stop.get();
  try {
    thread_ = std::thread([this] { Serve(); });
  } catch (const std::exception&) {
    listenFd_ = stopFd_ = -1;
    return;
  }
  (void)listener.release();
  (void)stop.release();
}

GateServer::~GateServer() {
  if (!Running()) return;
  uint64_t one = 1;
  (void)!write(stopFd_, &one, sizeof(one));
  thread_.join();
  close(listenFd_);
  close(stopFd_);
}

void GateServer::Serve() {
  while (true) {
    pollfd fds[2] = {{listenFd_, POLLIN, 0}, {stopFd_, POLLIN, 0}};
    if (poll(fds, 2, -1) < 0) {
      if (errno == EINTR) continue;
      return;
    }
    if (fds[1].revents != 0) return;
    Fd conn(accept4(listenFd_, nullptr, nullptr, SOCK_CLOEXEC));
    if (conn.get() >= 0) {
      try {
        HandleConnection(conn.get());
      } catch (const std::exception&) {
        // Out of memory: this peer gets no gate, and does not use XGMI.
      }
    } else if (errno == EMFILE || errno == ENFILE) {
      // The connection stays queued, so poll would return at once.
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

void GateServer::HandleConnection(int fd) {
  SetHandshakeTimeout(fd, kServerTimeout);
  std::vector<char> message(sizeof(Hello) + kMaxKeyBytes);
  const ssize_t got =
      Uninterrupted(kServerTimeout, [&] { return recv(fd, message.data(), message.size(), 0); });
  if (got < static_cast<ssize_t>(sizeof(Hello))) return;
  Hello hello;
  std::memcpy(&hello, message.data(), sizeof(hello));
  if (hello.magic != GatePage::kMagic || hello.version != GatePage::kVersion ||
      sizeof(Hello) + hello.keyBytes != static_cast<size_t>(got)) {
    return;
  }
  const std::string key(message.data() + sizeof(Hello), hello.keyBytes);

  // Seen from the initial pid namespace, the kernel tells the peer's host pid whatever
  // namespace the peer is in.
  pid_t hostPid = hello.hostPid;
  if (InInitialPidNamespace()) {
    ucred cred{};
    socklen_t credBytes = sizeof(cred);
    const bool known = getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &credBytes) == 0;
    hostPid = known ? cred.pid : 0;
  }

  Fd gateFd(memfd_create("mori-io-xgmi-gate", MFD_CLOEXEC));
  if (gateFd.get() < 0 || ftruncate(gateFd.get(), kPageBytes) != 0) return;
  Attachment attachment;
  attachment.peer = hello.peer;
  attachment.page = MapGate(gateFd.get());
  if (!attachment.page) return;
  new (attachment.page.get()) GatePage();
  attachment.process = KfdProcessWatch::Open(kfdProcDir_, hostPid);

  // Listed before the peer can use it, so that a fence never misses it.
  std::lock_guard<std::mutex> lock(mu_);
  Peer& peer = peers_[key];
  auto& list = peer.attachments;
  for (Attachment& a : list) {
    a.gone = a.gone || a.page->detached.load() != 0 || (a.process && a.process->Gone());
    if (a.gone) peer.settledIds.insert(a.peer);
  }
  list.erase(std::remove_if(list.begin(), list.end(), [](const Attachment& a) { return a.gone; }),
             list.end());
  if (closedKeys_.count(key) != 0) attachment.page->closed.store(1);
  list.push_back(std::move(attachment));
  if (!SendGate(fd, gateFd.get())) list.pop_back();
}

void GateServer::Close(const std::string& peerKey) {
  std::lock_guard<std::mutex> lock(mu_);
  closedKeys_.insert(peerKey);
  auto it = peers_.find(peerKey);
  if (it == peers_.end()) return;
  for (Attachment& a : it->second.attachments) a.page->closed.store(1);
}

void GateServer::Open(const std::string& peerKey) {
  std::lock_guard<std::mutex> lock(mu_);
  closedKeys_.erase(peerKey);
  auto it = peers_.find(peerKey);
  if (it == peers_.end()) return;
  for (Attachment& a : it->second.attachments) a.page->closed.store(0);
}

bool GateServer::HasAttached(const std::string& peerKey) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = peers_.find(peerKey);
  if (it == peers_.end()) return false;
  const auto& list = it->second.attachments;
  return std::any_of(list.begin(), list.end(),
                     [](const Attachment& a) { return a.page->attached.load() != 0; });
}

bool GateServer::IsSafe(Attachment* a) {
  if (a->gone || a->page->detached.load() != 0) return true;
  if (a->page->Closed() && a->page->Drained()) return true;
  a->gone = a->process && a->process->Gone();
  return a->gone;
}

GateServer::Verdict GateServer::Check(const std::string& peerKey,
                                      const std::vector<std::optional<GateId>>& incarnations) {
  Verdict verdict;
  std::lock_guard<std::mutex> lock(mu_);
  Peer& peer = peers_[peerKey];
  for (Attachment& a : peer.attachments) {
    // One the peer has not taken: it goes through another gate, or through none, which the
    // incarnations below tell apart, unless its process is gone.
    const bool attached = a.page->attached.load() != 0;
    if (!attached && !(a.process && a.process->Gone())) continue;
    peer.settledIds.insert(a.peer);
    if (IsSafe(&a)) {
      ++verdict.gatesClosed;
      continue;
    }
    ++verdict.gatesFailed;
    verdict.reason =
        std::to_string(a.page->inFlight.load()) +
        " transfer(s) it has not seen finish are in flight; fence it again once it has, or once "
        "its process is gone" +
        (a.process ? " (KFD process " + std::to_string(a.process->HostPid()) + ")"
                   : ", which this engine cannot observe: that needs the host pid namespace and "
                     "/sys/class/kfd");
  }
  for (const auto& id : incarnations) {
    if (id && peer.settledIds.count(*id) != 0) continue;
    ++verdict.gatesFailed;
    verdict.canChange = false;
    verdict.reason = id ? "it has not attached to this engine's transfer gate"
                        : "it was registered here with a description that names no "
                          "XGMI gate: register its current one, unless its MORI is too old";
  }
  if (incarnations.empty() && peer.settledIds.empty()) {
    ++verdict.gatesFailed;
    verdict.canChange = false;
    verdict.reason =
        "it was never registered here and has not attached to this engine's transfer "
        "gate, so whether it uses the gate is not known";
  }
  verdict.safe = verdict.gatesFailed == 0;
  return verdict;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           Peer's side                                          */
/* ---------------------------------------------------------------------------------------------- */

namespace {
constexpr std::array<uint8_t, 4> kBlobMagic = {'M', 'X', 'G', '1'};
}  // namespace

std::vector<uint8_t> EncodeGateBlob(const GateId& id) {
  std::vector<uint8_t> blob(kBlobMagic.begin(), kBlobMagic.end());
  blob.insert(blob.end(), id.begin(), id.end());
  return blob;
}

std::optional<GateId> DecodeGateBlob(const std::vector<uint8_t>& blob) {
  // Longer is a later version's, which may append.
  if (blob.size() < kBlobMagic.size() + sizeof(GateId) ||
      !std::equal(kBlobMagic.begin(), kBlobMagic.end(), blob.begin())) {
    return std::nullopt;
  }
  GateId id;
  std::copy_n(blob.begin() + kBlobMagic.size(), id.size(), id.begin());
  return id;
}

std::shared_ptr<GatePage> AttachGate(const GateId& server, const GateId& self,
                                     const std::string& selfKey, std::string* error,
                                     bool* unreachable) {
  if (unreachable) *unreachable = false;
  if (selfKey.size() > kMaxKeyBytes) {
    *error = "the engine key is too long";
    return nullptr;
  }
  Fd sock(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
  if (sock.get() < 0) {
    *error = Errno("socket");
    return nullptr;
  }
  SetHandshakeTimeout(sock.get(), kPeerTimeout);
  sockaddr_un addr;
  const socklen_t len = GateAddress(server, &addr);
  if (Uninterrupted(kPeerTimeout, [&] {
        return connect(sock.get(), reinterpret_cast<sockaddr*>(&addr), len);
      }) != 0) {
    // A full backlog or a stopped server times out instead.
    if (unreachable) *unreachable = errno == ECONNREFUSED;
    *error = Errno("connect (is the peer in another network namespace?)");
    return nullptr;
  }
  Hello hello;
  hello.peer = self;
  hello.hostPid = InInitialPidNamespace() ? static_cast<int32_t>(getpid()) : 0;
  hello.keyBytes = static_cast<uint32_t>(selfKey.size());
  std::vector<char> message(sizeof(hello) + selfKey.size());
  std::memcpy(message.data(), &hello, sizeof(hello));
  std::memcpy(message.data() + sizeof(hello), selfKey.data(), selfKey.size());
  if (Uninterrupted(kPeerTimeout, [&] {
        return send(sock.get(), message.data(), message.size(), MSG_NOSIGNAL);
      }) != static_cast<ssize_t>(message.size())) {
    *error = Errno("send");
    return nullptr;
  }
  Fd gateFd(ReceiveGate(sock.get()));
  if (gateFd.get() < 0) {
    *error = "the peer handed out no gate";
    return nullptr;
  }
  std::shared_ptr<GatePage> page = MapGate(gateFd.get());
  if (!page || page->magic != GatePage::kMagic || page->version != GatePage::kVersion) {
    *error = "the peer's gate cannot be used";
    return nullptr;
  }
  return page;
}

}  // namespace xgmi
}  // namespace io
}  // namespace mori
