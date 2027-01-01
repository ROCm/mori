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
#include "umbp/standalone/ipc.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

namespace mori::umbp::standalone {
namespace {

bool StartsWith(const std::string& value, const char* prefix) {
  return value.rfind(prefix, 0) == 0;
}

void SetError(std::string* error, const std::string& message) {
  if (error) *error = message;
}

std::string ErrnoMessage(const std::string& op) { return op + ": " + std::strerror(errno); }

bool FillSockaddr(const std::string& path, sockaddr_un* addr, socklen_t* addr_len,
                  std::string* error) {
  if (!addr || !addr_len) return false;
  if (path.empty()) {
    SetError(error, "empty UDS path");
    return false;
  }
  if (path.size() >= sizeof(addr->sun_path)) {
    SetError(error, "UDS path too long: " + path);
    return false;
  }
  std::memset(addr, 0, sizeof(*addr));
  addr->sun_family = AF_UNIX;
  std::strncpy(addr->sun_path, path.c_str(), sizeof(addr->sun_path) - 1);
  *addr_len = static_cast<socklen_t>(sizeof(sa_family_t) + path.size() + 1);
  return true;
}

bool SendAll(int fd, const void* data, size_t len, std::string* error) {
  const char* pos = static_cast<const char*>(data);
  size_t left = len;
  while (left > 0) {
    ssize_t n = send(fd, pos, left, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      SetError(error, ErrnoMessage("send"));
      return false;
    }
    pos += n;
    left -= static_cast<size_t>(n);
  }
  return true;
}

bool RecvAll(int fd, void* data, size_t len, std::string* error) {
  char* pos = static_cast<char*>(data);
  size_t left = len;
  while (left > 0) {
    ssize_t n = recv(fd, pos, left, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      SetError(error, ErrnoMessage("recv"));
      return false;
    }
    pos += n;
    left -= static_cast<size_t>(n);
  }
  return true;
}

bool SetSocketTimeouts(int fd, int timeout_ms, std::string* error) {
  if (timeout_ms <= 0) return true;
  timeval tv;
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) {
    SetError(error, ErrnoMessage("setsockopt(SO_SNDTIMEO)"));
    return false;
  }
  if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) {
    SetError(error, ErrnoMessage("setsockopt(SO_RCVTIMEO)"));
    return false;
  }
  return true;
}

int ConnectUds(const std::string& socket_path, int timeout_ms, std::string* error) {
  int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (sock < 0) {
    SetError(error, ErrnoMessage("socket"));
    return -1;
  }
  sockaddr_un addr;
  socklen_t addr_len = 0;
  if (!SetSocketTimeouts(sock, timeout_ms, error) ||
      !FillSockaddr(socket_path, &addr, &addr_len, error)) {
    close(sock);
    return -1;
  }
  if (connect(sock, reinterpret_cast<sockaddr*>(&addr), addr_len) != 0) {
    SetError(error, ErrnoMessage("connect(" + socket_path + ")"));
    close(sock);
    return -1;
  }
  return sock;
}

// Waits for the server to answer, for as long as `give_up` allows; without one, the
// socket's own timeout decides.
bool AwaitAnswer(int sock, const GiveUp& give_up, std::string* error) {
  pollfd answer{sock, POLLIN, 0};
  while (give_up && poll(&answer, 1, 200) <= 0) {  // a signal ends a poll, not the wait
    if (!give_up()) continue;
    SetError(error, "gave up waiting for the server");
    return false;
  }
  return true;
}

}  // namespace

std::string UnixPathFromGrpcAddress(const std::string& address) {
  if (StartsWith(address, "unix://")) return address.substr(7);
  if (StartsWith(address, "unix:")) return address.substr(5);
  return address;
}

std::string DeriveFdSocketPath(const std::string& grpc_address) {
  std::string path = UnixPathFromGrpcAddress(grpc_address);
  const std::string suffix = ".grpc.sock";
  if (path.size() >= suffix.size() &&
      path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
    path.replace(path.size() - suffix.size(), suffix.size(), ".fd.sock");
  } else {
    path += ".fd.sock";
  }
  return path;
}

std::string DefaultStandaloneAddress() {
  const char* node = std::getenv("UMBP_NODE_ID");
  std::string node_id = (node && node[0] != '\0') ? node : "node0";
  return "unix:///run/umbp/standalone/" + node_id + ".grpc.sock";
}

bool EnsureParentDirectory(const std::string& path, std::string* error) {
  size_t slash = path.rfind('/');
  if (slash == std::string::npos || slash == 0) return true;

  std::string parent = path.substr(0, slash);
  size_t pos = 1;
  while (pos <= parent.size()) {
    size_t next = parent.find('/', pos);
    std::string part = parent.substr(0, next == std::string::npos ? parent.size() : next);
    if (!part.empty() && mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) {
      SetError(error, ErrnoMessage("mkdir(" + part + ")"));
      return false;
    }
    if (next == std::string::npos) break;
    pos = next + 1;
  }
  return true;
}

// A version-2 message on the wire: the version-1 layout followed by the GPU extension.
struct FdRegistrationGpuWire {
  FdRegistrationMessage message;
  FdRegistrationGpu gpu;
};
static_assert(sizeof(FdRegistrationGpuWire) ==
                  sizeof(FdRegistrationMessage) + sizeof(FdRegistrationGpu),
              "unpadded wire layout");

int SendFdRegistration(const std::string& socket_path, int fd, const std::string& client_id,
                       uintptr_t worker_base, size_t size, int timeout_ms, std::string* error,
                       const FdRegistrationGpu* gpu, const GiveUp& give_up) {
  if (client_id.empty() || client_id.size() >= kClientIdBytes) {
    SetError(error, "client_id is empty or too long");
    return -1;
  }

  const int sock = ConnectUds(socket_path, timeout_ms, error);
  if (sock < 0) return -1;

  FdRegistrationGpuWire wire;
  FdRegistrationMessage& msg = wire.message;
  std::strncpy(msg.client_id, client_id.c_str(), sizeof(msg.client_id) - 1);
  msg.worker_base = static_cast<uint64_t>(worker_base);
  msg.size = static_cast<uint64_t>(size);
  if (gpu) {
    msg.version = kFdRegistrationGpuDmabufVersion;
    wire.gpu = *gpu;
  }
  const size_t wire_size = gpu ? sizeof(wire) : sizeof(msg);

  msghdr hdr;
  std::memset(&hdr, 0, sizeof(hdr));
  iovec iov;
  iov.iov_base = &wire;
  iov.iov_len = wire_size;
  hdr.msg_iov = &iov;
  hdr.msg_iovlen = 1;

  char control[CMSG_SPACE(sizeof(int))];
  std::memset(control, 0, sizeof(control));
  hdr.msg_control = control;
  hdr.msg_controllen = sizeof(control);
  cmsghdr* cmsg = CMSG_FIRSTHDR(&hdr);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));

  while (true) {
    ssize_t sent = sendmsg(sock, &hdr, MSG_NOSIGNAL);
    if (sent < 0 && errno == EINTR) continue;
    if (sent != static_cast<ssize_t>(wire_size)) {
      SetError(error, sent < 0 ? ErrnoMessage("sendmsg") : "short sendmsg");
      close(sock);
      return -1;
    }
    break;
  }

  int32_t status = -1;
  if (!AwaitAnswer(sock, give_up, error) || !RecvStatus(sock, &status, error)) status = -1;
  close(sock);
  return status;
}

int RecvFdRegistration(int socket_fd, FdRegistrationMessage* message, std::string* error,
                       FdRegistrationGpu* gpu) {
  if (!message) return -1;
  FdRegistrationGpuWire wire;
  msghdr hdr;
  std::memset(&hdr, 0, sizeof(hdr));
  iovec iov;
  iov.iov_base = &wire;
  iov.iov_len = sizeof(wire);
  hdr.msg_iov = &iov;
  hdr.msg_iovlen = 1;

  char control[CMSG_SPACE(sizeof(int))];
  std::memset(control, 0, sizeof(control));
  hdr.msg_control = control;
  hdr.msg_controllen = sizeof(control);

  ssize_t received = 0;
  while (true) {
    received = recvmsg(socket_fd, &hdr, 0);
    if (received < 0 && errno == EINTR) continue;
    break;
  }
  auto close_delivered_fd = [&]() {
    cmsghdr* delivered = CMSG_FIRSTHDR(&hdr);
    if (delivered && delivered->cmsg_level == SOL_SOCKET && delivered->cmsg_type == SCM_RIGHTS) {
      int delivered_fd = -1;
      std::memcpy(&delivered_fd, CMSG_DATA(delivered), sizeof(int));
      if (delivered_fd >= 0) close(delivered_fd);
    }
  };
  const uint32_t version = wire.message.version;
  const size_t expected =
      version == kFdRegistrationGpuDmabufVersion ? sizeof(wire) : sizeof(wire.message);
  if (received != static_cast<ssize_t>(expected) || (hdr.msg_flags & (MSG_TRUNC | MSG_CTRUNC))) {
    close_delivered_fd();
    SetError(error, received < 0 ? ErrnoMessage("recvmsg") : "malformed fd registration message");
    return -1;
  }
  *message = wire.message;

  cmsghdr* cmsg = CMSG_FIRSTHDR(&hdr);
  if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
    close_delivered_fd();
    SetError(error, "fd registration message missing SCM_RIGHTS fd");
    return -1;
  }
  int received_fd = -1;
  std::memcpy(&received_fd, CMSG_DATA(cmsg), sizeof(int));
  const bool gpu_dmabuf = version == kFdRegistrationGpuDmabufVersion;
  if (message->magic != kFdRegistrationMagic ||
      (version != kFdRegistrationVersion && !gpu_dmabuf) || (gpu_dmabuf && !gpu) ||
      message->client_id[kClientIdBytes - 1] != '\0' || message->size == 0) {
    close(received_fd);
    SetError(error, "invalid fd registration payload");
    return -1;
  }
  if (gpu) *gpu = gpu_dmabuf ? wire.gpu : FdRegistrationGpu{};
  return received_fd;
}

DeathNotice::DeathNotice(int fd) : fd_(fd) {
  void* shared = mmap(nullptr, sizeof(pthread_mutex_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (shared != MAP_FAILED) mutex_ = static_cast<pthread_mutex_t*>(shared);
}

std::unique_ptr<DeathNotice> DeathNotice::Create() {
  const int fd = memfd_create("umbp-death-notice", MFD_CLOEXEC);
  if (fd < 0) return nullptr;
  if (ftruncate(fd, sizeof(pthread_mutex_t)) != 0) {
    close(fd);
    return nullptr;
  }
  auto notice = Open(fd);
  if (!notice) return nullptr;
  pthread_mutexattr_t attributes;
  pthread_mutexattr_init(&attributes);
  pthread_mutexattr_setpshared(&attributes, PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_setrobust(&attributes, PTHREAD_MUTEX_ROBUST);
  pthread_mutex_init(notice->mutex_, &attributes);
  pthread_mutexattr_destroy(&attributes);
  // A thread of its own, since the one that locks a mutex has to unlock it.
  std::promise<void> locked;
  const auto held = locked.get_future();
  notice->holder_ = std::thread([&notice = *notice, locked = std::move(locked)]() mutable {
    pthread_mutex_lock(notice.mutex_);
    locked.set_value();
    notice.released_.get_future().wait();
    pthread_mutex_unlock(notice.mutex_);
  });
  held.wait();
  return notice;
}

std::unique_ptr<DeathNotice> DeathNotice::Open(int fd) {
  std::unique_ptr<DeathNotice> notice(new DeathNotice(fd));
  return notice->mutex_ != nullptr ? std::move(notice) : nullptr;
}

DeathNotice::~DeathNotice() {
  if (holder_.joinable()) {
    released_.set_value();
    holder_.join();
  }
  if (mutex_ != nullptr) munmap(mutex_, sizeof(pthread_mutex_t));
  close(fd_);
}

bool DeathNotice::Given() {
  const int status = pthread_mutex_trylock(mutex_);
  if (status == EBUSY) return false;
  // Taken over from the dead, and left free for everyone else to find. Not as it
  // is: glibc's trylock never unlocks a mutex that has become unrecoverable.
  if (status == EOWNERDEAD) pthread_mutex_consistent(mutex_);
  pthread_mutex_unlock(mutex_);
  return true;
}

int OpenLifeline(const std::string& socket_path, const std::string& client_id, int timeout_ms,
                 int* death_notice, std::string* error, const GiveUp& give_up) {
  if (client_id.empty() || client_id.size() >= kClientIdBytes) {
    SetError(error, "client_id is empty or too long");
    return -1;
  }
  const int sock = ConnectUds(socket_path, timeout_ms, error);
  if (sock < 0) return -1;
  FdRegistrationMessage msg;
  msg.magic = kLifelineMagic;
  std::strncpy(msg.client_id, client_id.c_str(), sizeof(msg.client_id) - 1);
  int32_t status = -1;
  const bool answered = SendAll(sock, &msg, sizeof(msg), error) &&
                        AwaitAnswer(sock, give_up, error) &&
                        RecvStatus(sock, &status, error, death_notice);
  if (!answered || status != 0) {
    if (answered) SetError(error, "server refused the lifeline");
    close(sock);
    return -1;
  }
  return sock;
}

bool RecvLifeline(int socket_fd, std::string* client_id, std::string* error) {
  FdRegistrationMessage msg;
  if (!RecvAll(socket_fd, &msg, sizeof(msg), error)) return false;
  if (msg.magic != kLifelineMagic || msg.version != kFdRegistrationVersion ||
      msg.client_id[kClientIdBytes - 1] != '\0' || msg.client_id[0] == '\0') {
    SetError(error, "invalid lifeline payload");
    return false;
  }
  *client_id = msg.client_id;
  return true;
}

bool SendStatus(int socket_fd, int32_t status, std::string* error, int fd) {
  if (fd < 0) return SendAll(socket_fd, &status, sizeof(status), error);
  iovec part{&status, sizeof(status)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr message{};
  message.msg_iov = &part;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  cmsghdr* rights = CMSG_FIRSTHDR(&message);
  rights->cmsg_level = SOL_SOCKET;
  rights->cmsg_type = SCM_RIGHTS;
  rights->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(rights), &fd, sizeof(int));
  ssize_t sent;
  do {
    sent = sendmsg(socket_fd, &message, MSG_NOSIGNAL);
  } while (sent < 0 && errno == EINTR);
  if (sent == static_cast<ssize_t>(sizeof(status))) return true;
  SetError(error, ErrnoMessage("sendmsg"));
  return false;
}

bool RecvStatus(int socket_fd, int32_t* status, std::string* error, int* fd) {
  if (!status) return false;
  if (!fd) return RecvAll(socket_fd, status, sizeof(*status), error);
  *fd = -1;
  iovec part{status, sizeof(*status)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr message{};
  message.msg_iov = &part;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  ssize_t received;
  do {
    received = recvmsg(socket_fd, &message, MSG_CMSG_CLOEXEC);
  } while (received < 0 && errno == EINTR);
  const cmsghdr* rights = CMSG_FIRSTHDR(&message);
  if (received > 0 && rights != nullptr && rights->cmsg_type == SCM_RIGHTS)
    std::memcpy(fd, CMSG_DATA(rights), sizeof(int));
  if (received == static_cast<ssize_t>(sizeof(*status))) return true;
  SetError(error, ErrnoMessage("recvmsg"));
  return false;
}

}  // namespace mori::umbp::standalone
