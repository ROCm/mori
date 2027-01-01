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

#include <pthread.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>

namespace mori::umbp::standalone {

constexpr uint32_t kFdRegistrationMagic = 0x554d4250;  // "UMBP"
constexpr uint32_t kFdRegistrationVersion = 1;         // a host shm fd
// A GPU buffer's dma-buf (a HIP GEM allocator buffer, which has no IPC handle): the
// message is followed by an FdRegistrationGpu.
constexpr uint32_t kFdRegistrationGpuDmabufVersion = 2;
constexpr size_t kClientIdBytes = 64;

struct FdRegistrationMessage {
  uint32_t magic = kFdRegistrationMagic;
  uint32_t version = kFdRegistrationVersion;
  char client_id[kClientIdBytes] = {};
  uint64_t worker_base = 0;
  uint64_t size = 0;  // for a dma-buf, the whole buffer's
};

struct FdRegistrationGpu {
  int32_t device_id = -1;
  uint32_t reserved = 0;
  uint64_t alloc_base = 0;  // the buffer's base in the worker
};

std::string UnixPathFromGrpcAddress(const std::string& address);
std::string DeriveFdSocketPath(const std::string& grpc_address);
std::string DefaultStandaloneAddress();

bool EnsureParentDirectory(const std::string& path, std::string* error = nullptr);

// The server answers a client's message once it is done with those before it. While the
// client waits, this is asked five times a second, and true ends the wait. `timeout_ms` is
// a limit besides; 0 is none.
using GiveUp = std::function<bool()>;

// With gpu, sends a version-2 (GPU dma-buf) registration.
int SendFdRegistration(const std::string& socket_path, int fd, const std::string& client_id,
                       uintptr_t worker_base, size_t size, int timeout_ms, std::string* error,
                       const FdRegistrationGpu* gpu = nullptr, const GiveUp& give_up = {});
// Accepts both versions; a version-2 message needs gpu, which receives its extension.
int RecvFdRegistration(int socket_fd, FdRegistrationMessage* message, std::string* error,
                       FdRegistrationGpu* gpu = nullptr);

// A client's lifeline: a connection to the fd socket it holds open for as
// long as it lives. The server releases the client's memory when it closes,
// which the kernel does however the client exits. Same message as an fd
// registration, with this magic and no fd.
constexpr uint32_t kLifelineMagic = 0x554d424c;  // "UMBL"

// Tells a client that its server's process was killed, the moment it is. The
// connection does not: the kernel takes the server's memory apart before it closes
// the sockets, 20 s for each TB of 4 KiB pages, and until then a call gets neither
// an answer nor an error. This is a robust mutex in memory the two share. A thread
// of the server holds it, and the kernel marks it as the first thing when that
// thread is gone.
class DeathNotice {
 public:
  // The server's, held until this is destroyed. Null where that is not possible.
  static std::unique_ptr<DeathNotice> Create();
  // A client's, from the fd the server sent, which this takes over.
  static std::unique_ptr<DeathNotice> Open(int fd);
  ~DeathNotice();
  DeathNotice(const DeathNotice&) = delete;
  DeathNotice& operator=(const DeathNotice&) = delete;

  int fd() const { return fd_; }
  // Whether nobody holds it any more.
  bool Given();

 private:
  explicit DeathNotice(int fd);

  int fd_;
  pthread_mutex_t* mutex_ = nullptr;
  std::promise<void> released_;
  std::thread holder_;
};

// The connected socket, to keep open; -1 if the server refused it. `death_notice`
// gets the fd of the server's, or -1 if it has none.
int OpenLifeline(const std::string& socket_path, const std::string& client_id, int timeout_ms,
                 int* death_notice, std::string* error, const GiveUp& give_up = {});
bool RecvLifeline(int socket_fd, std::string* client_id, std::string* error);

// With `fd`, passes that along.
bool SendStatus(int socket_fd, int32_t status, std::string* error = nullptr, int fd = -1);
bool RecvStatus(int socket_fd, int32_t* status, std::string* error = nullptr, int* fd = nullptr);

}  // namespace mori::umbp::standalone
