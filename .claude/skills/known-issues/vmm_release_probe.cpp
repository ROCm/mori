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
// vmm_release_probe: how the HIP runtime handles the fds of shared VMM memory, and when released
// VMM memory is free again.
//
// An owner process exports VMM chunks as POSIX fds and a peer process imports and maps them, as
// the mori-shmem VMM heap does. It reports:
//   import  whether the peer may close the received fd before hipMemSetAccess
//   fds     fds the peer still holds per imported chunk after closing the received ones
//   leak    memory lost when the owner closes the exported fd before or after hipMemRelease
//   free    when hipMemGetInfo shows released memory again (not the kernel 5.15 delay, which
//           needs more processes)
//
// Build: hipcc -O2 vmm_release_probe.cpp -o vmm_release_probe
// Run:   ./vmm_release_probe [owner=0] [peer=1] [chunks=16] [chunk_MiB=64] [rounds=5]
//        MEM_TYPE=pinned selects device memory instead of the uncached type mori-shmem uses.
#include <dirent.h>
#include <hip/hip_runtime.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char* gWho = "owner";
#define CK(x)                                                                               \
  do {                                                                                      \
    hipError_t e_ = (x);                                                                    \
    if (e_ != hipSuccess) {                                                                 \
      fprintf(stderr, "%s: line %d %s -> %s\n", gWho, __LINE__, #x, hipGetErrorString(e_)); \
      _exit(2);                                                                             \
    }                                                                                       \
  } while (0)

using Clock = std::chrono::steady_clock;
static const size_t MiB = 1ull << 20;
static const double kWaitMs = 2000;

static size_t FreeBytes() {
  size_t f, t;
  CK(hipMemGetInfo(&f, &t));
  return f;
}

static void Die(const char* why) {
  fprintf(stderr, "%s: %s\n", gWho, why);
  _exit(3);
}

static int OpenFds() {
  int n = 0;
  DIR* d = opendir("/proc/self/fd");
  if (!d) Die("cannot open /proc/self/fd");
  while (readdir(d)) ++n;
  closedir(d);
  return n - 3;  // ".", ".." and the DIR itself
}

// Waits until free memory is back within half a chunk of `base`; returns the wait in ms, -1 if not.
static double WaitFreed(size_t base, size_t chunk) {
  auto t0 = Clock::now();
  for (;;) {
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (FreeBytes() + chunk / 2 >= base) return ms;
    if (ms > kWaitMs) return -1;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

static long LostMiB(size_t base) { return ((long)base - (long)FreeBytes()) / (long)MiB; }

static void SendFd(int sock, int fd) {
  char byte = 0, ctrl[CMSG_SPACE(sizeof(int))] = {};
  iovec iov{&byte, 1};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = ctrl;
  msg.msg_controllen = sizeof(ctrl);
  cmsghdr* c = CMSG_FIRSTHDR(&msg);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &fd, sizeof(int));
  if (sendmsg(sock, &msg, MSG_NOSIGNAL) != 1) Die("the peer process is gone");
}

static int RecvFd(int sock) {
  char byte, ctrl[CMSG_SPACE(sizeof(int))] = {};
  iovec iov{&byte, 1};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = ctrl;
  msg.msg_controllen = sizeof(ctrl);
  if (recvmsg(sock, &msg, 0) != 1) Die("the owner process is gone");
  cmsghdr* c = CMSG_FIRSTHDR(&msg);
  if (!c || c->cmsg_type != SCM_RIGHTS || (msg.msg_flags & MSG_CTRUNC))
    Die("no fd received: this process is at its open-file limit (ulimit -n)");
  int fd;
  memcpy(&fd, CMSG_DATA(c), sizeof(int));
  return fd;
}

static void Signal(int sock, char b = 1) {
  if (send(sock, &b, 1, MSG_NOSIGNAL) != 1) Die("the other process is gone");
}
static char Wait(int sock) {
  char b;
  if (read(sock, &b, 1) != 1) Die("the other process is gone");
  return b;
}

static hipMemAllocationProp Prop(int dev) {
  hipMemAllocationProp p{};
  // hipMemAllocationTypeUncached, which some HIP headers lack; mori-shmem's default heap type.
  p.type = getenv("MEM_TYPE") && !strcmp(getenv("MEM_TYPE"), "pinned")
               ? hipMemAllocationTypePinned
               : static_cast<hipMemAllocationType>(0x40000000);
  p.location.type = hipMemLocationTypeDevice;
  p.location.id = dev;
  p.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
  return p;
}

static hipError_t MapRw(void* va, size_t size, hipMemGenericAllocationHandle_t h, int dev) {
  CK(hipMemMap(va, size, 0, h, 0));
  hipMemAccessDesc d{};
  d.location.type = hipMemLocationTypeDevice;
  d.location.id = dev;
  d.flags = hipMemAccessFlagsProtReadWrite;
  return hipMemSetAccess(va, size, &d, 1);
}

static void Owner(int sock, int dev, int peerDev, int n, size_t chunk, int rounds, pid_t peer) {
  CK(hipSetDevice(dev));
  int ver = 0;
  CK(hipRuntimeGetVersion(&ver));
  printf("HIP runtime %d; %d chunks of %zu MiB, %d rounds; owner GPU %d, peer GPU %d\n", ver, n,
         chunk / MiB, rounds, dev, peerDev);
  fflush(stdout);
  {  // the first memset and copy allocate runtime state that stays
    void* p;
    unsigned char b;
    CK(hipMalloc(&p, chunk));
    CK(hipMemset(p, 0, chunk));
    CK(hipMemcpy(&b, p, 1, hipMemcpyDeviceToHost));
    CK(hipFree(p));
  }
  hipMemAllocationProp prop = Prop(dev);
  const size_t bytes = n * chunk;
  void* va;
  CK(hipMemAddressReserve(&va, bytes, chunk, nullptr, 0));
  std::vector<hipMemGenericAllocationHandle_t> h(n);
  std::vector<int> fd(n);
  auto create = [&] {
    for (int i = 0; i < n; ++i) {
      CK(hipMemCreate(&h[i], chunk, &prop, 0));
      CK(hipMemExportToShareableHandle(&fd[i], h[i], hipMemHandleTypePosixFileDescriptor, 0));
      CK(MapRw((char*)va + i * chunk, chunk, h[i], dev));
    }
    CK(hipMemset(va, 1, bytes));
    CK(hipDeviceSynchronize());
  };

  // Chunks shared with the peer, released by both; the exported fds are closed after release.
  // Memory not back in time is looked for under the owner's, then the peer's, VA reservation;
  // one such round decides it, so the rounds stop there.
  double worst = 0, heldMs = 0;
  int held = 0;  // 1: until the owner's VA was freed, 2: until the peer's, 3: beyond both
  bool stop = false;
  for (int r = 0; r < rounds && !stop; ++r) {
    size_t base = FreeBytes();
    create();
    for (int i = 0; i < n; ++i) SendFd(sock, fd[i]);
    Signal(sock);  // the peer imports, maps, reads and releases
    Wait(sock);
    for (int i = 0; i < n; ++i) {
      CK(hipMemUnmap((char*)va + i * chunk, chunk));
      CK(hipMemRelease(h[i]));
      close(fd[i]);
    }
    double ms = WaitFreed(base, chunk);
    if (ms >= 0) {
      if (ms > worst) worst = ms;
    } else {
      CK(hipMemAddressFree(va, bytes));
      CK(hipMemAddressReserve(&va, bytes, chunk, nullptr, 0));
      held = 1;
      heldMs = WaitFreed(base, chunk);
      if (heldMs < 0) {
        Signal(sock, 'V');  // the peer frees and reserves its VA again
        Wait(sock);
        heldMs = WaitFreed(base, chunk);
        held = heldMs < 0 ? 3 : 2;
      }
      stop = true;
    }
    Signal(sock, stop || r == rounds - 1 ? 'X' : 'N');  // 'X': the peer exits
  }
  int st = 0;
  waitpid(peer, &st, 0);

  // Local chunks: the exported fd closed after, then before, hipMemRelease. The VA reservation is
  // freed before measuring, so that memory a runtime holds until then does not count as lost.
  long lost[2];
  for (int before = 0; before < 2; ++before) {
    size_t base = FreeBytes();
    create();
    for (int i = 0; i < n; ++i) {
      if (before) close(fd[i]);
      CK(hipMemUnmap((char*)va + i * chunk, chunk));
      CK(hipMemRelease(h[i]));
      if (!before) close(fd[i]);
    }
    CK(hipMemAddressFree(va, bytes));
    WaitFreed(base, chunk);
    lost[before] = LostMiB(base);
    CK(hipMemAddressReserve(&va, bytes, chunk, nullptr, 0));
  }
  CK(hipMemAddressFree(va, bytes));

  printf("leak:   exported fd closed after hipMemRelease: %ld of %zu MiB lost\n", lost[0],
         bytes / MiB);
  printf("leak:   exported fd closed before hipMemRelease: %ld of %zu MiB lost%s\n", lost[1],
         bytes / MiB, lost[1] >= (long)(chunk / MiB) ? "  <-- LEAK" : "");
  if (held == 3)
    printf(
        "free:   released memory not back within %.0f ms, even with both VA reservations freed\n",
        kWaitMs);
  else if (held)
    printf(
        "free:   released memory not back within %.0f ms; back %.1f ms after the %s VA reservation "
        "it was mapped in was freed  <-- HELD\n",
        kWaitMs, heldMs, held == 1 ? "owner's" : "peer's");
  else
    printf("free:   released memory back within %.1f ms (worst of %d rounds)%s\n", worst, rounds,
           worst >= 1 ? "  <-- LATE" : "");
  if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) exit(1);
}

static void Peer(int sock, int dev, int ownerDev, int n, size_t chunk, int rounds) {
  CK(hipSetDevice(dev));
  CK(hipFree(nullptr));
  const size_t bytes = n * chunk;
  void* va;
  CK(hipMemAddressReserve(&va, bytes, chunk, nullptr, 0));
  std::vector<hipMemGenericAllocationHandle_t> h(n);
  std::vector<int> fd(n);
  for (int r = 0; r < rounds; ++r) {
    for (int i = 0; i < n; ++i) fd[i] = RecvFd(sock);
    Wait(sock);
    if (r == 0) {  // import a copy of the first fd and close it before mapping
      int copy = dup(fd[0]);
      hipMemGenericAllocationHandle_t t;
      CK(hipMemImportFromShareableHandle(&t, (void*)(uintptr_t)copy,
                                         hipMemHandleTypePosixFileDescriptor));
      close(copy);
      hipError_t e = MapRw(va, chunk, t, dev);
      printf(
          "import: received fd closed before hipMemSetAccess: %s\n",
          e == hipSuccess ? "works" : (std::string(hipGetErrorString(e)) + "  <-- FAILS").c_str());
      CK(hipMemUnmap(va, chunk));
      CK(hipMemRelease(t));
    }
    int f0 = OpenFds() - n;  // without the received fds
    for (int i = 0; i < n; ++i) {
      CK(hipMemImportFromShareableHandle(&h[i], (void*)(uintptr_t)fd[i],
                                         hipMemHandleTypePosixFileDescriptor));
      CK(MapRw((char*)va + i * chunk, chunk, h[i], dev));
      close(fd[i]);
    }
    int f1 = OpenFds();
    unsigned char v = 0;
    CK(hipMemcpy(&v, (char*)va + bytes - 1, 1, hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      CK(hipMemUnmap((char*)va + i * chunk, chunk));
      CK(hipMemRelease(h[i]));
    }
    if (r == 0)
      printf(
          "fds:    peer holds %.2f fds per imported chunk after closing the received ones%s, %d "
          "after release; data %s\n",
          (double)(f1 - f0) / n, f1 > f0 ? "  <-- KEPT" : "", OpenFds() - f0,
          v == 1 ? "ok" : "WRONG");
    fflush(stdout);
    Signal(sock);
    char c;
    while ((c = Wait(sock)) == 'V') {
      CK(hipMemAddressFree(va, bytes));
      CK(hipMemAddressReserve(&va, bytes, chunk, nullptr, 0));
      Signal(sock);
    }
    if (c == 'X') break;
  }
  CK(hipMemAddressFree(va, bytes));
}

int main(int argc, char** argv) {
  if (argc == 8 && !strcmp(argv[1], "--peer")) {  // started by the owner below
    gWho = "peer";
    Peer(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoll(argv[6]), atoi(argv[7]));
    return 0;
  }
  int owner = argc > 1 ? atoi(argv[1]) : 0, peer = argc > 2 ? atoi(argv[2]) : 1;
  int n = argc > 3 ? atoi(argv[3]) : 16;
  size_t chunk = (argc > 4 ? atoll(argv[4]) : 64) * MiB;
  int rounds = argc > 5 ? atoi(argv[5]) : 5;
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 3;
  pid_t pid = fork();
  if (pid == 0) {
    close(sv[0]);
    std::string a[6] = {std::to_string(sv[1]), std::to_string(peer),  std::to_string(owner),
                        std::to_string(n),     std::to_string(chunk), std::to_string(rounds)};
    execl("/proc/self/exe", argv[0], "--peer", a[0].c_str(), a[1].c_str(), a[2].c_str(),
          a[3].c_str(), a[4].c_str(), a[5].c_str(), (char*)nullptr);
    Die("cannot start the peer process");
  }
  close(sv[1]);
  Owner(sv[0], owner, peer, n, chunk, rounds, pid);
  return 0;
}
