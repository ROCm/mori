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
#include <fcntl.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "pool_rules_test_utils.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/standalone/ipc.h"
#include "umbp/standalone/standalone_server.h"
#include "umbp/standalone/writer_first_mutex.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

extern char** environ;

namespace mori::umbp {
namespace {

using test::ClassNumber;

// This test binary again, running only `test`, with `env` added to the
// environment. For the side of a test that needs a process of its own.
pid_t SpawnSelf(const std::string& test, const std::vector<std::string>& env) {
  std::vector<std::string> vars = env;
  for (char** var = environ; *var != nullptr; ++var) vars.emplace_back(*var);
  std::vector<char*> envp;
  for (auto& var : vars) envp.push_back(var.data());
  envp.push_back(nullptr);
  std::string exe = "/proc/self/exe", filter = "--gtest_filter=" + test,
              disabled = "--gtest_also_run_disabled_tests";
  char* argv[] = {exe.data(), filter.data(), disabled.data(), nullptr};
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
  pid_t pid = -1;
  if (posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv, envp.data()) != 0) pid = -1;
  posix_spawn_file_actions_destroy(&actions);
  return pid;
}

// The servers here leave their lock files in /tmp.
class LockFileCleanup : public ::testing::Environment {
  void TearDown() override {
    const std::string mine = "_" + std::to_string(getpid()) + ".";
    for (const auto& file : std::filesystem::directory_iterator("/tmp"))
      if (file.path().string().find(mine) != std::string::npos &&
          file.path().extension() == ".lock")
        std::filesystem::remove(file.path());
  }
};
const auto* const kLockFileCleanup = ::testing::AddGlobalTestEnvironment(new LockFileCleanup);

// How many host buffers a process maps.
int HostBufferMappings(const std::string& process = "self") {
  std::ifstream maps("/proc/" + process + "/maps");
  int count = 0;
  for (std::string line; std::getline(maps, line);)
    count += line.find("memfd:umbp_host_buffer") != std::string::npos;
  return count;
}

bool AwaitHostBufferMappings(int count, const std::string& process = "self") {
  for (int i = 0; i < 500; ++i) {
    if (HostBufferMappings(process) == count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// A server in another process, for GPU tests: HIP will not open an IPC handle
// in the process that exported it.
class ServerProcess {
 public:
  explicit ServerProcess(const std::string& address)
      : pid_(SpawnSelf("StandaloneShmIpcTest.DISABLED_ServeUntilTerminated",
                       {"UMBP_TEST_SERVE_ADDRESS=" + address})) {}
  ~ServerProcess() {
    if (pid_ <= 0) return;
    kill(pid_, SIGTERM);
    waitpid(pid_, nullptr, 0);
  }
  bool started() const { return pid_ > 0; }

 private:
  pid_t pid_;
};

// The process ServerProcess starts.
TEST(StandaloneShmIpcTest, DISABLED_ServeUntilTerminated) {
  const char* address = std::getenv("UMBP_TEST_SERVE_ADDRESS");
  if (address == nullptr) GTEST_SKIP() << "started by ServerProcess only";
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  sigset_t term;
  sigemptyset(&term);
  sigaddset(&term, SIGTERM);
  // Before the server starts threads, which inherit the mask.
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &term, nullptr), 0);
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 64 << 20;
  cfg.ssd.enabled = false;
  standalone::StandaloneServer server(cfg, address);
  ASSERT_TRUE(server.Start());
  int signal = 0;
  sigwait(&term, &signal);
  server.Shutdown();
}

TEST(StandaloneShmIpcTest, AnonymousShmRegistryLookupMapsSameMemory) {
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;

  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  EXPECT_EQ(handle.actual_backing, HostBufferBacking::kAnonymousShm);

  auto allocation =
      HostMemAllocator::LookupShmAllocation(reinterpret_cast<uintptr_t>(handle.ptr), 128);
  ASSERT_TRUE(allocation.has_value());
  EXPECT_EQ(allocation->base, handle.ptr);
  EXPECT_GE(allocation->mapped_size, handle.mapped_size);
  ASSERT_GE(allocation->fd, 0);

  int dup_fd = dup(allocation->fd);
  ASSERT_GE(dup_fd, 0);
  void* mirror =
      mmap(nullptr, allocation->mapped_size, PROT_READ | PROT_WRITE, MAP_SHARED, dup_fd, 0);
  close(dup_fd);
  ASSERT_NE(mirror, MAP_FAILED);

  static_cast<unsigned char*>(handle.ptr)[17] = 0x5a;
  EXPECT_EQ(static_cast<unsigned char*>(mirror)[17], 0x5a);
  munmap(mirror, allocation->mapped_size);

  allocator.Free(handle);
  EXPECT_FALSE(handle.valid());
  EXPECT_FALSE(
      HostMemAllocator::LookupShmAllocation(reinterpret_cast<uintptr_t>(allocation->base), 128)
          .has_value());
}

TEST(StandaloneShmIpcTest, ActiveAnonymousShmFreeIsDeferredUntilRelease) {
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;

  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  static_cast<unsigned char*>(handle.ptr)[9] = 0x33;

  auto held = HostMemAllocator::AcquireShmAllocation(reinterpret_cast<uintptr_t>(handle.ptr), 4096);
  ASSERT_TRUE(held.has_value());
  int dup_fd = dup(held->fd);
  ASSERT_GE(dup_fd, 0);
  uintptr_t base = reinterpret_cast<uintptr_t>(held->base);

  allocator.Free(handle);
  EXPECT_FALSE(handle.valid());
  EXPECT_FALSE(HostMemAllocator::LookupShmAllocation(base, 16).has_value());

  HostMemAllocator::ReleaseShmAllocation(base);
  void* mirror = mmap(nullptr, held->mapped_size, PROT_READ | PROT_WRITE, MAP_SHARED, dup_fd, 0);
  close(dup_fd);
  ASSERT_NE(mirror, MAP_FAILED);
  EXPECT_EQ(static_cast<unsigned char*>(mirror)[9], 0x33);
  munmap(mirror, held->mapped_size);
}

bool FillSockaddr(const std::string& path, sockaddr_un* addr, socklen_t* addr_len) {
  if (path.size() >= sizeof(addr->sun_path)) return false;
  std::memset(addr, 0, sizeof(*addr));
  addr->sun_family = AF_UNIX;
  std::strncpy(addr->sun_path, path.c_str(), sizeof(addr->sun_path) - 1);
  *addr_len = static_cast<socklen_t>(sizeof(sa_family_t) + path.size() + 1);
  return true;
}

TEST(StandaloneShmIpcTest, RawUdsFdRegistrationTransfersFd) {
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  static_cast<unsigned char*>(handle.ptr)[3] = 0x7b;

  auto allocation =
      HostMemAllocator::LookupShmAllocation(reinterpret_cast<uintptr_t>(handle.ptr), 4096);
  ASSERT_TRUE(allocation.has_value());

  std::string path = "/tmp/umbp_standalone_ipc_test_" + std::to_string(getpid()) + ".sock";
  unlink(path.c_str());

  int listen_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(listen_fd, 0);
  sockaddr_un addr;
  socklen_t addr_len = 0;
  ASSERT_TRUE(FillSockaddr(path, &addr, &addr_len));
  ASSERT_EQ(bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), addr_len), 0)
      << std::strerror(errno);
  ASSERT_EQ(listen(listen_fd, 1), 0) << std::strerror(errno);

  std::atomic<bool> receiver_ok{false};
  std::thread receiver([&]() {
    int accepted = accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
    if (accepted < 0) return;
    standalone::FdRegistrationMessage msg;
    std::string error;
    int received_fd = standalone::RecvFdRegistration(accepted, &msg, &error);
    if (received_fd >= 0 && std::string(msg.client_id) == "client-a" &&
        msg.worker_base == reinterpret_cast<uintptr_t>(handle.ptr) && msg.size >= 4096) {
      void* mirror = mmap(nullptr, static_cast<size_t>(msg.size), PROT_READ | PROT_WRITE,
                          MAP_SHARED, received_fd, 0);
      close(received_fd);
      if (mirror != MAP_FAILED) {
        receiver_ok.store(static_cast<unsigned char*>(mirror)[3] == 0x7b);
        munmap(mirror, static_cast<size_t>(msg.size));
      }
      standalone::SendStatus(accepted, 0);
    } else {
      if (received_fd >= 0) close(received_fd);
      standalone::SendStatus(accepted, -1);
    }
    close(accepted);
  });

  std::string error;
  int status = standalone::SendFdRegistration(path, allocation->fd, "client-a",
                                              reinterpret_cast<uintptr_t>(handle.ptr),
                                              allocation->mapped_size, 1000, &error);
  EXPECT_EQ(status, 0) << error;
  receiver.join();
  close(listen_fd);
  unlink(path.c_str());
  allocator.Free(handle);

  EXPECT_TRUE(receiver_ok.load());
}

TEST(StandaloneShmIpcTest, GpuRegistrationRejectsSsdBackedServer) {
  const std::string suffix = std::to_string(getpid());
  const std::string address = "unix:///tmp/umbp_standalone_gpu_reject_" + suffix + ".sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  const std::string ssd_path = "/tmp/umbp_standalone_gpu_reject_ssd_" + suffix;
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
  std::filesystem::remove_all(ssd_path);

  UMBPConfig config;
  config.dram.capacity_bytes = 1 << 20;
  config.ssd.enabled = true;
  config.ssd.storage_dir = ssd_path;
  config.ssd.capacity_bytes = 4 << 20;
  config.ssd.segment_size_bytes = 1 << 20;
  // Serving SSD is now a MEDIUM, not the ssd.enabled flag: a server can carry
  // SSD sizing and still serve DRAM, and GPU IPC is fine on DRAM.  Name the
  // medium, or this asserts against a server that has no reason to refuse.
  config = WithEmbeddedDefaults(config);
  config.distributed->medium = UMBPMedium::SSD;
  standalone::StandaloneServer server(config, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  auto channel = grpc::CreateChannel(address, grpc::InsecureChannelCredentials());
  auto stub = ::umbp::UMBPStandalone::NewStub(channel);
  grpc::ClientContext context;
  ::umbp::RegisterMemoryRequest request;
  request.set_kind(::umbp::MEMORY_KIND_GPU_IPC);
  request.set_client_id("gpu-client");
  request.set_worker_base(0x1000);
  request.set_size(4096);
  ::umbp::BoolResponse response;
  const grpc::Status status = stub->RegisterMemory(&context, request, &response);
  ASSERT_TRUE(status.ok());
  EXPECT_FALSE(response.ok());
  EXPECT_NE(response.error().find("SSD"), std::string::npos);

  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
  std::filesystem::remove_all(ssd_path);
}

class ScopedStandaloneServer {
 public:
  explicit ScopedStandaloneServer(const std::string& name, size_t capacity = 1 << 20)
      : config_(MakeConfig(name, capacity)),
        server_(config_, config_.standalone_process->address) {}

  bool Start() {
    if (!server_.Start()) return false;
    thread_ = std::thread([this] { server_.Run(); });
    return true;
  }

  ~ScopedStandaloneServer() {
    server_.Shutdown();
    if (thread_.joinable()) thread_.join();
    // Shutdown can retain resources while L1 copies are pending.
    unlink(standalone::UnixPathFromGrpcAddress(server_.address()).c_str());
    unlink(standalone::DeriveFdSocketPath(server_.address()).c_str());
  }

  auto Connect() const { return CreateUMBPClient(config_); }

  auto NewStub() const {
    return ::umbp::UMBPStandalone::NewStub(
        grpc::CreateChannel(server_.address(), grpc::InsecureChannelCredentials()));
  }

 private:
  static UMBPConfig MakeConfig(const std::string& name, size_t capacity) {
    UMBPConfig config;
    config.dram.capacity_bytes = capacity;
    config.ssd.enabled = false;
    auto& process = config.standalone_process.emplace();
    process.address =
        "unix:///tmp/umbp_standalone_" + name + "_" + std::to_string(getpid()) + ".grpc.sock";
    process.startup_timeout_ms = 5000;
    return config;
  }

  UMBPConfig config_;
  standalone::StandaloneServer server_;
  std::thread thread_;
};

// The next allocation of a freed buffer's size comes back at its address.
// Registering it must map the new memory, not keep serving the freed one.
TEST(StandaloneShmIpcTest, GpuRegistrationOfAReallocatedBufferMapsTheNewMemory) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  const std::string address =
      "unix:///tmp/umbp_standalone_gpu_realloc_" + std::to_string(getpid()) + ".grpc.sock";
  ServerProcess server(address);
  ASSERT_TRUE(server.started());
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  auto client = CreateUMBPClient(cfg);

  constexpr size_t kBytes = 64 << 20;  // HIP's pool serves smaller sizes, reusing no address
  constexpr size_t kChunk = 4096;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  void* first = nullptr;
  ASSERT_EQ(hipMalloc(&first, kBytes), hipSuccess);
  ASSERT_EQ(hipMemset(first, 0xa1, kBytes), hipSuccess);
  const auto base = reinterpret_cast<uintptr_t>(first);
  ASSERT_TRUE(client->RegisterMemory(base, kBytes, mori::io::MemoryLocationType::GPU, 0));
  ASSERT_EQ(hipFree(first), hipSuccess);
  void* second = nullptr;
  ASSERT_EQ(hipMalloc(&second, kBytes), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> owned(second, hipFree);
  if (second != first) GTEST_SKIP() << "the allocator did not hand the address out again";
  auto* bytes = static_cast<unsigned char*>(second);
  ASSERT_EQ(hipMemset(bytes, 0xb2, kChunk), hipSuccess);
  ASSERT_EQ(hipMemset(bytes + kChunk, 0, kChunk), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  ASSERT_TRUE(client->RegisterMemory(base, kBytes, mori::io::MemoryLocationType::GPU, 0));

  ASSERT_TRUE(client->Put("realloc", base, kChunk));
  ASSERT_TRUE(client->Get("realloc", base + kChunk, kChunk));
  std::vector<unsigned char> read(kChunk);
  ASSERT_EQ(hipMemcpy(read.data(), bytes + kChunk, kChunk, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(read, std::vector<unsigned char>(kChunk, 0xb2));
  client->Close();
}

// The address of a freed buffer can be that of a smaller one by the time the server
// restarts. That must not keep the worker from registering what it still has.
TEST(StandaloneShmIpcTest, WorkerAttachesAfterAFreedGpuBufferWasHandedOutAgainInPart) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  const std::string address =
      "unix:///tmp/umbp_standalone_gpu_part_" + std::to_string(getpid()) + ".grpc.sock";
  auto server = std::make_unique<ServerProcess>(address);
  ASSERT_TRUE(server->started());
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  auto client = CreateUMBPClient(cfg);

  constexpr size_t kBytes = 64 << 20;
  constexpr auto kGpu = mori::io::MemoryLocationType::GPU;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  void *kept = nullptr, *freed = nullptr, *part = nullptr;
  ASSERT_EQ(hipMalloc(&kept, kBytes), hipSuccess);
  ASSERT_EQ(hipMalloc(&freed, 2 * kBytes), hipSuccess);
  const auto base = reinterpret_cast<uintptr_t>(kept);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(freed), 2 * kBytes, kGpu, 0));
  ASSERT_TRUE(client->RegisterMemory(base, kBytes, kGpu, 0));
  ASSERT_TRUE(client->Put("before", base, 4096));
  ASSERT_EQ(hipFree(freed), hipSuccess);
  ASSERT_EQ(hipMalloc(&part, kBytes), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> owned(kept, hipFree), owned_part(part, hipFree);
  if (part != freed) GTEST_SKIP() << "the allocator did not hand the address out again";

  server.reset();
  server = std::make_unique<ServerProcess>(address);
  bool stored = false;
  for (int i = 0; i < 3000 && !(stored = client->Put("after", base, 4096)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_TRUE(stored);
  client->Close();
}

TEST(StandaloneShmIpcTest, WorkerRegistrationUsesNonZeroOffsetsAndCanReregister) {
  ScopedStandaloneServer server("e2e");
  ASSERT_TRUE(server.Start());

  auto client = server.Connect();
  ASSERT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);
  // The server's backend is a DistributedClient with no master -- there is no
  // Local backend any more, and an embedded deployment is not a separate mode.
  EXPECT_EQ(client->GetBackendMode(), UMBPDeploymentMode::Distributed);
  EXPECT_TRUE(client->SupportsRangedIO());

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);

  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));

  for (int i = 0; i < 16; ++i) bytes[32 + i] = static_cast<unsigned char>(i + 1);
  ASSERT_TRUE(client->Put("offset-key", reinterpret_cast<uintptr_t>(bytes + 32), 16));
  std::memset(bytes + 96, 0, 16);
  ASSERT_TRUE(client->Get("offset-key", reinterpret_cast<uintptr_t>(bytes + 96), 16));
  for (int i = 0; i < 16; ++i) EXPECT_EQ(bytes[96 + i], static_cast<unsigned char>(i + 1));

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));
  for (int i = 0; i < 8; ++i) bytes[128 + i] = static_cast<unsigned char>(0xa0 + i);
  ASSERT_TRUE(client->Put("reregister-key", reinterpret_cast<uintptr_t>(bytes + 128), 8));
  std::memset(bytes + 192, 0, 8);
  ASSERT_TRUE(client->Get("reregister-key", reinterpret_cast<uintptr_t>(bytes + 192), 8));
  for (int i = 0; i < 8; ++i) EXPECT_EQ(bytes[192 + i], static_cast<unsigned char>(0xa0 + i));

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  client->Close();
  allocator.Free(handle);
}

// Whether this process still maps a host buffer at `base`.
bool MapsHostBufferAt(uintptr_t base) {
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);)
    if (line.find("memfd:umbp_host_buffer") != std::string::npos &&
        std::stoull(line.substr(0, line.find('-')), nullptr, 16) == base)
      return true;
  return false;
}

// A worker hands its shm over again to a restarted server, and keeps no extra
// hold on the allocation for having done so.
TEST(StandaloneShmIpcTest, WorkerHandsItsShmOverAgainAfterTheServerRestarts) {
  const std::string address =
      "unix:///tmp/umbp_standalone_restart_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  auto server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  ASSERT_TRUE(server->Start());
  std::thread run([s = server.get()] { s->Run(); });
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(base, handle.mapped_size));
  // One the application frees while it is registered, which must not keep the
  // other from being registered again.
  HostBufferHandle freed = allocator.Alloc(4096, opts);
  const auto freed_base = reinterpret_cast<uintptr_t>(freed.ptr);
  ASSERT_TRUE(client->RegisterMemory(freed_base, freed.mapped_size));
  allocator.Free(freed);
  ASSERT_TRUE(MapsHostBufferAt(freed_base));

  // Leaves a key handle of this server with the client.
  std::memset(bytes, 0x11, 16);
  ASSERT_TRUE(client->Put("key", base, 16));
  const auto ranged_get = [&](const std::string& key) -> bool {
    return client->BatchGetRanges({key}, {{base + 16}}, {{16}}, {{0}}).front();
  };
  ASSERT_TRUE(ranged_get("key"));

  server->Shutdown();
  run.join();
  server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  ASSERT_TRUE(server->Start());
  run = std::thread([s = server.get()] { s->Run(); });
  std::memset(bytes, 0x5a, 16);
  bool stored = false;  // the first calls can find the channel still reconnecting
  for (int i = 0; i < 500 && !(stored = client->Put("after", base, 16)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ASSERT_TRUE(stored);
  EXPECT_FALSE(MapsHostBufferAt(freed_base));
  ASSERT_TRUE(client->Get("after", base + 16, 16));
  EXPECT_EQ(std::memcmp(bytes, bytes + 16, 16), 0);
  // The new server numbers its handles from the start again.
  EXPECT_TRUE(ranged_get("after"));
  EXPECT_FALSE(ranged_get("key"));
  EXPECT_EQ(std::memcmp(bytes, bytes + 16, 16), 0);

  client->Close();
  ASSERT_TRUE(MapsHostBufferAt(base));
  allocator.Free(handle);
  EXPECT_FALSE(MapsHostBufferAt(base));  // no registration holds it any more
  server->Shutdown();
  run.join();
}

int ConnectTo(const std::string& path) {
  const int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_un addr;
  socklen_t addr_len = 0;
  if (FillSockaddr(path, &addr, &addr_len) &&
      connect(sock, reinterpret_cast<sockaddr*>(&addr), addr_len) == 0)
    return sock;
  close(sock);
  return -1;
}

// A restarted server sees to one worker after the other. A worker that asks again, instead
// of waiting for its turn, only makes that longer. Here two connections that say nothing
// hold the server up, 1.5 s each time.
TEST(StandaloneShmIpcTest, WorkerWaitsForItsTurnAtARestartedServer) {
  const std::string address =
      "unix:///tmp/umbp_standalone_turn_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  cfg.standalone_process->startup_timeout_ms = 1000;
  setenv("UMBP_STANDALONE_FD_HANDSHAKE_TIMEOUT_MS", "1500", 1);
  auto server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  ASSERT_TRUE(server->Start());
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(base, handle.mapped_size));

  server->Shutdown();
  std::atomic<bool> stop{false};
  std::vector<std::thread> silent;
  for (int i = 0; i < 2; ++i) {
    silent.emplace_back([&] {
      while (!stop) {
        const int sock = ConnectTo(standalone::DeriveFdSocketPath(address));
        char end;
        if (sock < 0 || recv(sock, &end, 1, 0) < 0)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (sock >= 0) close(sock);
      }
    });
  }
  server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  EXPECT_TRUE(server->Start());
  bool stored = false;
  for (int i = 0; i < 1000 && !(stored = client->Put("key", base, 16)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_TRUE(stored);
  stop = true;
  for (auto& thread : silent) thread.join();
  unsetenv("UMBP_STANDALONE_FD_HANDSHAKE_TIMEOUT_MS");
  client->Close();
  server->Shutdown();
  allocator.Free(handle);
}

// A worker that gives up while a busy server has not come to its memory yet knows nothing of
// a registration that is made afterwards.
TEST(StandaloneShmIpcTest, AServerKeepsNoMemoryOfAWorkerThatGaveUpOnIt) {
  const std::string address =
      "unix:///tmp/umbp_standalone_gave_up_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  setenv("UMBP_STANDALONE_FD_HANDSHAKE_TIMEOUT_MS", "1500", 1);
  standalone::StandaloneServer server(cfg, address);
  ASSERT_TRUE(server.Start());
  const std::string path = standalone::DeriveFdSocketPath(address);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  auto allocation = HostMemAllocator::AcquireShmAllocation(base, handle.mapped_size);
  ASSERT_TRUE(allocation.has_value());
  const int before = HostBufferMappings();
  std::string error;
  const auto send = [&](const standalone::GiveUp& give_up) {
    return standalone::SendFdRegistration(path, allocation->fd, "worker", base, handle.mapped_size,
                                          /*timeout_ms=*/0, &error, nullptr, give_up);
  };
  const int silent = ConnectTo(path);  // keeps the server busy for a while
  ASSERT_GE(silent, 0);
  EXPECT_NE(send([] { return true; }), 0);
  // Served after both.
  const int last = ConnectTo(path);
  char end;
  EXPECT_LE(recv(last, &end, 1, 0), 0);
  EXPECT_EQ(HostBufferMappings(), before);
  EXPECT_EQ(send([] { return false; }), 0) << error;
  EXPECT_EQ(HostBufferMappings(), before + 1);
  close(silent);
  close(last);
  server.Shutdown();
  HostMemAllocator::ReleaseShmAllocation(base);
  allocator.Free(handle);
  unsetenv("UMBP_STANDALONE_FD_HANDSHAKE_TIMEOUT_MS");
}

int ListenAt(const std::string& path) {
  const int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_un addr;
  socklen_t addr_len = 0;
  unlink(path.c_str());
  if (FillSockaddr(path, &addr, &addr_len) &&
      bind(sock, reinterpret_cast<sockaddr*>(&addr), addr_len) == 0 && listen(sock, 1) == 0)
    return sock;
  close(sock);
  return -1;
}

// A server that is up again but hangs before it takes anything over keeps the client's own
// thread, which has the time. The application is not to wait along with it.
TEST(StandaloneShmIpcTest, RegistrationsAndClearEndWhileARestartedServerHangs) {
  class HungServer final : public ::umbp::UMBPStandalone::Service {
    grpc::Status Ping(grpc::ServerContext*, const ::umbp::Empty*,
                      ::umbp::PingResponse* response) override {
      response->set_ready(true);
      return grpc::Status::OK;
    }
    grpc::Status DeregisterMemory(grpc::ServerContext* context,
                                  const ::umbp::DeregisterMemoryRequest*, ::umbp::Empty*) override {
      while (!context->IsCancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return grpc::Status::CANCELLED;
    }
  };
  const std::string address =
      "unix:///tmp/umbp_standalone_hung_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  cfg.standalone_process->startup_timeout_ms = 500;
  auto server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  ASSERT_TRUE(server->Start());
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle handle = allocator.Alloc(4096, opts), more = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(base, handle.mapped_size));
  server->Shutdown();
  server.reset();

  HungServer service;
  grpc::ServerBuilder builder;
  builder.AddListeningPort(address, grpc::InsecureServerCredentials());
  builder.RegisterService(&service);
  auto hung = builder.BuildAndStart();
  const int listener = ListenAt(standalone::DeriveFdSocketPath(address));
  ASSERT_GE(listener, 0);
  const int waiting = accept(listener, nullptr, nullptr);  // the client's thread, from here on
  auto registered = std::async(std::launch::async, [&] {
    return client->RegisterMemory(reinterpret_cast<uintptr_t>(more.ptr), more.mapped_size);
  });
  auto cleared = std::async(std::launch::async, [&] { return client->Clear(); });
  const auto soon = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  EXPECT_EQ(cleared.wait_until(soon), std::future_status::ready);
  EXPECT_EQ(registered.wait_until(soon), std::future_status::ready);
  // What is not registered any more can be freed, so the client's thread must have let go of it.
  auto forgotten = std::async(std::launch::async, [&] { client->DeregisterMemory(base); });
  EXPECT_EQ(forgotten.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  close(waiting);
  close(listener);
  hung->Shutdown();
  hung.reset();
  EXPECT_FALSE(cleared.get());
  EXPECT_FALSE(registered.get());
  forgotten.get();

  // The next server gets what is registered from then on.
  server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  EXPECT_TRUE(server->Start());
  EXPECT_FALSE(client->Put("key", base, 16));
  const auto store = [&] {
    try {
      return client->RegisterMemory(base, handle.mapped_size) && client->Put("key", base, 16);
    } catch (const std::runtime_error&) {
      return false;  // the client has not reached the server again
    }
  };
  bool stored = false;
  for (int i = 0; i < 1000 && !(stored = store()); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_TRUE(stored);
  client->Close();
  server->Shutdown();
  allocator.Free(handle);
  allocator.Free(more);
}

// A signal, such as that of Ctrl-C, does not turn this wait into one without an end.
TEST(StandaloneShmIpcTest, WaitForTheServersAnswerOutlastsASignalAndStillEnds) {
  const std::string path = "/tmp/umbp_standalone_silent_" + std::to_string(getpid()) + ".sock";
  const int listener = ListenAt(path);
  ASSERT_GE(listener, 0);
  struct sigaction handler{}, before{};
  handler.sa_handler = [](int) {};
  ASSERT_EQ(sigaction(SIGUSR1, &handler, &before), 0);
  std::atomic<bool> give_up{false};
  std::promise<pthread_t> waiting;
  auto lifeline = std::async(std::launch::async, [&] {
    waiting.set_value(pthread_self());
    int death_notice = -1;
    std::string error;
    return standalone::OpenLifeline(path, "client", /*timeout_ms=*/0, &death_notice, &error,
                                    [&] { return give_up.load(); });
  });
  const pthread_t thread = waiting.get_future().get();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  pthread_kill(thread, SIGUSR1);
  EXPECT_EQ(lifeline.wait_for(std::chrono::milliseconds(300)), std::future_status::timeout);
  give_up = true;
  EXPECT_EQ(lifeline.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  close(listener);
  EXPECT_LT(lifeline.get(), 0);
  sigaction(SIGUSR1, &before, nullptr);
  unlink(path.c_str());
}

// Close() gives up on a server that does not answer, and lets go of the buffers it had.
TEST(StandaloneShmIpcTest, CloseLetsGoOfTheBuffersOfAFrozenServer) {
  const std::string address =
      "unix:///tmp/umbp_standalone_frozen_" + std::to_string(getpid()) + ".grpc.sock";
  const pid_t server = SpawnSelf("StandaloneShmIpcTest.DISABLED_ServeUntilTerminated",
                                 {"UMBP_TEST_SERVE_ADDRESS=" + address});
  ASSERT_GT(server, 0);
  UMBPConfig cfg;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  CreateUMBPClient(cfg)->Close();  // it has started
  cfg.standalone_process->startup_timeout_ms = 1000;
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  EXPECT_TRUE(client->RegisterMemory(base, handle.mapped_size));
  kill(server, SIGSTOP);
  waitpid(server, nullptr, WUNTRACED);
  client->Close();
  allocator.Free(handle);
  EXPECT_FALSE(MapsHostBufferAt(base));
  kill(server, SIGKILL);
  waitpid(server, nullptr, 0);
}

// Or it stands still while a client that goes on takes its memory back.
TEST(StandaloneShmIpcTest, AServerThatMissedADeregistrationLetsGoOfTheMemoryLater) {
  const std::string address =
      "unix:///tmp/umbp_standalone_missed_" + std::to_string(getpid()) + ".grpc.sock";
  const pid_t server = SpawnSelf("StandaloneShmIpcTest.DISABLED_ServeUntilTerminated",
                                 {"UMBP_TEST_SERVE_ADDRESS=" + address});
  ASSERT_GT(server, 0);
  const std::string process = std::to_string(server);
  UMBPConfig cfg;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  CreateUMBPClient(cfg)->Close();  // it has started
  cfg.standalone_process->startup_timeout_ms = 1000;
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  HostBufferHandle before = allocator.Alloc(4096, opts), after = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(after.ptr);
  const int of_its_own = HostBufferMappings(process);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(before.ptr), before.mapped_size));
  EXPECT_EQ(HostBufferMappings(process), of_its_own + 1);
  kill(server, SIGSTOP);
  waitpid(server, nullptr, WUNTRACED);
  client->DeregisterMemory(reinterpret_cast<uintptr_t>(before.ptr));
  kill(server, SIGCONT);
  bool registered = false;
  for (int i = 0; i < 10 && !registered; ++i) {
    try {
      registered = client->RegisterMemory(base, after.mapped_size);
    } catch (const std::runtime_error&) {  // it took the server longer than a second
    }
  }
  ASSERT_TRUE(registered);
  EXPECT_TRUE(AwaitHostBufferMappings(of_its_own + 1, process));
  EXPECT_TRUE(client->Put("key", base, 16));
  client->Close();
  allocator.Free(before);
  allocator.Free(after);
  kill(server, SIGKILL);
  waitpid(server, nullptr, 0);
}

// A server that an engine starts outlives it, and shuts down what it holds open if it
// crashes.
TEST(StandaloneShmIpcTest, AutoStartedServerInheritsNoSocketOfTheEngine) {
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  struct stat info;
  ASSERT_EQ(fstat(sockets[0], &info), 0);
  char dir[] = "/tmp/umbp_standalone_auto_XXXXXX";
  ASSERT_NE(mkdtemp(dir), nullptr);
  const std::string script = std::string(dir) + "/server", list = std::string(dir) + "/fds";
  std::ofstream(script) << "#!/bin/sh\nls -l /proc/$$/fd > " << list << "\n";
  ASSERT_EQ(chmod(script.c_str(), 0700), 0);
  setenv("UMBP_STANDALONE_BIN", script.c_str(), 1);
  UMBPConfig cfg;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = "unix://" + std::string(dir) + "/grpc.sock";
  cfg.standalone_process->auto_start = true;
  cfg.standalone_process->startup_timeout_ms = 1000;
  EXPECT_THROW(CreateUMBPClient(cfg), std::runtime_error);  // the script serves nobody
  std::string open;
  for (int i = 0; i < 1000 && open.find("0 -> ") == std::string::npos; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::ifstream in(list);
    open.assign(std::istreambuf_iterator<char>(in), {});
  }
  EXPECT_NE(open.find("0 -> "), std::string::npos) << open;
  EXPECT_EQ(open.find("socket:[" + std::to_string(info.st_ino) + "]"), std::string::npos) << open;
  unsetenv("UMBP_STANDALONE_BIN");
  std::filesystem::remove_all(dir);
  close(sockets[0]);
  close(sockets[1]);
}

TEST(StandaloneShmIpcTest, WorkerRegistrationResolvesAcrossMultipleRegions) {
  ScopedStandaloneServer server("multiregion");
  ASSERT_TRUE(server.Start());

  auto client = server.Connect();
  ASSERT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);

  // Two distinct, non-contiguous host shm regions from one client, mirroring a
  // hybrid HiCache worker registering several host KV pools per rank.
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle region_a = allocator.Alloc(4096, opts);
  HostBufferHandle region_b = allocator.Alloc(8192, opts);
  ASSERT_TRUE(region_a.valid());
  ASSERT_TRUE(region_b.valid());
  auto* bytes_a = static_cast<unsigned char*>(region_a.ptr);
  auto* bytes_b = static_cast<unsigned char*>(region_b.ptr);

  ASSERT_TRUE(
      client->RegisterMemory(reinterpret_cast<uintptr_t>(region_a.ptr), region_a.mapped_size));
  // Registering region B must NOT drop region A (the single-region bug).
  ASSERT_TRUE(
      client->RegisterMemory(reinterpret_cast<uintptr_t>(region_b.ptr), region_b.mapped_size));

  // Put/Get resolve correctly in region A.
  for (int i = 0; i < 16; ++i) bytes_a[32 + i] = static_cast<unsigned char>(i + 1);
  ASSERT_TRUE(client->Put("key-a", reinterpret_cast<uintptr_t>(bytes_a + 32), 16));
  std::memset(bytes_a + 96, 0, 16);
  ASSERT_TRUE(client->Get("key-a", reinterpret_cast<uintptr_t>(bytes_a + 96), 16));
  for (int i = 0; i < 16; ++i) EXPECT_EQ(bytes_a[96 + i], static_cast<unsigned char>(i + 1));

  // Put/Get resolve correctly in region B.
  for (int i = 0; i < 24; ++i) bytes_b[64 + i] = static_cast<unsigned char>(0x40 + i);
  ASSERT_TRUE(client->Put("key-b", reinterpret_cast<uintptr_t>(bytes_b + 64), 24));
  std::memset(bytes_b + 4096, 0, 24);
  ASSERT_TRUE(client->Get("key-b", reinterpret_cast<uintptr_t>(bytes_b + 4096), 24));
  for (int i = 0; i < 24; ++i) EXPECT_EQ(bytes_b[4096 + i], static_cast<unsigned char>(0x40 + i));

  // A batch spanning both regions resolves per-element via region_bases.
  for (int i = 0; i < 8; ++i) bytes_a[200 + i] = static_cast<unsigned char>(0xa0 + i);
  for (int i = 0; i < 8; ++i) bytes_b[200 + i] = static_cast<unsigned char>(0xb0 + i);
  std::vector<std::string> keys{"batch-a", "batch-b"};
  std::vector<uintptr_t> srcs{reinterpret_cast<uintptr_t>(bytes_a + 200),
                              reinterpret_cast<uintptr_t>(bytes_b + 200)};
  std::vector<size_t> sizes{8, 8};
  std::vector<bool> put_ok = client->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(put_ok.size(), 2u);
  EXPECT_TRUE(put_ok[0]);
  EXPECT_TRUE(put_ok[1]);
  std::memset(bytes_a + 300, 0, 8);
  std::memset(bytes_b + 300, 0, 8);
  std::vector<uintptr_t> dsts{reinterpret_cast<uintptr_t>(bytes_a + 300),
                              reinterpret_cast<uintptr_t>(bytes_b + 300)};
  std::vector<bool> get_ok = client->BatchGet(keys, dsts, sizes);
  ASSERT_EQ(get_ok.size(), 2u);
  EXPECT_TRUE(get_ok[0]);
  EXPECT_TRUE(get_ok[1]);
  for (int i = 0; i < 8; ++i) EXPECT_EQ(bytes_a[300 + i], static_cast<unsigned char>(0xa0 + i));
  for (int i = 0; i < 8; ++i) EXPECT_EQ(bytes_b[300 + i], static_cast<unsigned char>(0xb0 + i));

  // One object can be assembled from, and read back into, ranges belonging to
  // different registered regions.
  for (int i = 0; i < 8; ++i) bytes_a[400 + i] = static_cast<unsigned char>(0xc0 + i);
  for (int i = 0; i < 8; ++i) bytes_b[400 + i] = static_cast<unsigned char>(0xd0 + i);
  auto range_put = client->BatchPutRanges(
      {"range-key"}, {16},
      {{reinterpret_cast<uintptr_t>(bytes_b + 400), reinterpret_cast<uintptr_t>(bytes_a + 400)}},
      {{8, 8}}, {{8, 0}});
  ASSERT_EQ(range_put, std::vector<bool>({true}));
  EXPECT_TRUE(client->Exists("range-key"));

  std::memset(bytes_a + 500, 0, 8);
  std::memset(bytes_b + 500, 0, 8);
  auto range_get = client->BatchGetRanges(
      {"range-key"},
      {{reinterpret_cast<uintptr_t>(bytes_a + 500), reinterpret_cast<uintptr_t>(bytes_b + 500)}},
      {{8, 8}}, {{8, 0}});
  ASSERT_EQ(range_get, std::vector<bool>({true}));
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(bytes_a[500 + i], static_cast<unsigned char>(0xd0 + i));
    EXPECT_EQ(bytes_b[500 + i], static_cast<unsigned char>(0xc0 + i));
  }

  // Malformed flattened range arrays are rejected before address resolution.
  auto raw_stub = server.NewStub();
  grpc::ClientContext malformed_context;
  ::umbp::BatchRangeDataRequest malformed_request;
  malformed_request.add_keys("malformed");
  malformed_request.add_range_counts(1);
  malformed_request.add_shm_offsets(0);
  // region_bases is deliberately missing.
  malformed_request.add_sizes(8);
  malformed_request.add_object_offsets(0);
  malformed_request.add_object_sizes(8);
  ::umbp::BatchBoolResponse malformed_response;
  ASSERT_TRUE(
      raw_stub->BatchPutRanges(&malformed_context, malformed_request, &malformed_response).ok());
  ASSERT_EQ(malformed_response.ok_size(), 1);
  EXPECT_FALSE(malformed_response.ok(0));

  // A pointer outside every registered region fails cleanly (no crash, no hit).
  HostBufferHandle unregistered = allocator.Alloc(4096, opts);
  ASSERT_TRUE(unregistered.valid());
  EXPECT_FALSE(client->Put("key-oob", reinterpret_cast<uintptr_t>(unregistered.ptr), 16));
  EXPECT_FALSE(client->Get("key-oob", reinterpret_cast<uintptr_t>(unregistered.ptr), 16));

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(region_a.ptr));
  client->Close();
  allocator.Free(region_a);
  allocator.Free(region_b);
  allocator.Free(unregistered);
}

TEST(StandaloneShmIpcTest, DeregistrationCannotUnmapAnInFlightDataOperation) {
  constexpr size_t kValueSize = 32ULL << 20;
  const std::string suffix = std::to_string(getpid());
  const std::string address =
      "unix:///tmp/umbp_standalone_deregister_race_" + suffix + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig config;
  config.dram.capacity_bytes = 2 * kValueSize;
  config.ssd.enabled = false;
  standalone::StandaloneServer server(config, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  HostMemAllocator allocator;
  HostBufferOptions options;
  options.backing = HostBufferBacking::kAnonymousShm;
  options.prefault = false;
  HostBufferHandle handle = allocator.Alloc(2 * kValueSize, options);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  std::memset(bytes, 0x5a, kValueSize);
  std::memset(bytes + kValueSize, 0, kValueSize);

  auto allocation = HostMemAllocator::LookupShmAllocation(reinterpret_cast<uintptr_t>(handle.ptr),
                                                          handle.mapped_size);
  ASSERT_TRUE(allocation.has_value());
  constexpr char kClientId[] = "deregister-race-client";
  std::string registration_error;
  ASSERT_EQ(standalone::SendFdRegistration(fd_path, allocation->fd, kClientId,
                                           reinterpret_cast<uintptr_t>(handle.ptr),
                                           allocation->mapped_size, 5000, &registration_error),
            0)
      << registration_error;

  auto channel = grpc::CreateChannel(address, grpc::InsecureChannelCredentials());
  auto stub = ::umbp::UMBPStandalone::NewStub(channel);
  {
    grpc::ClientContext context;
    ::umbp::RegisterMemoryRequest request;
    request.set_kind(::umbp::MEMORY_KIND_HOST_SHM);
    request.set_client_id(kClientId);
    request.set_worker_base(reinterpret_cast<uintptr_t>(handle.ptr));
    request.set_size(allocation->mapped_size);
    ::umbp::BoolResponse response;
    const grpc::Status status = stub->RegisterMemory(&context, request, &response);
    ASSERT_TRUE(status.ok());
    ASSERT_TRUE(response.ok()) << response.error();
  }

  {
    grpc::ClientContext context;
    ::umbp::PutRequest request;
    request.set_key("large-value");
    request.set_client_id(kClientId);
    request.set_region_base(reinterpret_cast<uintptr_t>(handle.ptr));
    request.set_shm_offset(0);
    request.set_size(kValueSize);
    ::umbp::BoolResponse response;
    const grpc::Status status = stub->Put(&context, request, &response);
    ASSERT_TRUE(status.ok());
    ASSERT_TRUE(response.ok()) << response.error();
  }

  std::atomic<bool> get_started{false};
  grpc::Status get_status;
  ::umbp::BoolResponse get_response;
  std::thread getter([&]() {
    grpc::ClientContext context;
    ::umbp::GetRequest request;
    request.set_key("large-value");
    request.set_client_id(kClientId);
    request.set_region_base(reinterpret_cast<uintptr_t>(handle.ptr));
    request.set_shm_offset(kValueSize);
    request.set_size(kValueSize);
    get_started.store(true, std::memory_order_release);
    get_status = stub->Get(&context, request, &get_response);
  });

  while (!get_started.load(std::memory_order_acquire)) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  grpc::Status deregister_status;
  {
    grpc::ClientContext context;
    ::umbp::DeregisterMemoryRequest request;
    request.set_client_id(kClientId);
    ::umbp::Empty response;
    deregister_status = stub->DeregisterMemory(&context, request, &response);
  }
  getter.join();

  ASSERT_TRUE(deregister_status.ok());
  ASSERT_TRUE(get_status.ok());
  if (get_response.ok()) {
    EXPECT_EQ(std::memcmp(bytes, bytes + kValueSize, kValueSize), 0);
  }

  // Once deregistration returns, new operations must fail resolution rather
  // than reaching a stale server-side mapping.
  {
    grpc::ClientContext context;
    ::umbp::GetRequest request;
    request.set_key("large-value");
    request.set_client_id(kClientId);
    request.set_region_base(reinterpret_cast<uintptr_t>(handle.ptr));
    request.set_shm_offset(kValueSize);
    request.set_size(kValueSize);
    ::umbp::BoolResponse response;
    const grpc::Status status = stub->Get(&context, request, &response);
    EXPECT_TRUE(status.ok());
    EXPECT_FALSE(response.ok());
  }

  allocator.Free(handle);
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

TEST(StandaloneShmIpcTest, FlushDoesNotWaitForAnInFlightRead) {
  constexpr size_t kValueSize = 256ULL << 20;
  const std::string address =
      "unix:///tmp/umbp_standalone_flush_read_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig config;
  config.dram.capacity_bytes = 2 * kValueSize;
  config.ssd.enabled = false;
  UMBPStandaloneProcessConfig standalone_config;
  standalone_config.address = address;
  standalone_config.startup_timeout_ms = 5000;
  config.standalone_process = standalone_config;

  standalone::StandaloneServer server(config, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  HostMemAllocator allocator;
  HostBufferOptions options;
  options.backing = HostBufferBacking::kAnonymousShm;
  options.prefault = false;
  HostBufferHandle handle = allocator.Alloc(2 * kValueSize, options);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  std::memset(bytes, 0x5a, kValueSize);

  auto reader = CreateUMBPClient(config);
  auto flusher = CreateUMBPClient(config);
  ASSERT_TRUE(reader->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));
  ASSERT_TRUE(reader->Put("large-value", reinterpret_cast<uintptr_t>(bytes), kValueSize));

  using Clock = std::chrono::steady_clock;
  std::atomic<bool> get_sent{false};
  Clock::time_point get_start, get_end;
  bool get_ok = false;
  std::thread getter([&]() {
    get_start = Clock::now();
    get_sent.store(true, std::memory_order_release);
    get_ok =
        reader->Get("large-value", reinterpret_cast<uintptr_t>(bytes + kValueSize), kValueSize);
    get_end = Clock::now();
  });
  while (!get_sent.load(std::memory_order_acquire)) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const auto flush_start = Clock::now();
  EXPECT_TRUE(flusher->Flush());
  const auto flush_end = Clock::now();
  getter.join();

  EXPECT_TRUE(get_ok);
  if (get_ok) EXPECT_EQ(std::memcmp(bytes, bytes + kValueSize, kValueSize), 0);
  // Waiting out the Get would make the Flush take about as long as the Get.
  if (get_end > flush_start) {
    EXPECT_LT((flush_end - flush_start) * 4, get_end - get_start)
        << "Flush " << std::chrono::duration<double, std::milli>(flush_end - flush_start).count()
        << " ms against a "
        << std::chrono::duration<double, std::milli>(get_end - get_start).count()
        << " ms Get in flight";
  }

  reader->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  reader->Close();
  flusher->Close();
  allocator.Free(handle);
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

TEST(StandaloneShmIpcTest, WritersCompleteUnderContinuousReaderLoad) {
  constexpr int kReaderCount = 8;
  constexpr size_t kValueSize = 2ULL << 20;
  ScopedStandaloneServer server("writer_liveness", 8 * kValueSize);
  ASSERT_TRUE(server.Start());

  HostMemAllocator allocator;
  HostBufferOptions options;
  options.backing = HostBufferBacking::kAnonymousShm;
  options.prefault = false;

  std::vector<std::unique_ptr<IUMBPClient>> readers;
  std::vector<HostBufferHandle> reader_buffers;
  readers.reserve(kReaderCount);
  reader_buffers.reserve(kReaderCount);
  for (int i = 0; i < kReaderCount; ++i) {
    reader_buffers.push_back(allocator.Alloc(kValueSize, options));
    ASSERT_TRUE(reader_buffers.back().valid());
    auto client = server.Connect();
    ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(reader_buffers.back().ptr),
                                       reader_buffers.back().mapped_size));
    readers.push_back(std::move(client));
  }

  HostBufferHandle writer_buffer = allocator.Alloc(2 * kValueSize, options);
  ASSERT_TRUE(writer_buffer.valid());
  auto writer = server.Connect();
  ASSERT_TRUE(writer->RegisterMemory(reinterpret_cast<uintptr_t>(writer_buffer.ptr),
                                     writer_buffer.mapped_size));
  auto* writer_bytes = static_cast<unsigned char*>(writer_buffer.ptr);
  std::memset(writer_bytes, 0x31, kValueSize);
  std::memset(writer_bytes + kValueSize, 0x72, kValueSize);
  ASSERT_TRUE(writer->Put("read-hot-key", reinterpret_cast<uintptr_t>(writer_bytes), kValueSize));

  std::atomic<bool> stop{false};
  std::atomic<int> readers_started{0};
  std::vector<std::thread> reader_threads;
  reader_threads.reserve(kReaderCount);
  for (int i = 0; i < kReaderCount; ++i) {
    reader_threads.emplace_back([&, i]() {
      readers_started.fetch_add(1, std::memory_order_release);
      while (!stop.load(std::memory_order_acquire)) {
        readers[i]->Get("read-hot-key", reinterpret_cast<uintptr_t>(reader_buffers[i].ptr),
                        kValueSize);
      }
    });
  }
  while (readers_started.load(std::memory_order_acquire) != kReaderCount) {
    std::this_thread::yield();
  }
  // Let every synchronous reader enter its steady RPC loop before introducing
  // a writer; otherwise this could accidentally test an uncontended lock.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  auto run_with_deadline = [&](auto operation) {
    std::atomic<bool> done{false};
    std::atomic<bool> ok{false};
    std::thread operation_thread([&]() {
      ok.store(operation(), std::memory_order_relaxed);
      done.store(true, std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!done.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool completed_in_time = done.load(std::memory_order_acquire);
    if (!completed_in_time) stop.store(true, std::memory_order_release);
    operation_thread.join();
    return std::pair{completed_in_time, ok.load(std::memory_order_relaxed)};
  };

  const auto put_result = run_with_deadline([&]() {
    return writer->Put("writer-liveness-key",
                       reinterpret_cast<uintptr_t>(writer_bytes + kValueSize), kValueSize);
  });
  EXPECT_TRUE(put_result.first) << "Put starved behind continuous readers";
  EXPECT_TRUE(put_result.second);

  std::pair<bool, bool> clear_result{false, false};
  if (put_result.first) clear_result = run_with_deadline([&]() { return writer->Clear(); });
  EXPECT_TRUE(clear_result.first) << "Clear starved behind continuous readers";
  EXPECT_TRUE(clear_result.second);

  stop.store(true, std::memory_order_release);
  for (auto& thread : reader_threads) thread.join();

  for (size_t i = 0; i < readers.size(); ++i) {
    readers[i]->DeregisterMemory(reinterpret_cast<uintptr_t>(reader_buffers[i].ptr));
    readers[i]->Close();
    allocator.Free(reader_buffers[i]);
  }
  writer->DeregisterMemory(reinterpret_cast<uintptr_t>(writer_buffer.ptr));
  writer->Close();
  allocator.Free(writer_buffer);
}

// A data call can take many seconds, one to a node that has just died for example. However
// many want the server to themselves by then, the data calls of the others go on.
TEST(WriterFirstMutexTest, SeveralThatWaitDoNotKeepTheOthersOut) {
  standalone::WriterFirstMutex mutex(/*writers_first=*/true);
  mutex.lock_shared();
  std::vector<std::thread> waiting;
  for (int i = 0; i < 8; ++i) {  // spread over the second after which each tries again
    waiting.emplace_back([&] {
      mutex.lock();
      mutex.unlock();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(125));
  }
  auto another = std::async(std::launch::async, [&] {
    mutex.lock_shared();
    mutex.unlock_shared();
  });
  EXPECT_EQ(another.wait_for(std::chrono::seconds(3)), std::future_status::ready);
  mutex.unlock_shared();
  for (auto& thread : waiting) thread.join();
}

TEST(StandaloneShmIpcTest, ShutdownDoesNotHangOnHalfOpenFdConnection) {
  const std::string address =
      "unix:///tmp/umbp_standalone_halfopen_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  const int sock = ConnectTo(fd_path);
  ASSERT_GE(sock, 0) << std::strerror(errno);

  std::atomic<bool> done{false};
  std::thread shutdown_thread([&]() {
    server.Shutdown();
    done.store(true);
  });

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!done.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(done.load());
  close(sock);
  shutdown_thread.join();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

// The client process of the two tests below.
TEST(StandaloneShmIpcTest, DISABLED_RegisterThenExit) {
  const char* address = std::getenv("UMBP_TEST_CLIENT_ADDRESS");
  if (address == nullptr) GTEST_SKIP() << "started by another test only";
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  cfg.standalone_process.emplace().address = address;
  auto client = CreateUMBPClient(cfg);
  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  const auto base = reinterpret_cast<uintptr_t>(handle.ptr);
  const bool registered =
      client->RegisterMemory(base, handle.mapped_size) && client->Put("registered", base, 16);
  if (registered && std::getenv("UMBP_TEST_CLIENT_STAYS") != nullptr) pause();
  _exit(registered ? 0 : 1);  // no Close(), as when a worker crashes
}

TEST(StandaloneShmIpcTest, ServerReleasesTheMemoryOfAClientThatExited) {
  const std::string address =
      "unix:///tmp/umbp_standalone_exited_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  standalone::StandaloneServer server(cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread run([&] { server.Run(); });

  const int before = HostBufferMappings();
  const pid_t child = SpawnSelf("StandaloneShmIpcTest.DISABLED_RegisterThenExit",
                                {"UMBP_TEST_CLIENT_ADDRESS=" + address});
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);  // the server mapped its buffer
  EXPECT_TRUE(AwaitHostBufferMappings(before));

  server.Shutdown();
  run.join();
}

// The client registers again with a restarted server, which has to notice its exit as well.
TEST(StandaloneShmIpcTest, RestartedServerReleasesTheMemoryOfAClientThatExited) {
  const std::string address =
      "unix:///tmp/umbp_standalone_exited_later_" + std::to_string(getpid()) + ".grpc.sock";
  UMBPConfig cfg;
  cfg.dram.capacity_bytes = 1 << 20;
  cfg.ssd.enabled = false;
  auto server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  ASSERT_TRUE(server->Start());
  const int before = HostBufferMappings();
  const pid_t child =
      SpawnSelf("StandaloneShmIpcTest.DISABLED_RegisterThenExit",
                {"UMBP_TEST_CLIENT_ADDRESS=" + address, "UMBP_TEST_CLIENT_STAYS=1"});
  ASSERT_GT(child, 0);
  cfg.standalone_process.emplace().address = address;
  auto observer = CreateUMBPClient(cfg);
  for (int i = 0; i < 3000 && !observer->Exists("registered"); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(HostBufferMappings(), before + 1);
  server->Shutdown();
  EXPECT_TRUE(AwaitHostBufferMappings(before));
  server = std::make_unique<standalone::StandaloneServer>(cfg, address);
  EXPECT_TRUE(server->Start());
  EXPECT_TRUE(AwaitHostBufferMappings(before + 1));
  kill(child, SIGKILL);
  waitpid(child, nullptr, 0);
  EXPECT_TRUE(AwaitHostBufferMappings(before));
  server->Shutdown();
}

// If the server forgets a handle, retry with the original keys. Never read a different key set.
TEST(StandaloneShmIpcTest, RangedGetKeyHandleReplacesTheKeysAndFailsSafe) {
  ScopedStandaloneServer server("keyhandle");
  ASSERT_TRUE(server.Start());

  auto client = server.Connect();
  ASSERT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle region = allocator.Alloc(65536, opts);
  ASSERT_TRUE(region.valid());
  auto* bytes = static_cast<unsigned char*>(region.ptr);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(region.ptr), region.mapped_size));

  // Four objects of 32 bytes, each read back later in two 16-byte halves --
  // the two halves standing in for two layer groups over one key set.
  constexpr size_t kKeys = 4;
  constexpr size_t kObject = 32;
  constexpr size_t kHalf = kObject / 2;
  std::vector<std::string> keys;
  std::vector<uintptr_t> srcs;
  std::vector<size_t> put_sizes;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("handle-key-" + std::to_string(k));
    unsigned char* src = bytes + 1024 + k * kObject;
    for (size_t i = 0; i < kObject; ++i) src[i] = static_cast<unsigned char>(k * 16 + i);
    srcs.push_back(reinterpret_cast<uintptr_t>(src));
    put_sizes.push_back(kObject);
  }
  ASSERT_EQ(client->BatchPut(keys, srcs, put_sizes), std::vector<bool>(kKeys, true));

  // The second pass reuses the handle for a different range.
  for (size_t pass = 0; pass < 2; ++pass) {
    const size_t object_offset = pass * kHalf;
    std::vector<std::vector<uintptr_t>> dsts(kKeys);
    std::vector<std::vector<size_t>> sizes(kKeys, {kHalf});
    std::vector<std::vector<size_t>> offsets(kKeys, {object_offset});
    for (size_t k = 0; k < kKeys; ++k) {
      unsigned char* dst = bytes + 8192 + (pass * kKeys + k) * kHalf;
      std::memset(dst, 0, kHalf);
      dsts[k] = {reinterpret_cast<uintptr_t>(dst)};
    }
    ASSERT_EQ(client->BatchGetRanges(keys, dsts, sizes, offsets), std::vector<bool>(kKeys, true))
        << "pass " << pass;
    for (size_t k = 0; k < kKeys; ++k) {
      const unsigned char* dst = bytes + 8192 + (pass * kKeys + k) * kHalf;
      for (size_t i = 0; i < kHalf; ++i) {
        EXPECT_EQ(dst[i], static_cast<unsigned char>(k * 16 + object_offset + i))
            << "pass " << pass << " key " << k << " byte " << i;
      }
    }
  }

  // A second, different key set must not be answered from the first one's
  // handle, and must not disturb it: go back to the first set afterwards.
  ASSERT_EQ(client->BatchPut({"other-key"}, {reinterpret_cast<uintptr_t>(bytes + 1024)}, {kObject}),
            std::vector<bool>({true}));
  {
    unsigned char* dst = bytes + 16384;
    std::memset(dst, 0, kObject);
    ASSERT_EQ(client->BatchGetRanges({"other-key"}, {{reinterpret_cast<uintptr_t>(dst)}},
                                     {{kObject}}, {{0}}),
              std::vector<bool>({true}));
    for (size_t i = 0; i < kObject; ++i) EXPECT_EQ(dst[i], static_cast<unsigned char>(i));
  }
  {
    unsigned char* dst = bytes + 20480;
    std::memset(dst, 0, kKeys * kObject);
    std::vector<std::vector<uintptr_t>> dsts(kKeys);
    for (size_t k = 0; k < kKeys; ++k) {
      dsts[k] = {reinterpret_cast<uintptr_t>(dst + k * kObject)};
    }
    ASSERT_EQ(client->BatchGetRanges(keys, dsts, std::vector<std::vector<size_t>>(kKeys, {kObject}),
                                     std::vector<std::vector<size_t>>(kKeys, {0})),
              std::vector<bool>(kKeys, true));
    for (size_t k = 0; k < kKeys; ++k) {
      for (size_t i = 0; i < kObject; ++i) {
        EXPECT_EQ(dst[k * kObject + i], static_cast<unsigned char>(k * 16 + i));
      }
    }
  }

  // Now drive the wire directly, which is the only way to see the handle
  // itself and to offer one the client would never construct. This stub has
  // registered no memory of its own, so no bytes move for it -- what it can
  // observe is how the handle table answers, which is the point.
  auto raw_stub = server.NewStub();
  const auto build = [&](::umbp::BatchRangeDataRequest* req, size_t key_count) {
    req->set_client_id("raw-wire-client");
    for (size_t k = 0; k < key_count; ++k) {
      req->add_range_counts(1);
      req->add_shm_offsets(32768 + k * kObject);
      req->add_region_bases(0);
      req->add_sizes(kObject);
      req->add_object_offsets(0);
    }
  };

  // Sending the keys with a fingerprint is what mints a handle.
  constexpr uint64_t kFingerprint = 0x1234567890abcdefULL;
  uint64_t minted = 0;
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, kKeys);
    req.set_key_fingerprint(kFingerprint);
    for (const auto& key : keys) req.add_keys(key);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    minted = resp.key_handle();
    EXPECT_NE(minted, 0u);
  }

  // The handle alone stands for the four keys: the request carries none, and
  // the reply is still four elements wide, which it can only be if validation
  // took its key count from the remembered list.
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, kKeys);
    req.set_key_handle(minted);
    req.set_key_fingerprint(kFingerprint);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_FALSE(resp.key_handle_unknown());
    EXPECT_EQ(resp.ok_size(), static_cast<int>(kKeys));
  }

  // A handle the server never minted is reported unknown rather than guessed
  // at, so the caller can simply repeat the call with its keys.
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, kKeys);
    req.set_key_handle(minted + 0x5000);
    req.set_key_fingerprint(kFingerprint);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_TRUE(resp.key_handle_unknown());
    EXPECT_EQ(resp.ok_size(), 0);
  }

  // A real handle offered with the wrong fingerprint is the case the
  // fingerprint exists for: it must not resolve to the list it was minted for.
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, kKeys);
    req.set_key_handle(minted);
    req.set_key_fingerprint(kFingerprint ^ 1ULL);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_TRUE(resp.key_handle_unknown());
    EXPECT_EQ(resp.ok_size(), 0);
  }

  // Naming a handle AND carrying keys is contradictory. Two keys against a
  // handle minted for four: the reply is two elements wide, so the request was
  // refused on what it carried rather than one of the two silently winning.
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, 2);
    req.set_key_handle(minted);
    req.set_key_fingerprint(kFingerprint);
    req.add_keys(keys[0]);
    req.add_keys(keys[1]);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_FALSE(resp.key_handle_unknown());
    EXPECT_EQ(resp.ok_size(), 2);
  }

  // Sending keys without a fingerprint asks for nothing to be remembered, so
  // no handle comes back -- a caller that will not repeat pays no bookkeeping.
  {
    ::umbp::BatchRangeDataRequest req;
    build(&req, kKeys);
    for (const auto& key : keys) req.add_keys(key);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_EQ(resp.key_handle(), 0u);
    EXPECT_EQ(resp.ok_size(), static_cast<int>(kKeys));
  }

  client->Close();
  allocator.Free(region);
}

// Replaying in creation order makes an undersized LRU evict the next handle on every miss.
TEST(StandaloneShmIpcTest, RangedGetKeyHandlesSurviveALongerCycleThanTheOldCapacity) {
  ScopedStandaloneServer server("keycycle");
  ASSERT_TRUE(server.Start());

  auto raw_stub = server.NewStub();

  // This stub registers no memory because the test only checks handle identity.
  constexpr size_t kCycle = 40;
  constexpr size_t kKeysPerSet = 2;
  const auto build = [&](::umbp::BatchRangeDataRequest* req) {
    req->set_client_id("cycle-wire-client");
    for (size_t k = 0; k < kKeysPerSet; ++k) {
      req->add_range_counts(1);
      req->add_shm_offsets(k * 32);
      req->add_region_bases(0);
      req->add_sizes(32);
      req->add_object_offsets(0);
    }
  };

  std::vector<uint64_t> handles(kCycle);
  std::vector<uint64_t> fingerprints(kCycle);
  for (size_t set = 0; set < kCycle; ++set) {
    ::umbp::BatchRangeDataRequest req;
    build(&req);
    fingerprints[set] = 0x9e3779b97f4a7c15ULL + set;
    req.set_key_fingerprint(fingerprints[set]);
    for (size_t k = 0; k < kKeysPerSet; ++k) {
      req.add_keys("cycle-" + std::to_string(set) + "-key-" + std::to_string(k));
    }
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok()) << "set " << set;
    handles[set] = resp.key_handle();
    ASSERT_NE(handles[set], 0u) << "set " << set;
  }

  for (size_t set = 0; set < kCycle; ++set) {
    ::umbp::BatchRangeDataRequest req;
    build(&req);
    req.set_key_handle(handles[set]);
    req.set_key_fingerprint(fingerprints[set]);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok()) << "set " << set;
    EXPECT_FALSE(resp.key_handle_unknown()) << "set " << set << " was dropped from the table";
    EXPECT_EQ(resp.ok_size(), static_cast<int>(kKeysPerSet)) << "set " << set;
  }
}

// With UMBP_KEY_HANDLE_SLOTS=0 the client must send no fingerprints.
// The first handle minted for a raw request must therefore still be 1.
TEST(StandaloneShmIpcTest, DisablingKeyHandlesAlsoStopsTheServerRemembering) {
  const char* raw_slots = std::getenv("UMBP_KEY_HANDLE_SLOTS");
  if (raw_slots == nullptr || std::string(raw_slots) != "0") {
    GTEST_SKIP() << "run with UMBP_KEY_HANDLE_SLOTS=0 to exercise the off path";
  }

  ScopedStandaloneServer server("noslots");
  ASSERT_TRUE(server.Start());

  auto client = server.Connect();
  ASSERT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle region = allocator.Alloc(65536, opts);
  ASSERT_TRUE(region.valid());
  auto* bytes = static_cast<unsigned char*>(region.ptr);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(region.ptr), region.mapped_size));

  constexpr size_t kKeys = 4;
  constexpr size_t kObject = 32;
  std::vector<std::string> keys;
  std::vector<uintptr_t> srcs;
  std::vector<size_t> put_sizes;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("noslot-key-" + std::to_string(k));
    unsigned char* src = bytes + 1024 + k * kObject;
    for (size_t i = 0; i < kObject; ++i) src[i] = static_cast<unsigned char>(k * 16 + i);
    srcs.push_back(reinterpret_cast<uintptr_t>(src));
    put_sizes.push_back(kObject);
  }
  ASSERT_EQ(client->BatchPut(keys, srcs, put_sizes), std::vector<bool>(kKeys, true));

  // Repeated requests would normally create and reuse a handle.
  for (size_t pass = 0; pass < 3; ++pass) {
    std::vector<std::vector<uintptr_t>> dsts(kKeys);
    for (size_t k = 0; k < kKeys; ++k) {
      unsigned char* dst = bytes + 8192 + (pass * kKeys + k) * kObject;
      std::memset(dst, 0, kObject);
      dsts[k] = {reinterpret_cast<uintptr_t>(dst)};
    }
    ASSERT_EQ(client->BatchGetRanges(keys, dsts, std::vector<std::vector<size_t>>(kKeys, {kObject}),
                                     std::vector<std::vector<size_t>>(kKeys, {0})),
              std::vector<bool>(kKeys, true))
        << "pass " << pass;
    for (size_t k = 0; k < kKeys; ++k) {
      const unsigned char* dst = bytes + 8192 + (pass * kKeys + k) * kObject;
      for (size_t i = 0; i < kObject; ++i) {
        EXPECT_EQ(dst[i], static_cast<unsigned char>(k * 16 + i))
            << "pass " << pass << " key " << k << " byte " << i;
      }
    }
  }

  // Nothing the client did should have consumed a handle, so the first one the
  // server ever hands out is still the first one.
  auto raw_stub = server.NewStub();
  {
    ::umbp::BatchRangeDataRequest req;
    req.set_client_id("raw-wire-client");
    for (size_t k = 0; k < kKeys; ++k) {
      req.add_range_counts(1);
      req.add_shm_offsets(32768 + k * kObject);
      req.add_region_bases(0);
      req.add_sizes(kObject);
      req.add_object_offsets(0);
      req.add_keys(keys[k]);
    }
    req.set_key_fingerprint(0x0f1e2d3c4b5a6978ULL);
    grpc::ClientContext ctx;
    ::umbp::BatchBoolResponse resp;
    ASSERT_TRUE(raw_stub->BatchGetRanges(&ctx, req, &resp).ok());
    EXPECT_EQ(resp.key_handle(), 1u) << "the server minted " << (resp.key_handle() - 1)
                                     << " handle(s) for a client that keeps none";
  }

  client->Close();
  allocator.Free(region);
}

// The recency hint crosses the process boundary and reaches the server's
// paged medium, whose order an embedded deployment tracks for local eviction.
TEST(StandaloneShmIpcTest, BatchTouchCountsTheKeysTheServerHolds) {
  ScopedStandaloneServer server("touch");
  ASSERT_TRUE(server.Start());
  auto client = server.Connect();

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));
  std::memset(bytes, 0x5a, 64);
  ASSERT_TRUE(client->Put("touch-a", reinterpret_cast<uintptr_t>(bytes), 32));
  ASSERT_TRUE(client->Put("touch-b", reinterpret_cast<uintptr_t>(bytes + 32), 32));

  EXPECT_EQ(client->BatchTouch({"touch-a", "touch-missing", "touch-b"}), 2u);
  EXPECT_EQ(client->BatchTouch({}), 0u);
  // A touch is not a read and does not change what exists.
  EXPECT_EQ(client->BatchExists({"touch-a", "touch-missing"}), (std::vector<bool>{true, false}));

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  client->Close();
  allocator.Free(handle);
}

TEST(StandaloneShmIpcTest, BatchRemoveDropsTheKeysTheServerHolds) {
  ScopedStandaloneServer server("remove");
  ASSERT_TRUE(server.Start());
  auto client = server.Connect();

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));
  std::memset(bytes, 0x5a, 96);
  ASSERT_TRUE(client->Put("remove-a", reinterpret_cast<uintptr_t>(bytes), 32));
  ASSERT_TRUE(client->Put("remove-b", reinterpret_cast<uintptr_t>(bytes + 32), 32));
  ASSERT_TRUE(client->Put("remove-kept", reinterpret_cast<uintptr_t>(bytes + 64), 32));

  EXPECT_EQ(client->BatchRemove({"remove-a", "remove-missing", "remove-b", "remove-a"}), 2u);
  EXPECT_EQ(client->BatchRemove({}), 0u);
  EXPECT_EQ(client->BatchExists({"remove-a", "remove-b", "remove-kept"}),
            (std::vector<bool>{false, false, true}));

  std::memset(bytes + 128, 0xa5, 32);
  ASSERT_TRUE(client->Put("remove-a", reinterpret_cast<uintptr_t>(bytes + 128), 32));
  std::memset(bytes + 256, 0, 32);
  ASSERT_TRUE(client->Get("remove-a", reinterpret_cast<uintptr_t>(bytes + 256), 32));
  EXPECT_EQ(std::vector<unsigned char>(bytes + 256, bytes + 288),
            std::vector<unsigned char>(32, 0xa5));

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  client->Close();
  allocator.Free(handle);
}

TEST(StandaloneShmIpcTest, PoolRulesReachTheServerThroughTheClient) {
  ScopedStandaloneServer server("rules");
  ASSERT_TRUE(server.Start());
  auto client = server.Connect();

  HostMemAllocator allocator;
  HostBufferOptions opts;
  opts.backing = HostBufferBacking::kAnonymousShm;
  opts.prefault = false;
  HostBufferHandle handle = allocator.Alloc(4096, opts);
  ASSERT_TRUE(handle.valid());
  auto* bytes = static_cast<unsigned char*>(handle.ptr);
  ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(handle.ptr), handle.mapped_size));
  std::memset(bytes, 0x5a, 512);
  const auto at = [&](size_t offset) { return reinterpret_cast<uintptr_t>(bytes + offset); };
  // Every put names its class; `tag` 0 with no pool is the plain put.
  const auto put = [&](const std::string& key, size_t offset, uint32_t tag) {
    return client->Put(key, at(offset), 32, KeyClasses{"state", {tag}});
  };

  // A malformed table is refused with the reason and changes nothing.
  std::string error;
  EXPECT_FALSE(client->SetPoolRules("state", R"({"default": {"weight": 0}})", &error));
  EXPECT_NE(error.find("weight"), std::string::npos) << error;

  ASSERT_TRUE(client->SetPoolRules(
      "state", R"({"policy": "test", "rules": {"7": {"admit": false}}})", &error))
      << error;
  EXPECT_FALSE(put("declined", 0, 7)) << "its class is not admitted";
  EXPECT_TRUE(put("kept", 32, 1));
  EXPECT_TRUE(client->Put("unclassified", at(64), 32));
  EXPECT_EQ(client->BatchExists({"declined", "kept", "unclassified"}),
            (std::vector<bool>{false, true, true}));

  // The class crosses the process boundary on each of the batch puts too: one
  // tag per key, a single tag for all, and a ranged put.
  EXPECT_EQ(
      client->BatchPut({"b0", "b1"}, {at(96), at(128)}, {32, 32}, KeyClasses{"state", {7, 2}}),
      (std::vector<bool>{false, true}));
  EXPECT_EQ(client->BatchPutWithDepth({"d0", "d1"}, {at(160), at(192)}, {32, 32}, {0, 1},
                                      KeyClasses{"state", {2}}),
            (std::vector<bool>{true, true}));
  EXPECT_EQ(client->BatchPutRanges({"r0", "r1"}, {32, 32}, {{at(224), at(240)}, {at(256)}},
                                   {{16, 16}, {32}}, {{0, 16}, {0}}, KeyClasses{"state", {7, 3}}),
            (std::vector<bool>{false, true}));
  // Tags that do not fit the batch fail it whole; nothing is stored.
  EXPECT_EQ(
      client->BatchPut({"m0", "m1"}, {at(288), at(320)}, {32, 32}, KeyClasses{"state", {1, 2, 3}}),
      (std::vector<bool>{false, false}));
  EXPECT_EQ(client->BatchExists({"b0", "b1", "d0", "d1", "r0", "r1", "m0", "m1"}),
            (std::vector<bool>{false, true, true, true, false, true, false, false}));

  std::string state = client->GetPoolRulesState();
  EXPECT_NE(state.find("\"policy\":\"test\""), std::string::npos) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"declined"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"admitted"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"admitted"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "2", {"admitted"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "state", "3", {"admitted"}), 1) << state;

  // Re-tagging reaches the server: stored keys with a class change it, the
  // key stored without one and the key that is not stored do not.
  EXPECT_EQ(client->BatchSetKeyClass("state", {"kept", "unclassified", "declined"}, {3}), 1u);

  // Replace the table while the server runs: the class is stored from now on.
  ASSERT_TRUE(client->SetPoolRules("state", "{}", &error)) << error;
  EXPECT_TRUE(put("declined", 0, 7));
  EXPECT_TRUE(client->Exists("kept")) << "a table change must not touch stored keys";
  state = client->GetPoolRulesState();
  EXPECT_NE(state.find("\"version\":2"), std::string::npos) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"admitted"}), 1) << state;

  // The eviction watermarks are replaced through the same server, and the
  // state shows the pair in force.
  EXPECT_FALSE(client->SetEvictionWatermarks("DRAM", 0.5, 0.7, &error));
  EXPECT_NE(error.find("0 < low < high <= 1"), std::string::npos) << error;
  EXPECT_FALSE(client->SetEvictionWatermarks("tape", 0.9, 0.5, &error));
  EXPECT_NE(error.find("unknown tier"), std::string::npos) << error;
  EXPECT_FALSE(client->SetEvictionWatermarks("backend:absent", 0.9, 0.5, &error));
  EXPECT_NE(error.find("no 'absent' backend"), std::string::npos) << error;
  ASSERT_TRUE(client->SetEvictionWatermarks("DRAM", 0.8, 0.6, &error)) << error;
  state = client->GetPoolRulesState();
  EXPECT_NE(state.find("\"high\":0.8"), std::string::npos) << state;
  EXPECT_NE(state.find("\"low\":0.6"), std::string::npos) << state;

  // A label given with the class comes back in the listing of the stored objects, through the
  // server, one object a call or all at once; a key without a class is not listed.
  EXPECT_EQ(client->BatchSetKeyClass("state", {"kept", "declined"}, {1, 7}, {0x1111, 0x2222}), 2u);
  for (const uint32_t step : {1u, 1000u}) {
    PoolObjectPage page;
    int calls = 0;
    do {
      ASSERT_TRUE(client->ListPoolObjects(page.cursor, page.epoch, step, 1000, 1, &page));
    } while (!page.done && ++calls < 100000);
    ASSERT_TRUE(page.done);
    // Every key stored with a class is listed (the puts above gave six of them one); the two
    // that were given a label carry it, the others have none.
    ASSERT_EQ(page.records.size() % sizeof(PoolObjectRecord), 0u) << "step " << step;
    const size_t listed = page.records.size() / sizeof(PoolObjectRecord);
    ASSERT_GE(listed, 2u) << "step " << step;
    ASSERT_EQ(page.pools, (std::vector<std::string>{"state"}));
    uint64_t labels = 0;
    size_t labelled = 0;
    for (size_t i = 0; i < listed; ++i) {
      PoolObjectRecord record;
      std::memcpy(&record, page.records.data() + i * sizeof(record), sizeof(record));
      EXPECT_GE(record.bytes, 32u);
      EXPECT_EQ(record.tier, static_cast<uint8_t>(TierType::DRAM));
      if (record.label == 0) continue;
      ++labelled;
      labels += record.label;
      EXPECT_EQ(record.tag, record.label == 0x1111 ? 1u : 7u);
    }
    EXPECT_EQ(labelled, 2u);
    EXPECT_EQ(labels, 0x3333u);
    EXPECT_GT(page.max_hold_ns, 0u);
  }

  client->DeregisterMemory(reinterpret_cast<uintptr_t>(handle.ptr));
  client->Close();
  allocator.Free(handle);
}

}  // namespace
}  // namespace mori::umbp
