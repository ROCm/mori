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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/local/host_mem_allocator.h"
#include "umbp/standalone/ipc.h"
#include "umbp/standalone/standalone_server.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

namespace mori::umbp {
namespace {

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

TEST(StandaloneShmIpcTest, WorkerRegistrationUsesNonZeroOffsetsAndCanReregister) {
  const std::string address =
      "unix:///tmp/umbp_standalone_e2e_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  UMBPConfig client_cfg = server_cfg;
  auto client = CreateUMBPClient(client_cfg);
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
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

TEST(StandaloneShmIpcTest, WorkerRegistrationResolvesAcrossMultipleRegions) {
  const std::string address =
      "unix:///tmp/umbp_standalone_multiregion_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  UMBPConfig client_cfg = server_cfg;
  auto client = CreateUMBPClient(client_cfg);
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
  auto raw_stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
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
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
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

TEST(StandaloneShmIpcTest, WritersCompleteUnderContinuousReaderLoad) {
  constexpr int kReaderCount = 8;
  constexpr size_t kValueSize = 2ULL << 20;
  const std::string address =
      "unix:///tmp/umbp_standalone_writer_liveness_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig config;
  config.dram.capacity_bytes = 8 * kValueSize;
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

  std::vector<std::unique_ptr<IUMBPClient>> readers;
  std::vector<HostBufferHandle> reader_buffers;
  readers.reserve(kReaderCount);
  reader_buffers.reserve(kReaderCount);
  for (int i = 0; i < kReaderCount; ++i) {
    reader_buffers.push_back(allocator.Alloc(kValueSize, options));
    ASSERT_TRUE(reader_buffers.back().valid());
    auto client = CreateUMBPClient(config);
    ASSERT_TRUE(client->RegisterMemory(reinterpret_cast<uintptr_t>(reader_buffers.back().ptr),
                                       reader_buffers.back().mapped_size));
    readers.push_back(std::move(client));
  }

  HostBufferHandle writer_buffer = allocator.Alloc(2 * kValueSize, options);
  ASSERT_TRUE(writer_buffer.valid());
  auto writer = CreateUMBPClient(config);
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

  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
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

  int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(sock, 0);
  sockaddr_un addr;
  socklen_t addr_len = 0;
  ASSERT_TRUE(FillSockaddr(fd_path, &addr, &addr_len));
  ASSERT_EQ(connect(sock, reinterpret_cast<sockaddr*>(&addr), addr_len), 0) << std::strerror(errno);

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

// A layer-wise reader asks about one key set once per layer group, changing
// only which bytes it wants. The keys are then the one part of the request that
// is worth not sending again -- and the handle that stands in for them has to
// be an optimisation only: never able to name the wrong list, and never able to
// turn a readable batch into a failure just because the server forgot it.
TEST(StandaloneShmIpcTest, RangedGetKeyHandleReplacesTheKeysAndFailsSafe) {
  const std::string address =
      "unix:///tmp/umbp_standalone_keyhandle_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  UMBPConfig client_cfg = server_cfg;
  auto client = CreateUMBPClient(client_cfg);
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

  // Read the same key set twice, each pass asking for the other half. The
  // second pass is the one that rides on a handle; both must land the bytes
  // the object actually holds.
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
  auto raw_stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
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
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

// A reader does not hold one key set: it chunks a pool's keys to fit a range
// budget and walks the chunks in order, once per layer group, so the sets come
// round as a cycle. This mints a cycle far longer than the eight the table used
// to hold and then asks for every one of them back.
//
// It is a guard against both halves of that regression. A small capacity fails
// it outright. An LRU of any capacity below the cycle fails it in the specific
// way that matters -- the eviction lands on the set that comes round next, so
// the hit rate is 0 rather than reduced -- which is why the sets are asked for
// in the same order they were minted rather than in reverse.
TEST(StandaloneShmIpcTest, RangedGetKeyHandlesSurviveALongerCycleThanTheOldCapacity) {
  const std::string address =
      "unix:///tmp/umbp_standalone_keycycle_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  auto raw_stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));

  // Comfortably past the old capacity of eight, and inside the current one, so
  // the assertion is "every set survived" rather than a rate to be tuned. No
  // memory is registered for this stub, so no bytes move; what is under test is
  // which key list the handle stands for.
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

  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

// Turning the handles off has to turn off what they cost the server too.
//
// The client keeps none when UMBP_KEY_HANDLE_SLOTS=0, but it used to send a
// fingerprint anyway, and a fingerprint is precisely the server's instruction
// to remember the key set. The result was a table filled to capacity on behalf
// of a client that would never name any of it -- the switch turned off the
// cache and left the bill.
//
// The handle counter is what makes this observable without reaching into the
// server: handles are issued from 1 and never reused, so if the client's whole
// run minted nothing, the first handle a raw stub can get is still 1.
//
// Self-gating on the variable it is about: an assertion at slots=0, and stated
// as skipped otherwise, because the slot count is read once per process and a
// test cannot change it for a client another test already built.
TEST(StandaloneShmIpcTest, DisablingKeyHandlesAlsoStopsTheServerRemembering) {
  const char* raw_slots = std::getenv("UMBP_KEY_HANDLE_SLOTS");
  if (raw_slots == nullptr || std::string(raw_slots) != "0") {
    GTEST_SKIP() << "run with UMBP_KEY_HANDLE_SLOTS=0 to exercise the off path";
  }

  const std::string address =
      "unix:///tmp/umbp_standalone_noslots_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });

  UMBPConfig client_cfg = server_cfg;
  auto client = CreateUMBPClient(client_cfg);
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

  // Several passes over the same set: with handles on this is exactly the
  // shape that mints one and then rides it, so it is the shape that would
  // leave something behind if the switch were only half a switch. The bytes
  // still have to arrive -- turning the mechanism off must not cost
  // correctness.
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
  auto raw_stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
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
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

// The recency hint crosses the process boundary and reaches the server's
// paged medium, whose order an embedded deployment tracks for local eviction.
TEST(StandaloneShmIpcTest, BatchTouchCountsTheKeysTheServerHolds) {
  const std::string address =
      "unix:///tmp/umbp_standalone_touch_" + std::to_string(getpid()) + ".grpc.sock";
  const std::string grpc_path = standalone::UnixPathFromGrpcAddress(address);
  const std::string fd_path = standalone::DeriveFdSocketPath(address);
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());

  UMBPConfig server_cfg;
  server_cfg.dram.capacity_bytes = 1 << 20;
  server_cfg.ssd.enabled = false;
  UMBPStandaloneProcessConfig sp_cfg;
  sp_cfg.address = address;
  sp_cfg.startup_timeout_ms = 5000;
  server_cfg.standalone_process = sp_cfg;

  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&]() { server.Run(); });
  auto client = CreateUMBPClient(server_cfg);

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
  server.Shutdown();
  server_thread.join();
  unlink(grpc_path.c_str());
  unlink(fd_path.c_str());
}

// A standalone server over a small DRAM store, one client and one registered
// region, for the UMBP_STANDALONE_READ_MOVES tests. The switch is read when
// the server is built.
class ReadMovesRig {
 public:
  ReadMovesRig(const char* tag, bool read_moves) {
    address_ = std::string("unix:///tmp/umbp_standalone_readmoves_") + tag + "_" +
               std::to_string(getpid()) + ".grpc.sock";
    grpc_path_ = standalone::UnixPathFromGrpcAddress(address_);
    fd_path_ = standalone::DeriveFdSocketPath(address_);
    unlink(grpc_path_.c_str());
    unlink(fd_path_.c_str());
    if (read_moves) {
      setenv("UMBP_STANDALONE_READ_MOVES", "1", 1);
    } else {
      unsetenv("UMBP_STANDALONE_READ_MOVES");
    }
    UMBPConfig server_cfg;
    server_cfg.dram.capacity_bytes = 1 << 20;
    server_cfg.ssd.enabled = false;
    UMBPStandaloneProcessConfig sp_cfg;
    sp_cfg.address = address_;
    sp_cfg.startup_timeout_ms = 5000;
    server_cfg.standalone_process = sp_cfg;
    server_ = std::make_unique<standalone::StandaloneServer>(server_cfg, address_);
    unsetenv("UMBP_STANDALONE_READ_MOVES");
    started_ = server_->Start();
    if (!started_) return;
    server_thread_ = std::thread([this]() { server_->Run(); });
    client = CreateUMBPClient(server_cfg);
    HostBufferOptions opts;
    opts.backing = HostBufferBacking::kAnonymousShm;
    opts.prefault = false;
    region_ = allocator_.Alloc(65536, opts);
    bytes = static_cast<unsigned char*>(region_.ptr);
    registered_ =
        region_.valid() && client != nullptr &&
        client->RegisterMemory(reinterpret_cast<uintptr_t>(region_.ptr), region_.mapped_size);
  }
  ~ReadMovesRig() {
    if (client) {
      if (registered_) client->DeregisterMemory(reinterpret_cast<uintptr_t>(region_.ptr));
      client->Close();
    }
    if (region_.valid()) allocator_.Free(region_);
    if (started_) {
      server_->Shutdown();
      server_thread_.join();
    }
    unlink(grpc_path_.c_str());
    unlink(fd_path_.c_str());
  }
  bool Ready() const { return started_ && registered_; }

  static constexpr size_t kObject = 64;
  static constexpr size_t kPiece = 16;  // an object is four pieces
  static unsigned char ByteOf(size_t key, size_t i) {
    return static_cast<unsigned char>(key * 37 + i * 3 + 1);
  }
  // Put object `k` under `name`, as four ranges with the object size given:
  // how a client that holds a block in pieces writes it.
  bool PutInPieces(const std::string& name, size_t k) {
    unsigned char* src = bytes + 1024 + k * kObject;
    for (size_t i = 0; i < kObject; ++i) src[i] = ByteOf(k, i);
    std::vector<uintptr_t> ptrs;
    std::vector<size_t> sizes;
    std::vector<size_t> offsets;
    for (size_t piece = 0; piece < kObject / kPiece; ++piece) {
      ptrs.push_back(reinterpret_cast<uintptr_t>(src + piece * kPiece));
      sizes.push_back(kPiece);
      offsets.push_back(piece * kPiece);
    }
    return client->BatchPutRanges({name}, {kObject}, {ptrs}, {sizes}, {offsets}) ==
           std::vector<bool>({true});
  }
  // Read pieces `first`..`last` of `name` in ONE call, each to its own
  // address. True when the call succeeded and the bytes are object `k`'s.
  bool ReadPieces(const std::string& name, size_t k, size_t first, size_t last) {
    unsigned char* dst = bytes + 16384 + k * 2 * kObject;
    std::memset(dst, 0, 2 * kObject);
    std::vector<uintptr_t> ptrs;
    std::vector<size_t> sizes;
    std::vector<size_t> offsets;
    for (size_t piece = first; piece <= last; ++piece) {
      // Scattered destinations: piece p lands 24 bytes apart from its neighbour.
      ptrs.push_back(reinterpret_cast<uintptr_t>(dst + piece * 24));
      sizes.push_back(kPiece);
      offsets.push_back(piece * kPiece);
    }
    if (client->BatchGetRanges({name}, {ptrs}, {sizes}, {offsets}) != std::vector<bool>({true})) {
      return false;
    }
    for (size_t piece = first; piece <= last; ++piece) {
      for (size_t i = 0; i < kPiece; ++i) {
        if (dst[piece * 24 + i] != ByteOf(k, piece * kPiece + i)) return false;
      }
    }
    return true;
  }

  std::unique_ptr<IUMBPClient> client;
  unsigned char* bytes = nullptr;

 private:
  std::string address_;
  std::string grpc_path_;
  std::string fd_path_;
  std::unique_ptr<standalone::StandaloneServer> server_;
  std::thread server_thread_;
  HostMemAllocator allocator_;
  HostBufferHandle region_;
  bool started_ = false;
  bool registered_ = false;
};

// UMBP_STANDALONE_READ_MOVES=1: a key whose ranges in one call cover the whole
// object leaves the store; the reader holds it and puts it again.
TEST(StandaloneShmIpcTest, WithReadMovesAKeyReadWholeInOneCallLeavesTheStore) {
  ReadMovesRig rig("whole", /*read_moves=*/true);
  ASSERT_TRUE(rig.Ready());
  ASSERT_TRUE(rig.PutInPieces("whole", 0));
  ASSERT_TRUE(rig.client->Exists("whole"));
  // Four ranges, to four addresses, that together are the object.
  ASSERT_TRUE(rig.ReadPieces("whole", 0, 0, 3));
  EXPECT_FALSE(rig.client->Exists("whole")) << "read whole: dropped";
  // A second reader finds nothing, cleanly.
  unsigned char* dst = rig.bytes + 40000;
  EXPECT_EQ(rig.client->BatchGetRanges({"whole"}, {{reinterpret_cast<uintptr_t>(dst)}},
                                       {{ReadMovesRig::kObject}}, {{0}}),
            std::vector<bool>({false}));
  // The reader puts it again when it lets go of it, and it is whole again.
  ASSERT_TRUE(rig.PutInPieces("whole", 0));
  EXPECT_TRUE(rig.client->Exists("whole"));
  ASSERT_TRUE(rig.ReadPieces("whole", 0, 0, 3));
  EXPECT_FALSE(rig.client->Exists("whole"));
}

TEST(StandaloneShmIpcTest, WithReadMovesAKeyReadInPartStays) {
  ReadMovesRig rig("part", /*read_moves=*/true);
  ASSERT_TRUE(rig.Ready());
  ASSERT_TRUE(rig.PutInPieces("part", 1));
  // Three of the four pieces: not the whole object.
  ASSERT_TRUE(rig.ReadPieces("part", 1, 0, 2));
  EXPECT_TRUE(rig.client->Exists("part"));
  // The last three: covers the end, not the beginning.
  ASSERT_TRUE(rig.ReadPieces("part", 1, 1, 3));
  EXPECT_TRUE(rig.client->Exists("part"));
  // A gap in the middle: pieces 0 and 2-3 in one call.
  unsigned char* dst = rig.bytes + 40000;
  const std::vector<uintptr_t> ptrs{reinterpret_cast<uintptr_t>(dst),
                                    reinterpret_cast<uintptr_t>(dst + 64)};
  ASSERT_EQ(rig.client->BatchGetRanges({"part"}, {ptrs}, {{16, 32}}, {{0, 32}}),
            std::vector<bool>({true}));
  EXPECT_TRUE(rig.client->Exists("part"));
  // The whole object over two calls, a half each: neither call read it whole.
  ASSERT_TRUE(rig.ReadPieces("part", 1, 0, 1));
  ASSERT_TRUE(rig.ReadPieces("part", 1, 2, 3));
  EXPECT_TRUE(rig.client->Exists("part"));
  // And then in one call: gone.
  ASSERT_TRUE(rig.ReadPieces("part", 1, 0, 3));
  EXPECT_FALSE(rig.client->Exists("part"));
}

TEST(StandaloneShmIpcTest, WithReadMovesOnlyTheKeysOfACallThatWereReadWholeGo) {
  ReadMovesRig rig("mixed", /*read_moves=*/true);
  ASSERT_TRUE(rig.Ready());
  ASSERT_TRUE(rig.PutInPieces("mixed-a", 2));
  ASSERT_TRUE(rig.PutInPieces("mixed-b", 3));
  unsigned char* dst = rig.bytes + 40000;
  // One call: all of "mixed-a" (two ranges, given out of order), half of
  // "mixed-b", and a key the store does not have.
  const std::vector<std::vector<uintptr_t>> ptrs{
      {reinterpret_cast<uintptr_t>(dst + 32), reinterpret_cast<uintptr_t>(dst)},
      {reinterpret_cast<uintptr_t>(dst + 128)},
      {reinterpret_cast<uintptr_t>(dst + 256)}};
  EXPECT_EQ(rig.client->BatchGetRanges({"mixed-a", "mixed-b", "mixed-missing"}, ptrs,
                                       {{32, 32}, {32}, {64}}, {{32, 0}, {0}, {0}}),
            (std::vector<bool>{true, true, false}));
  for (size_t i = 0; i < ReadMovesRig::kObject; ++i) {
    EXPECT_EQ(dst[i], ReadMovesRig::ByteOf(2, i)) << "byte " << i;
  }
  EXPECT_EQ(rig.client->BatchExists({"mixed-a", "mixed-b"}), (std::vector<bool>{false, true}));
}

TEST(StandaloneShmIpcTest, WithReadMovesAPlainGetOfTheWholeObjectMovesItToo) {
  ReadMovesRig rig("plain", /*read_moves=*/true);
  ASSERT_TRUE(rig.Ready());
  ASSERT_TRUE(rig.PutInPieces("plain-a", 4));
  ASSERT_TRUE(rig.PutInPieces("plain-b", 5));
  unsigned char* dst = rig.bytes + 40000;
  ASSERT_TRUE(rig.client->Get("plain-a", reinterpret_cast<uintptr_t>(dst), ReadMovesRig::kObject));
  for (size_t i = 0; i < ReadMovesRig::kObject; ++i) EXPECT_EQ(dst[i], ReadMovesRig::ByteOf(4, i));
  EXPECT_FALSE(rig.client->Exists("plain-a"));
  ASSERT_EQ(rig.client->BatchGet({"plain-b"}, {reinterpret_cast<uintptr_t>(dst + 128)},
                                 {ReadMovesRig::kObject}),
            std::vector<bool>({true}));
  EXPECT_FALSE(rig.client->Exists("plain-b"));
}

// Off, the default: reading a key whole leaves it where it is.
TEST(StandaloneShmIpcTest, WithoutReadMovesAKeyReadWholeStays) {
  ReadMovesRig rig("off", /*read_moves=*/false);
  ASSERT_TRUE(rig.Ready());
  ASSERT_TRUE(rig.PutInPieces("kept", 6));
  ASSERT_TRUE(rig.ReadPieces("kept", 6, 0, 3));
  EXPECT_TRUE(rig.client->Exists("kept"));
  unsigned char* dst = rig.bytes + 40000;
  ASSERT_TRUE(rig.client->Get("kept", reinterpret_cast<uintptr_t>(dst), ReadMovesRig::kObject));
  EXPECT_TRUE(rig.client->Exists("kept"));
}

}  // namespace
}  // namespace mori::umbp
