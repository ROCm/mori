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

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mori/application/utils/cpu_affinity.hpp"
#include "umbp.grpc.pb.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/host_registration.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/pool_client.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/umbp_client.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {

namespace {

// GPU-labelled test buffers are ordinary host memory; copies need no GPU runtime.
class HostTestEngine : public TransferEngine {
 public:
  const char* Name() const override { return "HostTestEngine"; }
  TransferRef RegisterMemory(void* ptr, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(ptr, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return src.HasHostPtr() && dst.HasHostPtr();
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return MakePairPlanBuilder(*this, [](TransferPlan* plan, const TransferItem& item) {
      AppendSegment(plan, item.src_offset, item.dst_offset, item.size, item.tag);
    });
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    return copies_.Submit(std::move(plans));
  }

 private:
  LocalCopyEngine copies_;
};

class GatherTestPlatform : public PoolPlatform {
 public:
  explicit GatherTestPlatform(bool copied) : copied_(copied), inner_(MakePoolPlatform({})) {}
  Engines CreateTransferEngine(const PoolClientConfig&,
                               const std::vector<BackendInstanceConfig>&) override {
    return {std::make_unique<HostTestEngine>(), nullptr};
  }
  std::unique_ptr<MediumBackend> CreateBackend(const BackendInstanceConfig& config,
                                               uint64_t page_size,
                                               const PoolClientConfig& pool) override {
    return inner_->CreateBackend(config, page_size, pool);
  }
  TransferRef LocalUserBytes(void* ptr, size_t size, const TransferRef& registered) const override {
    return TransferRef::HostBytes(ptr, size, registered.loc, registered.device);
  }
  HostBufferHandle AllocateHost(size_t size, const HostBufferOptions& options) override {
    return inner_->AllocateHost(size, options);
  }
  void FreeHost(HostBufferHandle& buffer) override { inner_->FreeHost(buffer); }
  std::optional<bool> CopyPagedRanges(const MediumBackend&, std::vector<size_t>& candidates,
                                      const std::vector<ResolvedEntry>&,
                                      const std::vector<std::vector<void*>>&,
                                      const std::vector<std::vector<size_t>>&,
                                      const std::vector<std::vector<size_t>>&, int,
                                      double*) override {
    candidates.resize(1);  // Only the first key is attempted by fused gather.
    return copied_;
  }

 private:
  bool copied_;
  std::shared_ptr<PoolPlatform> inner_;
};

// Real client and gRPC transports, with only the remote services controlled.
// Three stalled peers used to consume three independent two-second deadlines.
class RefreshPeer final : public ::umbp::UMBPPeer::Service {
 public:
  std::atomic<bool> stall{false};
  std::atomic<bool> malformed{false};
  std::atomic<int> calls{0};
  std::atomic<int> max_keys{0};
  std::atomic<int> handshakes{0};
  grpc::Status GetPeerInfo(grpc::ServerContext*, const ::umbp::GetPeerInfoRequest*,
                           ::umbp::GetPeerInfoResponse*) override {
    ++handshakes;
    return grpc::Status::OK;
  }
  grpc::Status RefreshKeys(grpc::ServerContext* ctx, const ::umbp::RefreshKeysRequest* req,
                           ::umbp::RefreshKeysResponse* resp) override {
    ++calls;
    int old = max_keys.load();
    while (old < req->keys_size() && !max_keys.compare_exchange_weak(old, req->keys_size())) {
    }
    if (stall) {
      const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!ctx->IsCancelled() && std::chrono::steady_clock::now() < stop)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      return {grpc::StatusCode::DEADLINE_EXCEEDED, "injected stall"};
    }
    if (!malformed)
      for (const auto& key : req->keys()) resp->add_held(key.find("missing") == std::string::npos);
    return grpc::Status::OK;
  }
};

struct RefreshServer {
  std::unique_ptr<grpc::Server> server;
  std::string address;
  explicit RefreshServer(grpc::Service* service) {
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(service);
    server = builder.BuildAndStart();
    address = "127.0.0.1:" + std::to_string(port);
    EXPECT_NE(server, nullptr);
  }
  ~RefreshServer() {
    if (server) {
      server->Shutdown();
      server->Wait();
    }
  }
};

class RefreshMaster final : public ::umbp::UMBPMaster::Service {
 public:
  std::vector<std::string> peers;
  std::atomic<bool> stall{false};
  grpc::Status RegisterClient(grpc::ServerContext*, const ::umbp::RegisterClientRequest*,
                              ::umbp::RegisterClientResponse* resp) override {
    resp->set_heartbeat_interval_ms(100000);
    return grpc::Status::OK;
  }
  grpc::Status UnregisterClient(grpc::ServerContext*, const ::umbp::UnregisterClientRequest*,
                                ::umbp::UnregisterClientResponse*) override {
    return grpc::Status::OK;
  }
  grpc::Status BatchRouteGet(grpc::ServerContext* ctx, const ::umbp::BatchRouteGetRequest* req,
                             ::umbp::BatchRouteGetResponse* resp) override {
    if (stall) {
      const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!ctx->IsCancelled() && std::chrono::steady_clock::now() < stop)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      return {grpc::StatusCode::DEADLINE_EXCEEDED, "injected master stall"};
    }
    for (size_t i = 0; i < peers.size(); ++i) {
      auto* node = resp->add_nodes();
      node->set_node_id("peer-" + std::to_string(i));
      node->set_peer_address(peers[i]);
    }
    for (const auto& key : req->keys()) {
      resp->add_node_ref(1 + (key[0] - '0') % peers.size());
      resp->add_tier(::umbp::TIER_DRAM);
      resp->add_size(32);
    }
    return grpc::Status::OK;
  }
};

class RefreshTestClient {
 public:
  explicit RefreshTestClient(const std::string& master) {
    PoolClientConfig config;
    config.dram_page_size = 4096;
    config.dram.buffer_sizes = {4 * config.dram_page_size};
    config.master_config.master_address = master;
    config.master_config.node_id = "reader";
    config.master_config.auto_heartbeat = false;
    client = std::make_unique<PoolClient>(config, std::make_shared<GatherTestPlatform>(false));
    EXPECT_TRUE(client->Init());
  }
  std::unique_ptr<PoolClient> client;
};

TEST(PoolClientRangesUnit, RefreshSharesOneDeadlineAcrossStalledPeersAndKeepsHealthyAnswers) {
  RefreshPeer peers[4];
  RefreshMaster master;
  std::vector<std::unique_ptr<RefreshServer>> servers;
  for (int i = 0; i < 4; ++i) {
    peers[i].stall = i < 3;
    servers.push_back(std::make_unique<RefreshServer>(&peers[i]));
    master.peers.push_back(servers.back()->address);
  }
  RefreshServer routing(&master);
  RefreshTestClient c(routing.address);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(c.client->BatchRefresh({"0/a", "1/b", "2/c", "3/present", "3/missing"}),
            (std::vector<bool>{false, false, false, true, false}));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(3500));
  for (const auto& peer : peers) {
    EXPECT_EQ(peer.calls, 1);
    EXPECT_EQ(peer.handshakes, 0);
  }
}

TEST(PoolClientRangesUnit, RefreshBudgetAlsoBoundsAnUnresponsiveMaster) {
  RefreshMaster master;
  master.stall = true;
  RefreshServer routing(&master);
  RefreshTestClient c(routing.address);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(c.client->BatchRefresh({"0/a"}), std::vector<bool>{false});
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(3500));
}

TEST(PoolClientRangesUnit, RefreshChunksLargeBatchesAndRejectsMalformedAnswers) {
  RefreshPeer peer;
  RefreshServer serving(&peer);
  RefreshMaster master;
  master.peers = {serving.address};
  RefreshServer routing(&master);
  RefreshTestClient c(routing.address);
  std::vector<std::string> keys;
  for (int i = 0; i < 600; ++i) keys.push_back("0/" + std::to_string(i));
  EXPECT_EQ(c.client->BatchRefresh(keys), std::vector<bool>(keys.size(), true));
  EXPECT_EQ(peer.calls, 3);
  EXPECT_LE(peer.max_keys, 256);
  peer.malformed = true;
  EXPECT_EQ(c.client->BatchRefresh({"0/a", "0/b"}), (std::vector<bool>{false, false}));
}

TEST(PoolClientRangesUnit, FusedCopyDoesNotSkipUnattemptedKey) {
  for (bool copied : {false, true}) {
    PoolClientConfig config;
    config.dram_page_size = 4096;
    config.dram.buffer_sizes = {4 * config.dram_page_size};
    PoolClient client(config, std::make_shared<GatherTestPlatform>(copied));
    ASSERT_TRUE(client.Init());
    std::vector<char> source(32, 0x2b), fused(32, 0), fallback(32, 0);
    ASSERT_TRUE(client.Put("fused", source.data(), source.size()));
    ASSERT_TRUE(client.Put("fallback", source.data(), source.size()));
    for (auto* output : {&fused, &fallback})
      ASSERT_TRUE(client.RegisterMemory(output->data(), output->size(),
                                        mori::io::MemoryLocationType::GPU, 0));
    EXPECT_EQ(client.BatchGetRanges({"fused", "fallback"}, {{fused.data()}, {fallback.data()}},
                                    {{32}, {32}}, {{0}, {0}}),
              (std::vector<bool>{copied, true}));
    EXPECT_EQ(fallback, source);
  }
}

// Keep a real PoolClient reservation pending while another caller attempts
// the local recovery path used by BackingStore::WriteCopy.
struct PendingWriteGate {
  std::promise<void> entered, release;
  std::shared_future<void> released = release.get_future().share();
  bool fail = false;
  unsigned copies = 0;
};

class PendingWriteEngine final : public HostTestEngine {
 public:
  explicit PendingWriteEngine(std::shared_ptr<PendingWriteGate> gate) : gate_(std::move(gate)) {}
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    if (++gate_->copies == 1) {
      gate_->entered.set_value();
      gate_->released.wait();
      if (gate_->fail) {
        class Failed final : public TransferHandle {
         public:
          explicit Failed(std::vector<TransferPlan> plans) : plans_(std::move(plans)) {}
          void Wait(std::vector<TransferFailure>* failures) override {
            for (const auto& plan : plans_)
              failures->push_back({plan.tags, 1, "injected write failure", "test"});
          }

         private:
          std::vector<TransferPlan> plans_;
        };
        return std::make_unique<Failed>(std::move(plans));
      }
    }
    return HostTestEngine::Submit(std::move(plans));
  }

 private:
  std::shared_ptr<PendingWriteGate> gate_;
};

class PendingWritePlatform final : public GatherTestPlatform {
 public:
  PendingWritePlatform() : GatherTestPlatform(false) {}
  std::shared_ptr<PendingWriteGate> gate = std::make_shared<PendingWriteGate>();
  Engines CreateTransferEngine(const PoolClientConfig&,
                               const std::vector<BackendInstanceConfig>&) override {
    return {std::make_unique<PendingWriteEngine>(gate), nullptr};
  }
};

TEST(PoolClientRangesUnit, RecoveryRequiresACommittedCopyInsteadOfAcceptingPendingWrites) {
  for (bool fail : {false, true}) {
    SCOPED_TRACE(fail ? "first writer aborts" : "first writer commits");
    PoolClientConfig config;
    config.dram_page_size = 4096;
    config.dram.buffer_sizes = {4 * config.dram_page_size};
    auto platform = std::make_shared<PendingWritePlatform>();
    platform->gate->fail = fail;
    PoolClient client(config, platform);
    ASSERT_TRUE(client.Init());
    std::vector<char> source(32, 'a'), output(32, 0);
    auto first = std::async(std::launch::async, [&] {
      return client.BatchPutRanges({"a"}, {32}, {{source.data()}}, {{32}}, {{0}});
    });
    // Release before joining the future even when an assertion fails.
    struct Release {
      std::promise<void>& gate;
      bool done = false;
      void Run() {
        if (!std::exchange(done, true)) gate.set_value();
      }
      ~Release() { Run(); }
    } release{platform->gate->release};
    ASSERT_EQ(platform->gate->entered.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_EQ(client.BatchRefresh({"a"}), std::vector<bool>{false});
    EXPECT_EQ(client.BatchPutRangesHere({"a"}, {32}, {{source.data()}}, {{32}}, {{0}}),
              std::vector<bool>{false});
    release.Run();
    EXPECT_EQ(first.get(), std::vector<bool>{!fail});
    EXPECT_EQ(client.BatchRefresh({"a"}), std::vector<bool>{!fail});
    // Retrying succeeds after either completion, and a committed duplicate
    // needs no additional copy.
    EXPECT_EQ(client.BatchPutRangesHere({"a"}, {32}, {{source.data()}}, {{32}}, {{0}}),
              std::vector<bool>{true});
    EXPECT_EQ(platform->gate->copies, fail ? 2u : 1u);
    ASSERT_TRUE(client.Get("a", output.data(), output.size()));
    EXPECT_EQ(output, source);
  }
}

// Simulate file reads on the CPU. The file handle points to the one page
// backing this test value. Its normal page hold keeps the bytes alive.
struct FileRefBackend final : PageBackend {
  using PageBackend::PageBackend;
  std::atomic<int> busy{0}, file_refs{0}, paged{0};
  std::atomic<bool> fail{false};

  std::vector<ResolvedEntry> BatchResolve(const std::vector<std::string>& keys, bool descs,
                                          bool files, ResolveReader reader,
                                          const std::vector<ObjectExtent>* extents) override {
    auto out = PageBackend::BatchResolve(keys, descs, false, reader, extents);
    for (auto& entry : out) {
      if (!entry.found) continue;
      if (files) {
        const auto page = entry.pages.at(0);
        auto* base = static_cast<char*>(BufferRef(page.buffer_index).host_ptr);
        entry.file_ref = TransferRef::File(STDIN_FILENO, 0, entry.size,
                                           base + page.page_index * entry.page_size);
        entry.pages.clear();
        ++file_refs;
      } else if (fail || busy > 0) {
        entry = {};
        entry.outcome = fail ? ResolveOutcome::kFailed : ResolveOutcome::kBusy;
        if (!fail) --busy;
      } else {
        ++paged;
      }
    }
    return out;
  }
};

struct FileRefTestEngine final : HostTestEngine {
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return (src.IsFile() || src.HasHostPtr()) && dst.HasHostPtr();
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    for (auto& plan : plans) {
      if (!plan.src.IsFile()) continue;
      EXPECT_EQ(plan.dst.loc, mori::io::MemoryLocationType::GPU);
      plan.src = TransferRef::HostBytes(plan.src.gds_handle, plan.src.size);
    }
    return HostTestEngine::Submit(std::move(plans));
  }
};

struct FileRefPlatform final : GatherTestPlatform {
  FileRefPlatform() : GatherTestPlatform(false) {}
  FileRefBackend* backend = nullptr;
  Engines CreateTransferEngine(const PoolClientConfig&,
                               const std::vector<BackendInstanceConfig>&) override {
    return {std::make_unique<FileRefTestEngine>(), nullptr};
  }
  std::unique_ptr<MediumBackend> CreateBackend(const BackendInstanceConfig&, uint64_t page_size,
                                               const PoolClientConfig& pool) override {
    PageBackend::OwnershipConfig ownership;
    ownership.buffer_sizes.assign(pool.dram.buffer_sizes.begin(), pool.dram.buffer_sizes.end());
    auto made =
        std::make_unique<FileRefBackend>(TierType::DRAM, page_size, ownership,
                                         std::chrono::seconds(30), std::chrono::milliseconds(1));
    backend = made.get();
    return made;
  }
};

TEST(PoolClientRulesUnit, AFileRefItsReaderCannotReadThroughIsNotCountedAsARead) {
  PoolClientConfig config;
  config.dram_page_size = 4096;
  config.dram.buffer_sizes = {8 * config.dram_page_size};
  auto platform = std::make_shared<FileRefPlatform>();
  PoolClient client(config, platform);
  ASSERT_TRUE(client.Init());
  auto* backend = platform->backend;
  ASSERT_NE(backend, nullptr);
  const std::vector<char> a(32, 'a'), b(32, 'b');
  const KeyClasses classes{"kv", {4}, {}};
  ASSERT_EQ(client.BatchPut({"a", "b"}, {a.data(), b.data()}, {32, 32}, &classes),
            (std::vector<bool>{true, true}));
  const auto reads = [&] {
    const std::string state = client.GetPoolRulesState();
    std::smatch found;
    const std::regex field(R"("reads"\s*:\s*([0-9]+))");
    return std::regex_search(state, found, field) ? std::stoi(found[1]) : -1;
  };
  ASSERT_EQ(reads(), 0);

  // In one batch, only the host destination needs a second resolve for pages.
  std::vector<char> device(32), host(32);
  ASSERT_TRUE(client.RegisterMemory(device.data(), 32, mori::io::MemoryLocationType::GPU, 0));
  ASSERT_EQ(client.BatchGet({"a", "b"}, {device.data(), host.data()}, {32, 32}),
            (std::vector<bool>{true, true}));
  EXPECT_EQ(device, a);
  EXPECT_EQ(host, b);
  EXPECT_EQ(backend->file_refs.load(), 2);
  EXPECT_EQ(backend->paged.load(), 1);
  EXPECT_EQ(reads(), 2);

  backend->busy = 3;
  std::fill(host.begin(), host.end(), 0);
  ASSERT_TRUE(client.Get("b", host.data(), host.size()));
  EXPECT_EQ(host, b);
  EXPECT_EQ(backend->busy.load(), 0);
  EXPECT_EQ(reads(), 3);

  backend->fail = true;
  EXPECT_FALSE(client.Get("b", host.data(), host.size()));
  EXPECT_EQ(reads(), 3);
}

}  // namespace

TEST(PoolClientNuma, RegisteredGpuWritesSteerAndCrossBufferReadsPreserveBytes) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count < 2) GTEST_SKIP() << "requires GPUs";
  std::vector<int> devices, nodes;
  for (int device = 0; device < count && devices.size() < 2; ++device) {
    int node = -1;
    mori::application::detail::GpuLocalCpuList(device, node);
    if (node >= 0 && (nodes.empty() || node != nodes.front())) {
      devices.push_back(device);
      nodes.push_back(node);
    }
  }
  if (devices.size() < 2) GTEST_SKIP() << "requires GPUs on different NUMA nodes";
  PoolClientConfig cfg;
  cfg.master_config.node_id = "numa-roundtrip";
  cfg.master_config.node_address = "127.0.0.1";
  cfg.io_engine.port = 0;
  cfg.auto_peer_service_port = true;
  cfg.dram_page_size = 4096;
  cfg.dram.buffer_sizes = {20 * 4096, 16 * 4096};
  cfg.dram.numa_nodes = nodes;
  // Check logical buffer steering and byte transfers even when a container
  // denies mbind. Physical placement and strict failures are tested separately
  // in test_page_backend; keep the default best-effort policy here.
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  auto* backend = client.Backends().Get(TierType::DRAM);
  ASSERT_NE(backend, nullptr);
  for (int object = 0; object < 3; ++object) {
    const int device = devices[object == 0 ? 0 : 1];
    ASSERT_EQ(hipSetDevice(device), hipSuccess);
    const size_t bytes = (object < 2 ? 12 : 8) * 4096;
    const std::string key = "numa-" + std::to_string(object);
    void* gpu = nullptr;
    ASSERT_EQ(hipMalloc(&gpu, bytes), hipSuccess);
    std::unique_ptr<void, decltype(&hipFree)> allocation(gpu, hipFree);
    const std::vector<char> expected(bytes, static_cast<char>(0x31 + object));
    ASSERT_EQ(hipMemcpy(gpu, expected.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_TRUE(client.RegisterMemory(gpu, bytes, mori::io::MemoryLocationType::GPU, device,
                                      MemoryRegistration::kLocalCopyOnly));
    if (object == 0) {
      ASSERT_TRUE(client.Put(key, gpu, bytes));
    } else {
      ASSERT_EQ(client.BatchPutRanges({key}, {bytes}, {{gpu}}, {{bytes}}, {{0}}),
                std::vector<bool>{true});
    }
    const auto resolved = backend->BatchResolve({key}, false).front();
    ASSERT_TRUE(resolved.found);
    for (size_t page = 0; page < resolved.pages.size(); ++page) {
      EXPECT_EQ(resolved.pages[page].buffer_index,
                object == 0 ? 0u : (object == 1 || page < 4 ? 1u : 0u));
    }
    ASSERT_EQ(hipMemset(gpu, 0xa5, bytes), hipSuccess);
    ASSERT_EQ(client.BatchGetRanges({key}, {{gpu}}, {{bytes}}, {{0}}), std::vector<bool>{true});
    std::vector<char> actual(bytes);
    ASSERT_EQ(hipMemcpy(actual.data(), gpu, bytes, hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    client.DeregisterMemory(gpu);
  }
  client.Shutdown();
}

// Whole-object Put/BatchPut take the ExecuteBatchPutPlan path, not the ranged
// one. The second node's writer goes first so that an unsteered allocation
// (buffer 0, the no-preference order) cannot pass.
TEST(PoolClientNuma, WholeObjectPutsSteerToWriterBuffer) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count < 2) GTEST_SKIP() << "requires GPUs";
  std::vector<int> devices, nodes;
  for (int device = 0; device < count && devices.size() < 2; ++device) {
    int node = -1;
    mori::application::detail::GpuLocalCpuList(device, node);
    if (node >= 0 && (nodes.empty() || node != nodes.front())) {
      devices.push_back(device);
      nodes.push_back(node);
    }
  }
  if (devices.size() < 2) GTEST_SKIP() << "requires GPUs on different NUMA nodes";
  PoolClientConfig cfg;
  cfg.master_config.node_id = "numa-whole-object";
  cfg.master_config.node_address = "127.0.0.1";
  cfg.io_engine.port = 0;
  cfg.auto_peer_service_port = true;
  cfg.dram_page_size = 4096;
  cfg.dram.buffer_sizes = {16 * 4096, 16 * 4096};
  cfg.dram.numa_nodes = nodes;
  PoolClient client(cfg);
  ASSERT_TRUE(client.Init());
  auto* backend = client.Backends().Get(TierType::DRAM);
  ASSERT_NE(backend, nullptr);
  constexpr size_t kObject = 3 * 4096;
  for (const size_t writer : {size_t{1}, size_t{0}}) {
    ASSERT_EQ(hipSetDevice(devices[writer]), hipSuccess);
    void* gpu = nullptr;
    ASSERT_EQ(hipMalloc(&gpu, 3 * kObject), hipSuccess);
    std::unique_ptr<void, decltype(&hipFree)> allocation(gpu, hipFree);
    std::vector<char> expected(3 * kObject);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<char>(i * 7 + writer);
    ASSERT_EQ(hipMemcpy(gpu, expected.data(), expected.size(), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_TRUE(client.RegisterMemory(gpu, 3 * kObject, mori::io::MemoryLocationType::GPU,
                                      devices[writer], MemoryRegistration::kLocalCopyOnly));
    char* base = static_cast<char*>(gpu);
    const std::string prefix = "whole-" + std::to_string(writer) + "-";
    const std::vector<std::string> keys{prefix + "a", prefix + "b", prefix + "c"};
    ASSERT_TRUE(client.Put(keys[0], base, kObject));
    ASSERT_EQ(client.BatchPut({keys[1], keys[2]}, {base + kObject, base + 2 * kObject},
                              {kObject, kObject}),
              (std::vector<bool>{true, true}));
    for (const auto& key : keys) {
      const auto resolved = backend->BatchResolve({key}, false).front();
      ASSERT_TRUE(resolved.found) << key;
      for (const auto& page : resolved.pages) EXPECT_EQ(page.buffer_index, writer) << key;
    }
    ASSERT_EQ(hipMemset(gpu, 0x5a, 3 * kObject), hipSuccess);
    ASSERT_EQ(client.BatchGet(keys, {base, base + kObject, base + 2 * kObject},
                              {kObject, kObject, kObject}),
              (std::vector<bool>{true, true, true}));
    std::vector<char> actual(3 * kObject);
    ASSERT_EQ(hipMemcpy(actual.data(), gpu, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    client.DeregisterMemory(gpu);
  }
  client.Shutdown();
}
namespace {

constexpr size_t kPageSize = 4096;
constexpr size_t kObjectSize = 2 * kPageSize;
constexpr size_t kCallerCapacity = 16 * kPageSize;
constexpr size_t kTargetCapacity = 256 * kPageSize;
constexpr size_t kScratchSize = kObjectSize;  // Forces one object per sub-batch.

// The kernel dereferences the tier directly, so it needs the host region
// registered for GPU access; without it the client uses the copy engine.
bool GatherPathAvailable() {
  static const bool available = [] {
    std::vector<char> probe(64 * 1024);
    return HostTierRegistration(probe.data(), probe.size()).GatherableOn(0);
  }();
  return available;
}

bool WaitForExists(PoolClient* client, const std::string& key) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (client->Exists(key)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  return client->Exists(key);
}

bool WaitForExists(IUMBPClient* client, const std::string& key) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto found = client->BatchExists({key});
    if (found.size() == 1 && found[0]) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  const auto found = client->BatchExists({key});
  return found.size() == 1 && found[0];
}

class PoolClientRangesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    MasterServerConfig master_cfg;
    master_cfg.listen_address = "0.0.0.0:0";
    // The registry derives a 2 s client heartbeat from this TTL: short enough
    // for normal publication tests, while the 12 s expiry window keeps a stopped
    // caller alive through the stale-self assertion.
    master_cfg.registry_config.heartbeat_ttl = std::chrono::seconds(4);
    master_ = std::make_unique<MasterServer>(std::move(master_cfg));
    master_thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 100 && master_->GetBoundPort() == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_NE(master_->GetBoundPort(), 0);
    master_address_ = "localhost:" + std::to_string(master_->GetBoundPort());

    caller_get_scratch_.resize(kScratchSize);
    caller_put_scratch_.resize(kScratchSize);
    target_get_scratch_.resize(kScratchSize);
    target_put_scratch_.resize(kScratchSize);
    caller_ =
        MakeClient("ranges-caller", kCallerCapacity, caller_get_scratch_, caller_put_scratch_);
    target_ =
        MakeClient("ranges-target", kTargetCapacity, target_get_scratch_, target_put_scratch_);
  }

  void TearDown() override {
    if (caller_) caller_->Shutdown();
    if (target_) target_->Shutdown();
    caller_.reset();
    target_.reset();
    if (master_) master_->Shutdown();
    if (master_thread_.joinable()) master_thread_.join();
    master_.reset();
  }

  std::unique_ptr<PoolClient> MakeClient(const std::string& node_id, size_t dram_capacity,
                                         std::vector<char>& get_scratch,
                                         std::vector<char>& put_scratch,
                                         bool locality_prefetch = true,
                                         bool remote_single_flight = true) {
    PoolClientConfig cfg;
    cfg.master_config.node_id = node_id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = master_address_;
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    // A peer service is required for the node to register a peer_address and
    // serve remote AllocateSlot/CommitSlot RPCs; without one, remote access
    // fails with "peer service connection unavailable".  Let gRPC choose the
    // port: probing for a free one and closing the socket before PoolClient
    // binds it races with everything else on a shared CI host.
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPageSize;
    // Smaller than one object: ranged remote I/O can pass only through the
    // registered arena's zero-copy descriptor, never the legacy staging path.
    cfg.staging_buffer_size = 1024;
    cfg.dram.buffer_sizes = {dram_capacity};
    // Separate GET and PUT arenas so remote ranged get/put run concurrently.
    cfg.ranged_get_scratch = {{get_scratch.data(), get_scratch.size()}};
    cfg.ranged_put_scratch = {{put_scratch.data(), put_scratch.size()}};
    cfg.cache_remote_fetches = false;
    cfg.ranged_locality_prefetch = locality_prefetch;
    cfg.remote_single_flight = remote_single_flight;
    auto client = std::make_unique<PoolClient>(std::move(cfg));
    EXPECT_TRUE(client->Init());
    EXPECT_TRUE(client->RegisterMemory(get_scratch.data(), get_scratch.size()));
    EXPECT_TRUE(client->RegisterMemory(put_scratch.data(), put_scratch.size()));
    return client;
  }

  // MakeClient with its arenas laid out by NUMA node instead: one GET and one PUT
  // buffer per entry of `nodes`, in that order, and no locality prefetch, so every
  // read of a remote key goes through an arena.
  std::unique_ptr<PoolClient> MakeNumaArenaClient(const std::string& node_id,
                                                  const std::vector<int>& nodes,
                                                  std::vector<std::vector<char>>& get_arenas,
                                                  std::vector<std::vector<char>>& put_arenas) {
    PoolClientConfig cfg;
    cfg.master_config.node_id = node_id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = master_address_;
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPageSize;
    cfg.staging_buffer_size = 1024;
    cfg.dram.buffer_sizes = {kCallerCapacity};
    for (size_t i = 0; i < nodes.size(); ++i) {
      cfg.ranged_get_scratch.push_back({get_arenas[i].data(), get_arenas[i].size(), nodes[i], 1});
      cfg.ranged_put_scratch.push_back({put_arenas[i].data(), put_arenas[i].size(), nodes[i], 1});
    }
    cfg.cache_remote_fetches = false;
    cfg.ranged_locality_prefetch = false;
    auto client = std::make_unique<PoolClient>(std::move(cfg));
    EXPECT_TRUE(client->Init());
    for (auto* arenas : {&get_arenas, &put_arenas}) {
      for (auto& arena : *arenas) EXPECT_TRUE(client->RegisterMemory(arena.data(), arena.size()));
    }
    return client;
  }

  // A full DistributedClient (not the bare PoolClient the other cases drive),
  // because the opt-in this asserts lives in DistributedClient's constructor
  // and in SupportsRangedIO(), neither of which PoolClient sees.
  UMBPConfig DistributedConfig(const std::string& node_id, size_t ranged_scratch_size) {
    UMBPConfig config;
    config.dram.capacity_bytes = 4 * kTargetCapacity;
    config.dram.use_hugepages = false;
    config.ssd.enabled = false;

    UMBPDistributedConfig distributed;
    distributed.master_config.node_id = node_id;
    distributed.master_config.node_address = "127.0.0.1";
    distributed.master_config.master_address = master_address_;
    distributed.io_engine.host = "0.0.0.0";
    distributed.io_engine.port = 0;
    distributed.auto_peer_service_port = true;
    distributed.dram_page_size = kPageSize;
    distributed.staging_buffer_size = 4 * kObjectSize;
    distributed.ranged_scratch_size = ranged_scratch_size;
    distributed.cache_remote_fetches = false;
    config.distributed = std::move(distributed);
    return config;
  }

  // Publish a replica on one specific node, bypassing RoutePut's de-duplication
  // so two nodes can hold the same key. Writes through the backend's published
  // endpoint rather than a caller-owned buffer, since the medium owns its pool.
  void PutLocalReplica(PoolClient* client, const std::string& key,
                       const std::vector<char>& object) {
    auto* backend = client->Backends().Get(TierType::DRAM);
    ASSERT_NE(backend, nullptr);
    auto allocated = backend->BatchAllocate({AllocateRequest{key, object.size()}}).front();
    ASSERT_EQ(allocated.outcome, AllocateOutcome::kSuccessAllocated);

    size_t copied = 0;
    for (const auto& page : allocated.pages) {
      TransferRef buf = backend->BufferRef(page.buffer_index);
      ASSERT_TRUE(buf.HasHostPtr());
      const size_t bytes = std::min(kPageSize, object.size() - copied);
      const size_t offset = static_cast<size_t>(page.page_index) * kPageSize;
      ASSERT_LE(offset + bytes, buf.size);
      std::memcpy(static_cast<char*>(buf.host_ptr) + offset, object.data() + copied, bytes);
      copied += bytes;
    }
    ASSERT_EQ(copied, object.size());

    auto committed = backend->BatchCommit({CommitRequest{allocated.slot_id, key}}).front();
    ASSERT_TRUE(committed.success);
    ASSERT_EQ(committed.bytes_committed, object.size());
  }

  // Publish `object` on the target only, so the caller's sole route to it is
  // remote.  PutLocalReplica writes the target's medium directly, which is what
  // keeps a copy off the caller.
  void SeedRemoteObject(const std::string& key, const std::vector<char>& object) {
    PutLocalReplica(target_.get(), key, object);
    target_->Master().FlushHeartbeat();
    caller_->Master().FlushHeartbeat();
    ASSERT_TRUE(WaitForExists(caller_.get(), key));
  }

  // Is `key` readable from this node's own medium?  The same question phase 1
  // of BatchGetRanges asks, and therefore the thing that decides whether a
  // later read goes remote.
  static bool LocallyResident(PoolClient* client, const std::string& key) {
    auto* backend = client->Backends().Get(client->Medium());
    return backend != nullptr &&
           backend->BatchResolve({key}, /*include_descs=*/false).front().found;
  }

  static bool WaitLocallyResident(PoolClient* client, const std::string& key,
                                  std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (LocallyResident(client, key)) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return LocallyResident(client, key);
  }

  // Two DRAM instances under a tiered policy whose entry tier is the SECOND
  // one registered, so selecting by TierType and asking the policy disagree.
  std::unique_ptr<PoolClient> MakeTieredClient(const std::string& node_id) {
    PoolClientConfig cfg;
    cfg.master_config.node_id = node_id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = master_address_;
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPageSize;
    cfg.staging_buffer_size = 1024;
    tiered_get_scratch_.resize(kScratchSize);
    tiered_put_scratch_.resize(kScratchSize);
    cfg.ranged_get_scratch = {{tiered_get_scratch_.data(), tiered_get_scratch_.size()}};
    cfg.ranged_put_scratch = {{tiered_put_scratch_.data(), tiered_put_scratch_.size()}};
    cfg.cache_remote_fetches = false;

    BackendInstanceConfig cold;
    cold.name = "cold";
    cold.tier = TierType::DRAM;
    cold.dram.buffer_sizes = {kTargetCapacity};
    BackendInstanceConfig hot = cold;
    hot.name = "hot";
    cfg.backends = {cold, hot};

    cfg.placement_policy = PoolPlacementPolicy::TIERED;
    LogicalTierConfig hot_tier;
    hot_tier.name = "hot";
    hot_tier.members = {{"hot", 1}};
    hot_tier.entry = true;
    hot_tier.offload_to = {"cold"};
    LogicalTierConfig cold_tier;
    cold_tier.name = "cold";
    cold_tier.members = {{"cold", 1}};
    cfg.logical_tiers = {hot_tier, cold_tier};

    auto client = std::make_unique<PoolClient>(std::move(cfg));
    EXPECT_TRUE(client->Init());
    EXPECT_TRUE(client->RegisterMemory(tiered_get_scratch_.data(), tiered_get_scratch_.size()));
    EXPECT_TRUE(client->RegisterMemory(tiered_put_scratch_.data(), tiered_put_scratch_.size()));
    return client;
  }

  bool WaitForRoute(PoolClient* client, const std::string& key,
                    const std::unordered_set<std::string>& excludes,
                    const std::string& expected_node) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      std::vector<std::optional<RouteGetResult>> routes;
      const auto status = client->Master().BatchRouteGet({key}, excludes, &routes);
      if (status.ok() && routes.size() == 1 && routes[0].has_value() &&
          routes[0]->node_id == expected_node) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return false;
  }

  std::unique_ptr<MasterServer> master_;
  std::thread master_thread_;
  std::string master_address_;
  std::unique_ptr<PoolClient> caller_;
  std::unique_ptr<PoolClient> target_;
  std::vector<char> caller_get_scratch_;
  std::vector<char> caller_put_scratch_;
  std::vector<char> target_get_scratch_;
  std::vector<char> target_put_scratch_;
  std::vector<char> tiered_get_scratch_;
  std::vector<char> tiered_put_scratch_;
};

// ---------------------------------------------------------------------------
// Ranged I/O must go through the pool, not straight at the backend registry.
// A tiered policy shows both directions at once: the entry tier is
// deliberately not the first-registered DRAM instance, so a write that picked
// a backend by TierType lands on the wrong one, and a read that scanned the
// registry serves the bytes but leaves the pool's placement index and read
// accounting empty -- which is what makes watermark offload and
// promote-on-read inert.
// ---------------------------------------------------------------------------
TEST_F(PoolClientRangesTest, LocalRangedIoIsPlacedAndAccountedByThePool) {
  caller_->Shutdown();
  target_->Shutdown();
  auto tiered = MakeTieredClient("ranges-tiered");
  ASSERT_NE(tiered, nullptr);

  auto* cold = tiered->Backends().Get("cold");
  auto* hot = tiered->Backends().Get("hot");
  ASSERT_NE(cold, nullptr);
  ASSERT_NE(hot, nullptr);
  // Selecting by TierType would hand back "cold": it is the first DRAM entry.
  ASSERT_EQ(tiered->Backends().Get(TierType::DRAM), cold);

  const std::string key = "tiered-range-object";
  std::vector<char> head(1024, 0x41);
  std::vector<char> tail(kObjectSize - head.size(), 0x42);
  const std::vector<const void*> srcs = {head.data(), tail.data()};
  const std::vector<size_t> sizes = {head.size(), tail.size()};
  const std::vector<size_t> offsets = {0, head.size()};
  ASSERT_EQ(tiered->BatchPutRanges({key}, {kObjectSize}, {srcs}, {sizes}, {offsets}),
            std::vector<bool>({true}));

  // Placed where the policy's entry tier says, not where the routed TierType
  // would have put it.
  EXPECT_TRUE(hot->Contains(key));
  EXPECT_FALSE(cold->Contains(key));

  std::vector<char> readback(kObjectSize, 0);
  const std::vector<void*> dsts = {readback.data()};
  ASSERT_EQ(tiered->BatchGetRanges({key}, {dsts}, {{kObjectSize}}, {{0}}),
            std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(readback.data(), head.data(), head.size()), 0);
  EXPECT_EQ(std::memcmp(readback.data() + head.size(), tail.data(), tail.size()), 0);

  // Served through the pool, so the read is attributed to the logical tier
  // that held the key. A registry scan would leave this map empty.
  const auto hits = tiered->TierReadHits();
  const auto hot_hits = hits.find("hot");
  ASSERT_NE(hot_hits, hits.end());
  EXPECT_GE(hot_hits->second, 1u);

  tiered->Shutdown();
}

TEST_F(PoolClientRangesTest, RemoteRoundTripSubBatchesAndInstallsLocally) {
  constexpr size_t kKeys = 2;
  std::vector<std::string> keys = {"range-object-0", "range-object-1"};
  std::vector<std::vector<char>> objects(kKeys, std::vector<char>(kObjectSize));
  for (size_t k = 0; k < kKeys; ++k) {
    for (size_t i = 0; i < kObjectSize; ++i) {
      objects[k][i] = static_cast<char>((i * 13 + k * 37) & 0xff);
    }
  }

  std::vector<size_t> object_sizes(kKeys, kObjectSize);
  std::vector<std::vector<const void*>> put_ptrs(kKeys);
  std::vector<std::vector<size_t>> put_sizes(kKeys);
  std::vector<std::vector<size_t>> put_offsets(kKeys);
  for (size_t k = 0; k < kKeys; ++k) {
    put_ptrs[k] = {objects[k].data(), objects[k].data() + 1500, objects[k].data() + 6000};
    put_sizes[k] = {1500, 4500, kObjectSize - 6000};
    put_offsets[k] = {0, 1500, 6000};
  }

  auto put = caller_->BatchPutRanges(keys, object_sizes, put_ptrs, put_sizes, put_offsets);
  ASSERT_EQ(put.size(), kKeys);
  EXPECT_TRUE(put[0]);
  EXPECT_TRUE(put[1]);
  caller_->Master().FlushHeartbeat();
  target_->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(caller_.get(), keys[0]));
  ASSERT_TRUE(WaitForExists(caller_.get(), keys[1]));

  std::vector<std::vector<char>> out_a(kKeys, std::vector<char>(900, 0));
  std::vector<std::vector<char>> out_b(kKeys, std::vector<char>(700, 0));
  std::vector<std::vector<void*>> get_ptrs(kKeys);
  std::vector<std::vector<size_t>> get_sizes(kKeys, {900, 700});
  std::vector<std::vector<size_t>> get_offsets(kKeys, {200, 5000});
  for (size_t k = 0; k < kKeys; ++k) get_ptrs[k] = {out_a[k].data(), out_b[k].data()};

  auto first_get = caller_->BatchGetRanges(keys, get_ptrs, get_sizes, get_offsets);
  ASSERT_EQ(first_get.size(), kKeys);
  for (size_t k = 0; k < kKeys; ++k) {
    ASSERT_TRUE(first_get[k]) << "key=" << keys[k];
    EXPECT_EQ(std::memcmp(out_a[k].data(), objects[k].data() + 200, 900), 0);
    EXPECT_EQ(std::memcmp(out_b[k].data(), objects[k].data() + 5000, 700), 0);
  }

  // Reading the same ranges again must give the same bytes whichever way it is
  // served: still remotely, or locally once the background prefetch has landed.
  // Both are correct, so this asserts the payload rather than the route --
  // which route was taken is what LocalityPrefetch* below pins down.
  for (auto& v : out_a) std::fill(v.begin(), v.end(), 0);
  for (auto& v : out_b) std::fill(v.begin(), v.end(), 0);
  auto second_get = caller_->BatchGetRanges(keys, get_ptrs, get_sizes, get_offsets);
  EXPECT_EQ(second_get, std::vector<bool>({true, true}));
  for (size_t k = 0; k < kKeys; ++k) {
    EXPECT_EQ(std::memcmp(out_a[k].data(), objects[k].data() + 200, 900), 0);
    EXPECT_EQ(std::memcmp(out_b[k].data(), objects[k].data() + 5000, 700), 0);
  }
}

TEST_F(PoolClientRangesTest, LocalCopyOnlyRegistrationServesRangesAndSharesOnePlan) {
  // kLocalCopyOnly records a region without handing it to the IO engine. It
  // exists because the two halves of "register" are separable: a region that is
  // only ever a local copy endpoint has no use for an RDMA MR, but it still has
  // to be in the table -- a range that misses it is described by its own
  // address instead of its region base, so instead of every range sharing one
  // (src, dst) pair and collapsing into a single transfer plan, each range
  // becomes its own plan. That is a latency bug with no wrong answer attached,
  // which is exactly why it needs a test rather than a reviewer.
  const std::string key = "local-copy-only-ranges";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < object.size(); ++i) object[i] = static_cast<char>((i * 31 + 7) & 0xff);
  PutLocalReplica(caller_.get(), key, object);

  // One buffer, several disjoint ranges landing in it -- the layer-wise restore
  // shape, and the case the pair has to collapse for.
  std::vector<char> dst(kObjectSize, 0);
  ASSERT_TRUE(caller_->RegisterMemory(dst.data(), dst.size(), mori::io::MemoryLocationType::CPU, -1,
                                      MemoryRegistration::kLocalCopyOnly));

  // Disjoint and inside the 2-page object; the middle one straddles the page
  // boundary so the walk emits more than one fragment for a single range.
  const std::vector<size_t> sizes = {2048, 2048, 1024};
  const std::vector<size_t> offsets = {0, 3072, 6144};
  std::vector<void*> dsts;
  size_t cursor = 0;
  for (size_t bytes : sizes) {
    dsts.push_back(dst.data() + cursor);
    cursor += bytes;
  }
  ASSERT_EQ(caller_->BatchGetRanges({key}, {dsts}, {sizes}, {offsets}), std::vector<bool>({true}));

  cursor = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    EXPECT_EQ(std::memcmp(dst.data() + cursor, object.data() + offsets[i], sizes[i]), 0)
        << "range " << i << " restored the wrong bytes";
    cursor += sizes[i];
  }

  // Idempotent for a size already covered, and still refuses to silently shrink
  // a region -- same contract as the pinned path.
  EXPECT_TRUE(caller_->RegisterMemory(dst.data(), dst.size() / 2, mori::io::MemoryLocationType::CPU,
                                      -1, MemoryRegistration::kLocalCopyOnly));
  EXPECT_FALSE(caller_->RegisterMemory(dst.data(), dst.size() * 2,
                                       mori::io::MemoryLocationType::CPU, -1,
                                       MemoryRegistration::kLocalCopyOnly));
  caller_->DeregisterMemory(dst.data());
}

TEST_F(PoolClientRangesTest, InvalidRangesFailWithoutPublishing) {
  std::vector<char> src(kObjectSize, 0x5a);
  std::vector<std::string> keys = {"range-gap", "range-overlap"};
  std::vector<size_t> object_sizes = {kObjectSize, kObjectSize};
  std::vector<std::vector<const void*>> ptrs = {{src.data(), src.data() + 4096},
                                                {src.data(), src.data() + 2048}};
  std::vector<std::vector<size_t>> sizes = {{4096, 2048}, {4096, 4096}};
  std::vector<std::vector<size_t>> offsets = {{0, 6144}, {0, 2048}};
  auto result = caller_->BatchPutRanges(keys, object_sizes, ptrs, sizes, offsets);
  EXPECT_EQ(result, std::vector<bool>({false, false}));
  EXPECT_FALSE(caller_->Exists(keys[0]));
  EXPECT_FALSE(caller_->Exists(keys[1]));
}

TEST_F(PoolClientRangesTest, DistributedScratchIsExplicitlyOptedIn) {
  EXPECT_EQ(UMBPDistributedConfig{}.ranged_scratch_size, 0u);

  auto config = DistributedConfig("ranges-no-scratch", /*ranged_scratch_size=*/0);
  std::string validation_error;
  ASSERT_TRUE(config.Validate(&validation_error)) << validation_error;
  auto client = CreateUMBPClient(config);
  ASSERT_NE(client, nullptr);
  EXPECT_EQ(client->GetDeploymentMode(), UMBPDeploymentMode::Distributed);
  EXPECT_FALSE(client->SupportsRangedIO());

  const std::string key = "ordinary-io-without-ranged-scratch";
  std::vector<char> source(kObjectSize);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<char>((i * 17 + 3) & 0xff);
  }
  auto put = client->BatchPut({key}, {reinterpret_cast<uintptr_t>(source.data())}, {source.size()});
  ASSERT_EQ(put, std::vector<bool>({true}));
  ASSERT_TRUE(client->Flush());
  ASSERT_TRUE(WaitForExists(client.get(), key));

  std::vector<char> restored(source.size(), 0);
  auto get =
      client->BatchGet({key}, {reinterpret_cast<uintptr_t>(restored.data())}, {restored.size()});
  ASSERT_EQ(get, std::vector<bool>({true}));
  EXPECT_EQ(restored, source);

  // Bypassing the advertised capability remains a safe per-key failure. Use a
  // missing key so the call reaches the remote-scratch guard after its local probe.
  std::vector<char> ranged_out(16, 0);
  auto ranged = client->BatchGetRanges({"missing-without-ranged-scratch"},
                                       {{reinterpret_cast<uintptr_t>(ranged_out.data())}},
                                       {{ranged_out.size()}}, {{0}});
  EXPECT_EQ(ranged, std::vector<bool>({false}));
  client->Close();
  client.reset();

  auto opted_in_config = DistributedConfig("ranges-with-scratch", kScratchSize);
  ASSERT_TRUE(opted_in_config.Validate(&validation_error)) << validation_error;
  auto opted_in = CreateUMBPClient(opted_in_config);
  ASSERT_NE(opted_in, nullptr);
  EXPECT_TRUE(opted_in->SupportsRangedIO());
  opted_in->Close();
}

// A hugepage request the host cannot serve falls back to 4 KiB pages; the node still comes up.
TEST_F(PoolClientRangesTest, DistributedScratchHugepageRequestFallsBack) {
  auto config = DistributedConfig("ranges-scratch-fell-back", 4 * kPageSize);
  config.distributed->ranged_scratch_use_hugepages = true;
  config.distributed->ranged_scratch_hugepage_size = 3 * 1024 * 1024;  // no such hugepage size
  auto client = CreateUMBPClient(config);
  ASSERT_NE(client, nullptr);
  EXPECT_TRUE(client->SupportsRangedIO());
  client->Close();
}

// The standalone server's layout: each arena split across the NUMA nodes that have
// GPUs, one shard per GPU, and a remote ranged read round-trips through it.
TEST_F(PoolClientRangesTest, DistributedScratchLaidOutByNumaNode) {
  auto config = DistributedConfig("ranges-numa-layout", 16 * kObjectSize);
  config.distributed->ranged_scratch_numa_layout = true;
  auto client = CreateUMBPClient(config);
  ASSERT_NE(client, nullptr);
  EXPECT_TRUE(client->SupportsRangedIO());

  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 7 + 5) & 0xff);
  const std::string key = "numa-layout-remote";
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(client.get(), key));
  std::vector<char> out(4000, 0);
  ASSERT_EQ(client->BatchGetRanges({key}, {{reinterpret_cast<uintptr_t>(out.data())}},
                                   {{out.size()}}, {{100}}),
            std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(out.data(), object.data() + 100, out.size()), 0);
  client->Close();
}

TEST_F(PoolClientRangesTest, StaleSelfLocationIsExcludedBeforeRemoteFetch) {
  const std::string key = "range-stale-self";
  std::vector<char> stale_object(kObjectSize, 0x11);
  std::vector<char> remote_object(kObjectSize);
  for (size_t i = 0; i < remote_object.size(); ++i) {
    remote_object[i] = static_cast<char>((i * 29 + 7) & 0xff);
  }

  // Publish two replicas without going through RoutePut's de-duplication. The
  // caller heartbeat is then stopped before local eviction, deliberately
  // leaving its location stale at master while the target remains readable.
  PutLocalReplica(caller_.get(), key, stale_object);
  PutLocalReplica(target_.get(), key, remote_object);
  caller_->Master().FlushHeartbeat();
  target_->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForRoute(caller_.get(), key, {"ranges-target"}, "ranges-caller"));
  ASSERT_TRUE(WaitForRoute(caller_.get(), key, {"ranges-caller"}, "ranges-target"));

  caller_->Master().StopHeartbeat();
  auto evicted = caller_->Backends().Get(TierType::DRAM)->Evict({key});
  ASSERT_EQ(evicted.size(), 1u);
  ASSERT_EQ(evicted[0].bytes_freed, kObjectSize);
  ASSERT_TRUE(WaitForRoute(caller_.get(), key, {}, "ranges-caller"))
      << "master must still prefer the caller's deliberately stale location";

  std::vector<char> out_a(777, 0);
  std::vector<char> out_b(999, 0);
  auto result =
      caller_->BatchGetRanges({key}, {{out_a.data(), out_b.data()}}, {{777, 999}}, {{123, 5000}});

  ASSERT_EQ(result, std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(out_a.data(), remote_object.data() + 123, out_a.size()), 0);
  EXPECT_EQ(std::memcmp(out_b.data(), remote_object.data() + 5000, out_b.size()), 0);
}

TEST_F(PoolClientRangesTest, GpuPagedRangesPreserveBytesAndFailures) {
  if (!DeviceGatherEnabled() || !GatherPathAvailable()) GTEST_SKIP() << "gather unavailable";
  std::vector<char> source(2 * kObjectSize);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<char>(i * 43 + i / kPageSize * 11);
  const std::vector<std::string> keys = {"paged-0", "paged-1"};
  ASSERT_EQ(target_->BatchPut(keys, {source.data(), source.data() + kObjectSize},
                              {kObjectSize, kObjectSize}),
            std::vector<bool>({true, true}));
  void* gpu = nullptr;
  ASSERT_EQ(hipMalloc(&gpu, 512), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> allocation(gpu, hipFree);
  ASSERT_TRUE(target_->RegisterMemory(gpu, 512, mori::io::MemoryLocationType::GPU, 0,
                                      MemoryRegistration::kLocalCopyOnly));
  auto* dst = static_cast<char*>(gpu);
  const std::vector<std::vector<void*>> pointers = {{dst + 16, dst + 128}, {dst + 256}};
  const std::vector<std::vector<size_t>> sizes = {{64, 31}, {79}};
  const std::vector<std::vector<size_t>> offsets = {{kPageSize - 16, 19}, {kPageSize - 17}};
  std::vector<char> actual(512);
  for (bool missing : {false, true}) {
    ASSERT_EQ(hipMemset(gpu, 0x5a, 512), hipSuccess);
    const auto launches_before = DeviceGatherLaunchCount();
    ASSERT_EQ(
        target_->BatchGetRanges({keys[0], missing ? "absent" : keys[1]}, pointers, sizes, offsets),
        std::vector<bool>({true, !missing}));
    if (!missing) EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);
    std::vector<char> expected(512, 0x5a);
    std::memcpy(expected.data() + 16, source.data() + kPageSize - 16, 64);
    std::memcpy(expected.data() + 128, source.data() + 19, 31);
    if (!missing)
      std::memcpy(expected.data() + 256, source.data() + kObjectSize + kPageSize - 17, 79);
    ASSERT_EQ(hipMemcpy(actual.data(), gpu, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
  }
  ASSERT_EQ(hipMemset(gpu, 0x5a, 512), hipSuccess);
  for (const std::vector<size_t>& invalid : {std::vector<size_t>{kObjectSize - 8, 0}, {0, 4}}) {
    const auto launches_before = DeviceGatherLaunchCount();
    EXPECT_EQ(target_->BatchGetRanges({keys[0]}, {pointers[0]}, {{16, 16}}, {invalid}),
              std::vector<bool>({false}));
    EXPECT_EQ(DeviceGatherLaunchCount(), launches_before);
  }
  ASSERT_EQ(hipMemcpy(actual.data(), gpu, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, std::vector<char>(512, 0x5a));
  EXPECT_TRUE(target_->BatchGetRanges({}, {}, {}, {}).empty());
  EXPECT_EQ(target_->BatchGetRanges({keys[0]}, {{dst}}, {{}}, {{0}}), std::vector<bool>({false}));
  target_->DeregisterMemory(gpu);
}

TEST_F(PoolClientRangesTest, GpuSingleRangeUsesPagedGather) {
  if (!DeviceGatherEnabled() || !GatherPathAvailable()) GTEST_SKIP() << "gather unavailable";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  std::vector<char> source(64);
  for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<char>(i * 43);
  ASSERT_TRUE(target_->Put("single-range", source.data(), source.size()));
  void* gpu = nullptr;
  ASSERT_EQ(hipMalloc(&gpu, 128), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> allocation(gpu, hipFree);
  ASSERT_TRUE(target_->RegisterMemory(gpu, 128, mori::io::MemoryLocationType::GPU, 0,
                                      MemoryRegistration::kLocalCopyOnly));
  ASSERT_EQ(hipMemset(gpu, 0x5a, 128), hipSuccess);
  const auto before = DeviceGatherLaunchCount();
  ASSERT_EQ(target_->BatchGetRanges({"single-range"}, {{static_cast<char*>(gpu) + 16}},
                                    {{source.size()}}, {{0}}),
            std::vector<bool>{true});
  // Regular gather needs multiple fragments; only paged gather can launch here.
  const char* flag = std::getenv("UMBP_FUSED_PAGED_GATHER");
  const bool fused = flag != nullptr && std::string(flag) == "1";
  EXPECT_EQ(DeviceGatherLaunchCount(), before + (fused ? 1 : 0));
  std::vector<char> actual(128), expected(128, 0x5a);
  std::memcpy(expected.data() + 16, source.data(), source.size());
  ASSERT_EQ(hipMemcpy(actual.data(), gpu, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
  target_->DeregisterMemory(gpu);
}

TEST_F(PoolClientRangesTest, GpuRangesUseGatherKernel) {
  struct HipAllocation {
    void* ptr = nullptr;
    ~HipAllocation() {
      if (ptr) (void)hipFree(ptr);
    }
  };

  const std::vector<size_t> part_sizes = {1024, 2048, kObjectSize - 3072};
  std::vector<HipAllocation> gpu_src(part_sizes.size());
  std::vector<std::vector<char>> host_src(part_sizes.size());
  std::vector<const void*> src_ptrs;
  for (size_t i = 0; i < part_sizes.size(); ++i) {
    host_src[i].resize(part_sizes[i], static_cast<char>(0x31 + i));
    ASSERT_EQ(hipMalloc(&gpu_src[i].ptr, part_sizes[i]), hipSuccess);
    ASSERT_EQ(hipMemcpy(gpu_src[i].ptr, host_src[i].data(), part_sizes[i], hipMemcpyHostToDevice),
              hipSuccess);
    src_ptrs.push_back(gpu_src[i].ptr);
  }

  const bool gather_available = DeviceGatherEnabled() && GatherPathAvailable();
  const uint64_t launches_before = DeviceGatherLaunchCount();
  const std::vector<std::string> gpu_keys = {"gpu-range-object-0", "gpu-range-object-1"};
  auto put = target_->BatchPutRanges(gpu_keys, {kObjectSize, kObjectSize}, {src_ptrs, src_ptrs},
                                     {part_sizes, part_sizes}, {{0, 1024, 3072}, {0, 1024, 3072}});
  ASSERT_EQ(put, std::vector<bool>({true, true}));
  if (gather_available) EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);

  const std::vector<size_t> get_sizes = {600, 700, 800};
  const std::vector<size_t> get_offsets = {100, 2200, 6500};
  std::vector<HipAllocation> gpu_dst(2 * get_sizes.size());
  std::vector<std::vector<void*>> dst_ptrs(2);
  for (size_t key = 0; key < 2; ++key) {
    for (size_t i = 0; i < get_sizes.size(); ++i) {
      auto& allocation = gpu_dst[key * get_sizes.size() + i];
      ASSERT_EQ(hipMalloc(&allocation.ptr, get_sizes[i]), hipSuccess);
      ASSERT_EQ(hipMemset(allocation.ptr, 0, get_sizes[i]), hipSuccess);
      dst_ptrs[key].push_back(allocation.ptr);
    }
  }
  auto get = target_->BatchGetRanges(gpu_keys, dst_ptrs, {get_sizes, get_sizes},
                                     {get_offsets, get_offsets});
  ASSERT_EQ(get, std::vector<bool>({true, true}));
  if (gather_available) EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 2);

  std::vector<char> full(kObjectSize);
  std::memset(full.data(), 0x31, 1024);
  std::memset(full.data() + 1024, 0x32, 2048);
  std::memset(full.data() + 3072, 0x33, kObjectSize - 3072);
  for (size_t key = 0; key < 2; ++key) {
    for (size_t i = 0; i < get_sizes.size(); ++i) {
      std::vector<char> actual(get_sizes[i]);
      ASSERT_EQ(hipMemcpy(actual.data(), gpu_dst[key * get_sizes.size() + i].ptr, get_sizes[i],
                          hipMemcpyDeviceToHost),
                hipSuccess);
      EXPECT_EQ(std::memcmp(actual.data(), full.data() + get_offsets[i], get_sizes[i]), 0);
    }
  }
}

// GET and PUT use separate scratch buffers and locks so concurrent requests must preserve both
// results.

TEST_F(PoolClientRangesTest, SplitRemotePutThenGetRoundTrips) {
  constexpr size_t kKeys = 3;
  std::vector<std::string> keys = {"split-0", "split-1", "split-2"};
  std::vector<std::vector<char>> objects(kKeys, std::vector<char>(kObjectSize));
  for (size_t k = 0; k < kKeys; ++k) {
    for (size_t i = 0; i < kObjectSize; ++i) {
      objects[k][i] = static_cast<char>((i * 7 + k * 101) & 0xff);
    }
  }

  std::vector<size_t> object_sizes(kKeys, kObjectSize);
  std::vector<std::vector<const void*>> put_ptrs(kKeys);
  std::vector<std::vector<size_t>> put_sizes(kKeys);
  std::vector<std::vector<size_t>> put_offsets(kKeys);
  for (size_t k = 0; k < kKeys; ++k) {
    put_ptrs[k] = {objects[k].data(), objects[k].data() + 2048};
    put_sizes[k] = {2048, kObjectSize - 2048};
    put_offsets[k] = {0, 2048};
  }
  auto put = caller_->BatchPutRanges(keys, object_sizes, put_ptrs, put_sizes, put_offsets);
  ASSERT_EQ(put, std::vector<bool>(kKeys, true));
  caller_->Master().FlushHeartbeat();
  target_->Master().FlushHeartbeat();
  for (const auto& key : keys) ASSERT_TRUE(WaitForExists(caller_.get(), key));

  std::vector<std::vector<char>> out(kKeys, std::vector<char>(kObjectSize, 0));
  std::vector<std::vector<void*>> get_ptrs(kKeys);
  std::vector<std::vector<size_t>> get_sizes(kKeys, {kObjectSize});
  std::vector<std::vector<size_t>> get_offsets(kKeys, {0});
  for (size_t k = 0; k < kKeys; ++k) get_ptrs[k] = {out[k].data()};

  auto got = caller_->BatchGetRanges(keys, get_ptrs, get_sizes, get_offsets);
  ASSERT_EQ(got, std::vector<bool>(kKeys, true));
  for (size_t k = 0; k < kKeys; ++k) {
    EXPECT_EQ(std::memcmp(out[k].data(), objects[k].data(), kObjectSize), 0) << "key=" << keys[k];
  }
}

// Arenas laid out by NUMA node: a remote ranged call stages through the arena on
// its caller buffer's node -- a GPU's for device memory -- and a caller whose node
// is unknown through the first arena.
TEST_F(PoolClientRangesTest, NumaGroupedArenasStageOnTheCallersNode) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) GTEST_SKIP() << "no GPU";
  int first_node = -1;
  int last_node = -1;
  mori::application::detail::GpuLocalCpuList(0, first_node);
  mori::application::detail::GpuLocalCpuList(devices - 1, last_node);
  if (first_node < 0 || last_node < 0 || first_node == last_node) {
    GTEST_SKIP() << "needs GPUs on two NUMA nodes";
  }
  constexpr char kPoison = static_cast<char>(0x6b);
  const auto poisoned = [&](const std::vector<char>& v) {
    return std::all_of(v.begin(), v.end(), [&](char c) { return c == kPoison; });
  };
  std::vector<std::vector<char>> get_arenas(2, std::vector<char>(kScratchSize, kPoison));
  std::vector<std::vector<char>> put_arenas(2, std::vector<char>(kScratchSize, kPoison));
  auto numa_client =
      MakeNumaArenaClient("ranges-numa_client", {first_node, last_node}, get_arenas, put_arenas);

  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 31 + 3) & 0xff);
  const std::string key = "numa-numa_client";
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  numa_client->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(numa_client.get(), key));

  int previous = 0;
  ASSERT_EQ(hipGetDevice(&previous), hipSuccess);
  ASSERT_EQ(hipSetDevice(devices - 1), hipSuccess);
  void* gpu = nullptr;
  const hipError_t malloc_rc = hipMalloc(&gpu, kObjectSize);
  ASSERT_EQ(hipSetDevice(previous), hipSuccess);
  ASSERT_EQ(malloc_rc, hipSuccess);
  struct Release {
    void* ptr;
    ~Release() { (void)hipFree(ptr); }
  } release{gpu};

  // A span, not the whole object, so the read cannot bypass the arena.
  constexpr size_t kOffset = 100;
  constexpr size_t kSpan = 4000;
  ASSERT_EQ(numa_client->BatchGetRanges({key}, {{gpu}}, {{kSpan}}, {{kOffset}}),
            std::vector<bool>({true}));
  std::vector<char> actual(kSpan);
  ASSERT_EQ(hipMemcpy(actual.data(), gpu, kSpan, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(std::memcmp(actual.data(), object.data() + kOffset, kSpan), 0);
  EXPECT_EQ(std::memcmp(get_arenas[1].data(), object.data() + kOffset, kSpan), 0);
  EXPECT_TRUE(poisoned(get_arenas[0]));

  std::fill(get_arenas[1].begin(), get_arenas[1].end(), kPoison);
  std::vector<char> host(kSpan, 0);
  ASSERT_EQ(numa_client->BatchGetRanges({key}, {{host.data()}}, {{kSpan}}, {{kOffset}}),
            std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(host.data(), object.data() + kOffset, kSpan), 0);
  EXPECT_EQ(std::memcmp(get_arenas[0].data(), object.data() + kOffset, kSpan), 0);
  EXPECT_TRUE(poisoned(get_arenas[1]));

  // A write from the last GPU assembles its object in that node's PUT arena.
  ASSERT_EQ(hipMemcpy(gpu, object.data(), kObjectSize, hipMemcpyHostToDevice), hipSuccess);
  const std::string put_key = "numa-numa_client-put";
  ASSERT_EQ(numa_client->BatchPutRanges({put_key}, {kObjectSize}, {{gpu}}, {{kObjectSize}}, {{0}}),
            std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(put_arenas[1].data(), object.data(), kObjectSize), 0);
  EXPECT_TRUE(poisoned(put_arenas[0]));
  numa_client->Shutdown();
}

// One object larger than the arena must leave the full arena available to batch peers that cannot
// fit in a shard.
// Only bites at shards > 1 (UMBP_DISTRIBUTED_RANGED_SCRATCH_SHARDS); at the
// default of 1 the shard IS the arena and this passes either way.
TEST_F(PoolClientRangesTest, OversizedObjectDoesNotVetoArenaFallbackForItsBatch) {
  const size_t arena = caller_put_scratch_.size();
  const std::string too_big = "veto-too-big";      // > the whole arena: fails either way
  const std::string needs_all = "veto-needs-all";  // > one shard, <= the arena
  std::vector<char> big(arena + kPageSize);
  std::vector<char> fits(arena);
  for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<char>((i * 31 + 7) & 0xff);
  for (size_t i = 0; i < fits.size(); ++i) fits[i] = static_cast<char>((i * 17 + 3) & 0xff);

  std::vector<std::string> keys = {too_big, needs_all};
  std::vector<size_t> object_sizes = {big.size(), fits.size()};
  std::vector<std::vector<const void*>> ptrs = {{big.data()}, {fits.data()}};
  std::vector<std::vector<size_t>> sizes = {{big.size()}, {fits.size()}};
  std::vector<std::vector<size_t>> offsets = {{0}, {0}};

  auto put = caller_->BatchPutRanges(keys, object_sizes, ptrs, sizes, offsets);
  EXPECT_FALSE(put[0]) << "an object larger than the whole arena cannot be staged";
  ASSERT_TRUE(put[1]) << "batch-mate that fits the arena must still be served";

  caller_->Master().FlushHeartbeat();
  target_->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(caller_.get(), needs_all));

  std::vector<char> out(fits.size(), 0);
  std::vector<std::vector<void*>> get_ptrs = {{out.data()}};
  std::vector<std::vector<size_t>> get_sizes = {{fits.size()}};
  std::vector<std::vector<size_t>> get_offsets = {{0}};
  ASSERT_TRUE(caller_->BatchGetRanges({needs_all}, get_ptrs, get_sizes, get_offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), fits.data(), fits.size()), 0);
}

// Concurrent remote gets (GET arena) and remote puts (PUT arena) on disjoint key
// sets: every payload must survive byte-for-byte, proving the two arenas never
// overwrite each other under real contention.
TEST_F(PoolClientRangesTest, SplitConcurrentGetPutDoNotClobber) {
  constexpr size_t kSeed = 8;  // keys pre-seeded on target for the get threads
  constexpr size_t kPutPerThread = 8;
  constexpr size_t kGetThreads = 3;
  constexpr size_t kPutThreads = 3;

  // Seed keys the get threads will fetch remotely; each has a distinct fill.
  std::vector<std::string> seed_keys(kSeed);
  std::vector<std::vector<char>> seed_objs(kSeed, std::vector<char>(kObjectSize));
  for (size_t s = 0; s < kSeed; ++s) {
    for (size_t i = 0; i < kObjectSize; ++i)
      seed_objs[s][i] = static_cast<char>((i + s * 17) & 0xff);
    seed_keys[s] = "seed-" + std::to_string(s);
    PutLocalReplica(target_.get(), seed_keys[s], seed_objs[s]);
  }
  target_->Master().FlushHeartbeat();
  caller_->Master().FlushHeartbeat();
  for (const auto& k : seed_keys) ASSERT_TRUE(WaitForExists(caller_.get(), k));

  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;

  // GET threads: read whole seeded objects, verify bytes (GET arena).
  for (size_t t = 0; t < kGetThreads; ++t) {
    threads.emplace_back([&, t] {
      for (size_t it = 0; it < 12; ++it) {
        const size_t s = (t + it) % kSeed;
        std::vector<char> out(kObjectSize, 0);
        std::vector<std::vector<void*>> ptrs = {{out.data()}};
        std::vector<std::vector<size_t>> sizes = {{kObjectSize}};
        std::vector<std::vector<size_t>> offsets = {{0}};
        auto r = caller_->BatchGetRanges({seed_keys[s]}, ptrs, sizes, offsets);
        if (r.size() != 1 || !r[0] || std::memcmp(out.data(), seed_objs[s].data(), kObjectSize)) {
          ok.store(false);
        }
      }
    });
  }

  // PUT threads: write unique objects (PUT arena) concurrently with the gets.
  // Read-back verification happens after join to avoid racing master's
  // ADD-event propagation.
  auto put_key = [](size_t t, size_t p) {
    return "cput-" + std::to_string(t) + "-" + std::to_string(p);
  };
  auto put_fill = [](size_t t, size_t p) { return static_cast<int>((t * 31 + p * 3 + 1) & 0xff); };
  for (size_t t = 0; t < kPutThreads; ++t) {
    threads.emplace_back([&, t] {
      for (size_t p = 0; p < kPutPerThread; ++p) {
        std::vector<char> obj(kObjectSize);
        std::memset(obj.data(), put_fill(t, p), kObjectSize);
        std::vector<std::vector<const void*>> src = {{obj.data(), obj.data() + 4096}};
        std::vector<std::vector<size_t>> sizes = {{4096, kObjectSize - 4096}};
        std::vector<std::vector<size_t>> offs = {{0, 4096}};
        auto pr = caller_->BatchPutRanges({put_key(t, p)}, {kObjectSize}, src, sizes, offs);
        if (pr.size() != 1 || !pr[0]) ok.store(false);
      }
    });
  }

  for (auto& th : threads) th.join();
  EXPECT_TRUE(ok.load());

  // After the concurrent phase, every put's bytes must be intact — a clobber
  // between the two arenas would corrupt these.
  caller_->Master().FlushHeartbeat();
  target_->Master().FlushHeartbeat();
  for (size_t t = 0; t < kPutThreads; ++t) {
    for (size_t p = 0; p < kPutPerThread; ++p) {
      const std::string key = put_key(t, p);
      ASSERT_TRUE(WaitForExists(caller_.get(), key));
      std::vector<char> back(kObjectSize, 0xAB);
      std::vector<std::vector<void*>> gp = {{back.data()}};
      std::vector<std::vector<size_t>> gs = {{kObjectSize}};
      std::vector<std::vector<size_t>> go = {{0}};
      auto gr = caller_->BatchGetRanges({key}, gp, gs, go);
      ASSERT_EQ(gr.size(), 1u);
      ASSERT_TRUE(gr[0]) << "key=" << key;
      std::vector<char> expect(kObjectSize, static_cast<char>(put_fill(t, p)));
      EXPECT_EQ(std::memcmp(back.data(), expect.data(), kObjectSize), 0) << "key=" << key;
    }
  }
}

// ---------------------------------------------------------------------------
//  Range-granular remote fetch
// ---------------------------------------------------------------------------

// The arena is the whole evidence: whatever the wire brought back is sitting in
// it, and whatever it did not bring back still holds the poison.  So filling it
// with a known byte and inspecting it afterwards answers both "did only the
// requested ranges cross" and "were they packed the way the copy-out expects"
// in one assertion, with no instrumentation inside PoolClient.
TEST_F(PoolClientRangesTest, RemoteRangedFetchMovesOnlyRequestedBytes) {
  const std::string key = "ranged-only-requested";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 7 + 3) & 0xff);
  SeedRemoteObject(key, object);

  constexpr size_t kSpanA = 900;
  constexpr size_t kSpanB = 700;
  constexpr size_t kOffsetA = 200;
  constexpr size_t kOffsetB = 5000;
  constexpr size_t kPacked = kSpanA + kSpanB;
  constexpr char kPoison = static_cast<char>(0xAA);
  std::fill(caller_get_scratch_.begin(), caller_get_scratch_.end(), kPoison);

  std::vector<char> out_a(kSpanA, 0), out_b(kSpanB, 0);
  std::vector<std::vector<void*>> ptrs = {{out_a.data(), out_b.data()}};
  std::vector<std::vector<size_t>> sizes = {{kSpanA, kSpanB}};
  std::vector<std::vector<size_t>> offsets = {{kOffsetA, kOffsetB}};
  auto got = caller_->BatchGetRanges({key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 1u);
  ASSERT_TRUE(got[0]);

  EXPECT_EQ(std::memcmp(out_a.data(), object.data() + kOffsetA, kSpanA), 0);
  EXPECT_EQ(std::memcmp(out_b.data(), object.data() + kOffsetB, kSpanB), 0);

  // Packed in caller order, back to back.
  EXPECT_EQ(std::memcmp(caller_get_scratch_.data(), object.data() + kOffsetA, kSpanA), 0);
  EXPECT_EQ(std::memcmp(caller_get_scratch_.data() + kSpanA, object.data() + kOffsetB, kSpanB), 0);
  // ...and nothing else moved.  A whole-object fetch would have overwritten
  // every byte of the arena up to kObjectSize.
  for (size_t i = kPacked; i < caller_get_scratch_.size(); ++i) {
    ASSERT_EQ(caller_get_scratch_[i], kPoison) << "arena byte " << i << " was overwritten";
  }
}

// A range that starts mid-page, crosses into the next, and a range that ends
// exactly at the end of a SHORT last page.  The last-page clamp is the one
// piece of the remote builder's arithmetic that nothing else reaches, and
// getting it wrong reads bytes the object does not own.
TEST_F(PoolClientRangesTest, RemoteRangedFetchCrossesPageBoundary) {
  constexpr size_t kShortObject = kPageSize + 1000;  // last page holds 1000 B
  const std::string key = "ranged-short-tail";
  std::vector<char> object(kShortObject);
  for (size_t i = 0; i < kShortObject; ++i) object[i] = static_cast<char>((i * 11 + 5) & 0xff);
  SeedRemoteObject(key, object);

  constexpr size_t kCrossOffset = kPageSize - 300;  // 300 B in page 0, 500 B in page 1
  constexpr size_t kCrossSize = 800;
  constexpr size_t kTailSize = 400;
  constexpr size_t kTailOffset = kShortObject - kTailSize;  // ends on the last byte

  std::vector<char> cross(kCrossSize, 0), tail(kTailSize, 0);
  std::vector<std::vector<void*>> ptrs = {{cross.data(), tail.data()}};
  std::vector<std::vector<size_t>> sizes = {{kCrossSize, kTailSize}};
  std::vector<std::vector<size_t>> offsets = {{kCrossOffset, kTailOffset}};
  auto got = caller_->BatchGetRanges({key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 1u);
  ASSERT_TRUE(got[0]);
  EXPECT_EQ(std::memcmp(cross.data(), object.data() + kCrossOffset, kCrossSize), 0);
  EXPECT_EQ(std::memcmp(tail.data(), object.data() + kTailOffset, kTailSize), 0);
}

// What the sglang direct linker actually does: the same key set, once per layer
// group, each call taking a different slice of every object.
TEST_F(PoolClientRangesTest, MultiLayerGroupsOverSameKeys) {
  constexpr size_t kKeys = 3;
  constexpr size_t kGroups = 8;
  constexpr size_t kSliceSize = kObjectSize / kGroups;

  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("layerwise-" + std::to_string(k));
    std::vector<char> object(kObjectSize);
    for (size_t i = 0; i < kObjectSize; ++i) {
      object[i] = static_cast<char>((i * 3 + k * 101) & 0xff);
    }
    SeedRemoteObject(keys.back(), object);
    objects.push_back(std::move(object));
  }

  std::vector<std::vector<char>> restored(kKeys, std::vector<char>(kObjectSize, 0));
  for (size_t g = 0; g < kGroups; ++g) {
    const size_t slice_offset = g * kSliceSize;
    std::vector<std::vector<void*>> ptrs(kKeys);
    std::vector<std::vector<size_t>> sizes(kKeys, {kSliceSize});
    std::vector<std::vector<size_t>> offsets(kKeys, {slice_offset});
    for (size_t k = 0; k < kKeys; ++k) ptrs[k] = {restored[k].data() + slice_offset};

    auto got = caller_->BatchGetRanges(keys, ptrs, sizes, offsets);
    ASSERT_EQ(got.size(), kKeys);
    for (size_t k = 0; k < kKeys; ++k) ASSERT_TRUE(got[k]) << "group=" << g << " key=" << keys[k];
  }

  // Every group, wherever it was served from, contributed the right bytes.
  for (size_t k = 0; k < kKeys; ++k) {
    EXPECT_EQ(std::memcmp(restored[k].data(), objects[k].data(), kObjectSize), 0)
        << "key=" << keys[k];
  }
}

// Spans totalling more than the arena are split across sub-batches rather than
// failing the key -- the packing unit is a span prefix, not an object.
TEST_F(PoolClientRangesTest, PartialReadSplitsWhenSpansExceedArena) {
  // The spans have to total MORE than the arena to split, which a single object
  // the size of the arena can never do -- so the object is bigger, and the read
  // is deliberately NOT a tiling one.  That keeps holds_whole_object false, so
  // this exercises the split on the arena path rather than the slot path
  // ObjectLargerThanArenaIsServedAcrossSubBatches already covers.
  constexpr size_t kBigObject = 5 * kPageSize;  // 20480, arena is 8192
  const std::string key = "ranged-split";
  std::vector<char> object(kBigObject);
  for (size_t i = 0; i < kBigObject; ++i) object[i] = static_cast<char>((i * 17 + 9) & 0xff);
  SeedRemoteObject(key, object);

  // 3 x 4000 = 12000 > 8192, with gaps between them so they cannot tile.
  constexpr size_t kSpan = 4000;
  const size_t starts[3] = {0, 6000, 13000};
  std::vector<std::vector<char>> out(3, std::vector<char>(kSpan, 0));
  std::vector<std::vector<void*>> ptrs(1);
  std::vector<std::vector<size_t>> sizes(1), offsets(1);
  for (size_t i = 0; i < 3; ++i) {
    ptrs[0].push_back(out[i].data());
    sizes[0].push_back(kSpan);
    offsets[0].push_back(starts[i]);
  }

  auto got = caller_->BatchGetRanges({key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 1u);
  ASSERT_TRUE(got[0]);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(std::memcmp(out[i].data(), object.data() + starts[i], kSpan), 0) << "span " << i;
  }
}

// An oversized span must fail only its key and leave even that key's previously split ranges
// undelivered.
TEST_F(PoolClientRangesTest, OversizedRangeFailsItsKeyWholeAndAlone) {
  constexpr size_t kBigObject = 5 * kPageSize;  // > kScratchSize
  static_assert(kBigObject > kScratchSize, "the split path needs an oversized object");
  const std::string bad_key = "oversize-bad";
  const std::string ok_key = "oversize-good";
  std::vector<char> big(kBigObject), small(kObjectSize);
  for (size_t i = 0; i < kBigObject; ++i) big[i] = static_cast<char>((i * 59 + 4) & 0xff);
  for (size_t i = 0; i < kObjectSize; ++i) small[i] = static_cast<char>((i * 61 + 9) & 0xff);
  SeedRemoteObject(bad_key, big);
  SeedRemoteObject(ok_key, small);

  // 5000 + 5000 forces a split (the arena is 8192), then 10480 cannot be served
  // at all.  Every one of the three has to be refused.
  constexpr char kPoison = static_cast<char>(0x5a);
  std::vector<char> a(5000, kPoison), b(5000, kPoison), c(kBigObject - 10000, kPoison);
  std::vector<char> good(600, 0);
  std::vector<std::vector<void*>> ptrs = {{a.data(), b.data(), c.data()}, {good.data()}};
  std::vector<std::vector<size_t>> sizes = {{a.size(), b.size(), c.size()}, {600}};
  std::vector<std::vector<size_t>> offsets = {{0, 5000, 10000}, {900}};

  auto got = caller_->BatchGetRanges({bad_key, ok_key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_FALSE(got[0]);
  EXPECT_TRUE(got[1]);

  // Nothing partially delivered: the split-off prefix must not have been
  // fetched either.
  EXPECT_EQ(a, std::vector<char>(a.size(), kPoison)) << "first range was delivered anyway";
  EXPECT_EQ(b, std::vector<char>(b.size(), kPoison));
  EXPECT_EQ(c, std::vector<char>(c.size(), kPoison));
  EXPECT_EQ(std::memcmp(good.data(), small.data() + 900, 600), 0);
}

// The same split path when every range IS servable: an object larger than the
// arena, read whole, has to come back correct across several sub-batches.
TEST_F(PoolClientRangesTest, ObjectLargerThanArenaIsServedAcrossSubBatches) {
  constexpr size_t kBigObject = 5 * kPageSize;
  const std::string key = "oversize-object";
  std::vector<char> object(kBigObject);
  for (size_t i = 0; i < kBigObject; ++i) object[i] = static_cast<char>((i * 67 + 5) & 0xff);
  SeedRemoteObject(key, object);

  constexpr size_t kChunk = 4096;
  std::vector<char> out(kBigObject, 0);
  std::vector<std::vector<void*>> ptrs(1);
  std::vector<std::vector<size_t>> sizes(1), offsets(1);
  for (size_t off = 0; off < kBigObject; off += kChunk) {
    const size_t len = std::min(kChunk, kBigObject - off);
    ptrs[0].push_back(out.data() + off);
    sizes[0].push_back(len);
    offsets[0].push_back(off);
  }
  ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kBigObject), 0);
}

// ---------------------------------------------------------------------------
//  Locality prefetch
// ---------------------------------------------------------------------------

TEST_F(PoolClientRangesTest, LocalityPrefetchInstallsWholeObjectAfterRangedRead) {
  const std::string key = "prefetch-on";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 23 + 7) & 0xff);
  SeedRemoteObject(key, object);
  ASSERT_FALSE(LocallyResident(caller_.get(), key));

  std::vector<char> out(512, 0);
  std::vector<std::vector<void*>> ptrs = {{out.data()}};
  std::vector<std::vector<size_t>> sizes = {{512}};
  std::vector<std::vector<size_t>> offsets = {{1024}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front());

  // Asynchronous by design: the read that scheduled it must not have waited.
  ASSERT_TRUE(WaitLocallyResident(caller_.get(), key));

  // And what landed is the WHOLE object, not just the slice that was read.
  std::vector<char> whole(kObjectSize, 0);
  std::vector<std::vector<void*>> whole_ptrs = {{whole.data()}};
  std::vector<std::vector<size_t>> whole_sizes = {{kObjectSize}};
  std::vector<std::vector<size_t>> whole_offsets = {{0}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, whole_ptrs, whole_sizes, whole_offsets).front());
  EXPECT_EQ(std::memcmp(whole.data(), object.data(), kObjectSize), 0);
}

TEST_F(PoolClientRangesTest, LocalityPrefetchOffLeavesNothingLocal) {
  std::vector<char> no_prefetch_get(kScratchSize), no_prefetch_put(kScratchSize);
  auto quiet = MakeClient("ranges-no-prefetch", kCallerCapacity, no_prefetch_get, no_prefetch_put,
                          /*locality_prefetch=*/false);

  const std::string key = "prefetch-off";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 29 + 11) & 0xff);
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  quiet->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(quiet.get(), key));

  std::vector<char> out(512, 0);
  std::vector<std::vector<void*>> ptrs = {{out.data()}};
  std::vector<std::vector<size_t>> sizes = {{512}};
  std::vector<std::vector<size_t>> offsets = {{1024}};
  ASSERT_TRUE(quiet->BatchGetRanges({key}, ptrs, sizes, offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data() + 1024, 512), 0);

  // Give a prefetch every chance to appear, then assert it did not.
  EXPECT_FALSE(WaitLocallyResident(quiet.get(), key, std::chrono::milliseconds(750)));
  quiet->Shutdown();
}

// A queued request's keys pulled from their owner before the read, so the read
// is local; locality prefetch is off, so BatchPrefetch is the only pull.
TEST_F(PoolClientRangesTest, BatchPrefetchPullsAPeersKeyIntoThisNode) {
  std::vector<char> node_get(kScratchSize), node_put(kScratchSize);
  auto node = MakeClient("ranges-batch-prefetch", kCallerCapacity, node_get, node_put,
                         /*locality_prefetch=*/false);

  const std::string key = "batch-prefetch";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 41 + 5) & 0xff);
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  node->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(node.get(), key));
  ASSERT_FALSE(LocallyResident(node.get(), key));

  EXPECT_EQ(node->BatchPrefetch({key}), 1u);
  ASSERT_TRUE(WaitLocallyResident(node.get(), key));

  target_->Shutdown();
  std::vector<char> out(kObjectSize, 0);
  ASSERT_TRUE(node->BatchGet({key}, {out.data()}, {kObjectSize}).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);
  node->Shutdown();
}

// A whole-object read already has every byte, so it can populate the cache even with background
// prefetch disabled.
TEST_F(PoolClientRangesTest, WholeObjectReadStillInstallsWithPrefetchOff) {
  std::vector<char> quiet_get(kScratchSize), quiet_put(kScratchSize);
  auto quiet = MakeClient("ranges-quiet-whole", kCallerCapacity, quiet_get, quiet_put,
                          /*locality_prefetch=*/false);

  const std::string key = "prefetch-off-whole";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 83 + 7) & 0xff);
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  quiet->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(quiet.get(), key));
  ASSERT_FALSE(LocallyResident(quiet.get(), key));

  // Four ascending gapless quarters: the ranges tile the object, so the fetch
  // brings all of it and the slot path applies.
  constexpr size_t kQuarter = kObjectSize / 4;
  std::vector<char> out(kObjectSize, 0);
  std::vector<std::vector<void*>> ptrs(1);
  std::vector<std::vector<size_t>> sizes(1), offsets(1);
  for (size_t q = 0; q < 4; ++q) {
    ptrs[0].push_back(out.data() + q * kQuarter);
    sizes[0].push_back(kQuarter);
    offsets[0].push_back(q * kQuarter);
  }
  ASSERT_TRUE(quiet->BatchGetRanges({key}, ptrs, sizes, offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);

  // Synchronous: the slot is committed before the call returns, so no waiting.
  EXPECT_TRUE(LocallyResident(quiet.get(), key))
      << "a switch named for the background pull must not disable the free install";
  quiet->Shutdown();
}

// The final contents prove residency but cannot expose repeated background pulls because duplicate
// installs are absorbed.
TEST_F(PoolClientRangesTest, LayerWiseGroupsOverOneColdKeyAllReturnTheirBytes) {
  const std::string key = "prefetch-dedup";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 31 + 13) & 0xff);
  SeedRemoteObject(key, object);

  constexpr size_t kGroups = 8;
  constexpr size_t kSliceSize = kObjectSize / kGroups;
  std::vector<char> restored(kObjectSize, 0);
  for (size_t g = 0; g < kGroups; ++g) {
    const size_t slice_offset = g * kSliceSize;
    std::vector<std::vector<void*>> ptrs = {{restored.data() + slice_offset}};
    std::vector<std::vector<size_t>> sizes = {{kSliceSize}};
    std::vector<std::vector<size_t>> offsets = {{slice_offset}};
    ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front()) << "group=" << g;
  }
  EXPECT_EQ(std::memcmp(restored.data(), object.data(), kObjectSize), 0);

  ASSERT_TRUE(WaitLocallyResident(caller_.get(), key));
  std::vector<char> whole(kObjectSize, 0);
  std::vector<std::vector<void*>> whole_ptrs = {{whole.data()}};
  std::vector<std::vector<size_t>> whole_sizes = {{kObjectSize}};
  std::vector<std::vector<size_t>> whole_offsets = {{0}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, whole_ptrs, whole_sizes, whole_offsets).front());
  EXPECT_EQ(std::memcmp(whole.data(), object.data(), kObjectSize), 0);
}

// When the caller's ranges tile the object in order, the arena slice IS the
// object, so locality costs one local copy and nothing on the wire.  This is
// the whole-object reader's shape (one call naming every layer).
TEST_F(PoolClientRangesTest, CompleteArenaObjectIsInstalledWithoutRefetching) {
  const std::string key = "arena-complete";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 47 + 3) & 0xff);
  SeedRemoteObject(key, object);
  ASSERT_FALSE(LocallyResident(caller_.get(), key));

  // Four ascending, gapless ranges covering [0, kObjectSize).
  constexpr size_t kQuarter = kObjectSize / 4;
  std::vector<char> out(kObjectSize, 0);
  std::vector<std::vector<void*>> ptrs(1);
  std::vector<std::vector<size_t>> sizes(1), offsets(1);
  for (size_t q = 0; q < 4; ++q) {
    ptrs[0].push_back(out.data() + q * kQuarter);
    sizes[0].push_back(kQuarter);
    offsets[0].push_back(q * kQuarter);
  }
  ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);

  // Installed from the arena, synchronously -- no waiting for a worker, and no
  // second trip to the peer.
  EXPECT_TRUE(LocallyResident(caller_.get(), key));

  std::vector<char> again(kObjectSize, 0);
  std::vector<std::vector<void*>> again_ptrs = {{again.data()}};
  std::vector<std::vector<size_t>> again_sizes = {{kObjectSize}};
  std::vector<std::vector<size_t>> again_offsets = {{0}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, again_ptrs, again_sizes, again_offsets).front());
  EXPECT_EQ(std::memcmp(again.data(), object.data(), kObjectSize), 0);
}

// A whole-object read does not need the arena at all: the slot it is going to
// be cached in has the same layout, so the peer writes straight into it.  The
// arena is the witness -- poison it, and if a single byte changed the read went
// the long way round.
TEST_F(PoolClientRangesTest, WholeObjectReadBypassesTheArena) {
  const std::string key = "slot-direct";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 71 + 13) & 0xff);
  SeedRemoteObject(key, object);
  ASSERT_FALSE(LocallyResident(caller_.get(), key));

  constexpr char kPoison = static_cast<char>(0xC3);
  std::fill(caller_get_scratch_.begin(), caller_get_scratch_.end(), kPoison);

  constexpr size_t kQuarter = kObjectSize / 4;
  std::vector<char> out(kObjectSize, 0);
  std::vector<std::vector<void*>> ptrs(1);
  std::vector<std::vector<size_t>> sizes(1), offsets(1);
  for (size_t q = 0; q < 4; ++q) {
    ptrs[0].push_back(out.data() + q * kQuarter);
    sizes[0].push_back(kQuarter);
    offsets[0].push_back(q * kQuarter);
  }
  ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front());

  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);
  EXPECT_TRUE(LocallyResident(caller_.get(), key)) << "committing the slot IS the install";
  EXPECT_EQ(caller_get_scratch_, std::vector<char>(kScratchSize, kPoison))
      << "the arena was used for a read that did not need it";
}

// ...and when the medium cannot give it a slot, the same read still has to
// work.  The fallback is the arena, decided on the failed allocation rather
// than after a failed transfer.
TEST_F(PoolClientRangesTest, WholeObjectReadFallsBackToArenaWithoutASlot) {
  // One page of DRAM, objects are two: BatchAllocate can never satisfy one.
  std::vector<char> tiny_get(kScratchSize), tiny_put(kScratchSize);
  auto cramped = MakeClient("ranges-cramped", kPageSize, tiny_get, tiny_put);

  const std::string key = "slot-unavailable";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 73 + 19) & 0xff);
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  cramped->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(cramped.get(), key));

  std::vector<char> out(kObjectSize, 0);
  std::vector<std::vector<void*>> ptrs = {{out.data()}};
  std::vector<std::vector<size_t>> sizes = {{kObjectSize}};
  std::vector<std::vector<size_t>> offsets = {{0}};
  ASSERT_TRUE(cramped->BatchGetRanges({key}, ptrs, sizes, offsets).front())
      << "no slot must not mean no read";
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);
  EXPECT_FALSE(LocallyResident(cramped.get(), key)) << "nowhere to cache it, and that is fine";
  cramped->Shutdown();
}

// Ranges that cover every byte but arrive out of order do NOT make the arena
// equal the object -- it is packed in caller order -- so this must fall back to
// the background pull rather than install a scrambled slice.
TEST_F(PoolClientRangesTest, OutOfOrderFullCoverageDoesNotInstallFromArena) {
  const std::string key = "arena-scrambled";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 53 + 17) & 0xff);
  SeedRemoteObject(key, object);

  constexpr size_t kHalf = kObjectSize / 2;
  std::vector<char> out(kObjectSize, 0);
  // Second half named first.
  std::vector<std::vector<void*>> ptrs = {{out.data() + kHalf, out.data()}};
  std::vector<std::vector<size_t>> sizes = {{kHalf, kHalf}};
  std::vector<std::vector<size_t>> offsets = {{kHalf, 0}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front());
  EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);

  // It still becomes local, but via the pull -- so what lands must be the real
  // object and not the arena's caller-order layout.
  ASSERT_TRUE(WaitLocallyResident(caller_.get(), key));
  std::vector<char> again(kObjectSize, 0);
  std::vector<std::vector<void*>> again_ptrs = {{again.data()}};
  std::vector<std::vector<size_t>> again_sizes = {{kObjectSize}};
  std::vector<std::vector<size_t>> again_offsets = {{0}};
  ASSERT_TRUE(caller_->BatchGetRanges({key}, again_ptrs, again_sizes, again_offsets).front());
  EXPECT_EQ(std::memcmp(again.data(), object.data(), kObjectSize), 0);
}

// Whether reads are whole or partial decides which local-copy path runs, so the
// counters must tell the four cases apart: a whole remote read is one free copy,
// a partial one can only queue a pull.
TEST_F(PoolClientRangesTest, RangedReadsAreCountedByShape) {
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 59 + 3) & 0xff);
  PutLocalReplica(caller_.get(), "shape-local", object);
  SeedRemoteObject("shape-remote-whole", object);
  SeedRemoteObject("shape-remote-part", object);
  const RangedReadActivity before = caller_->RangedReadStats();

  std::vector<char> whole(kObjectSize, 0), part(512, 0);
  const auto read = [&](const std::string& key, bool all) -> bool {
    std::vector<std::vector<void*>> ptrs = {{all ? whole.data() : part.data()}};
    std::vector<std::vector<size_t>> sizes = {{all ? kObjectSize : part.size()}};
    std::vector<std::vector<size_t>> offsets = {{all ? 0 : size_t{1024}}};
    return caller_->BatchGetRanges({key}, ptrs, sizes, offsets).front();
  };
  ASSERT_TRUE(read("shape-local", true));
  ASSERT_TRUE(read("shape-local", false));
  ASSERT_TRUE(read("shape-remote-whole", true));
  ASSERT_TRUE(read("shape-remote-part", false));

  const RangedReadActivity after = caller_->RangedReadStats();
  EXPECT_EQ(after.local_whole - before.local_whole, 1u);
  EXPECT_EQ(after.local_partial - before.local_partial, 1u);
  EXPECT_EQ(after.remote_whole - before.remote_whole, 1u);
  EXPECT_EQ(after.remote_whole_bytes - before.remote_whole_bytes, kObjectSize);
  EXPECT_EQ(after.copied_from_slot - before.copied_from_slot, 1u);
  EXPECT_EQ(after.remote_partial - before.remote_partial, 1u);
  EXPECT_EQ(after.remote_partial_bytes - before.remote_partial_bytes, part.size());
  EXPECT_EQ(after.prefetch_queued - before.prefetch_queued, 1u);
}

TEST_F(PoolClientRangesTest, MixedLocalAndRemoteRangedKeys) {
  const std::string local_key = "mixed-local";
  const std::string remote_key = "mixed-remote";
  std::vector<char> local_object(kObjectSize), remote_object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) {
    local_object[i] = static_cast<char>((i * 37 + 2) & 0xff);
    remote_object[i] = static_cast<char>((i * 41 + 6) & 0xff);
  }
  PutLocalReplica(caller_.get(), local_key, local_object);
  SeedRemoteObject(remote_key, remote_object);

  std::vector<char> out_local(600, 0), out_remote(600, 0);
  std::vector<std::vector<void*>> ptrs = {{out_local.data()}, {out_remote.data()}};
  std::vector<std::vector<size_t>> sizes = {{600}, {600}};
  std::vector<std::vector<size_t>> offsets = {{300}, {4500}};

  auto got = caller_->BatchGetRanges({local_key, remote_key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_TRUE(got[0]);
  EXPECT_TRUE(got[1]);
  EXPECT_EQ(std::memcmp(out_local.data(), local_object.data() + 300, 600), 0);
  EXPECT_EQ(std::memcmp(out_remote.data(), remote_object.data() + 4500, 600), 0);
}

// A key whose ranges do not fit its object must fail alone, and must not
// disturb a healthy sibling in the same call.
TEST_F(PoolClientRangesTest, PartialFailureAttributionAcrossKeys) {
  const std::string bad_key = "attrib-bad";
  const std::string good_key = "attrib-good";
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) object[i] = static_cast<char>((i * 43 + 8) & 0xff);
  SeedRemoteObject(bad_key, object);
  SeedRemoteObject(good_key, object);

  std::vector<char> bad_out(600, 0x5a), good_out(600, 0);
  std::vector<std::vector<void*>> ptrs = {{bad_out.data()}, {good_out.data()}};
  std::vector<std::vector<size_t>> sizes = {{600}, {600}};
  // Runs 300 B past the end of the object.
  std::vector<std::vector<size_t>> offsets = {{kObjectSize - 300}, {1200}};

  auto got = caller_->BatchGetRanges({bad_key, good_key}, ptrs, sizes, offsets);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_FALSE(got[0]);
  EXPECT_TRUE(got[1]);
  EXPECT_EQ(std::memcmp(good_out.data(), object.data() + 1200, 600), 0);
  EXPECT_EQ(bad_out, std::vector<char>(600, 0x5a)) << "failed key's buffer was written";
}

// Overlap mixed read shapes and exceed the caller's slot capacity to exercise arena fallback while
// background pulls are in flight.
TEST_F(PoolClientRangesTest, ConcurrentMixedShapesAllReturnCorrectBytes) {
  constexpr size_t kKeys = 12;  // > kCallerCapacity / kObjectSize, so slots run out
  constexpr size_t kThreads = 4;
  constexpr size_t kRounds = 3;
  constexpr size_t kGroups = 8;
  constexpr size_t kSlice = kObjectSize / kGroups;

  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("stress-" + std::to_string(k));
    std::vector<char> object(kObjectSize);
    for (size_t i = 0; i < kObjectSize; ++i) {
      object[i] = static_cast<char>((i * 97 + k * 211 + 5) & 0xff);
    }
    SeedRemoteObject(keys.back(), object);
    objects.push_back(std::move(object));
  }

  std::atomic<size_t> mismatches{0};
  std::atomic<size_t> failures{0};
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      // Half the threads read layer-wise (a slice per call, never the whole
      // object); half read the whole object in one call (the slot path).  Both
      // touch the same keys.
      const bool layer_wise = (t % 2) == 0;
      std::vector<std::vector<char>> restored(kKeys, std::vector<char>(kObjectSize, 0));
      std::vector<char> served(kKeys, 1);
      for (size_t round = 0; round < kRounds; ++round) {
        for (auto& buffer : restored) std::fill(buffer.begin(), buffer.end(), 0);
        std::fill(served.begin(), served.end(), 1);

        if (layer_wise) {
          for (size_t g = 0; g < kGroups; ++g) {
            const size_t offset = g * kSlice;
            std::vector<std::vector<void*>> ptrs(kKeys);
            std::vector<std::vector<size_t>> sizes(kKeys, {kSlice});
            std::vector<std::vector<size_t>> offsets(kKeys, {offset});
            for (size_t k = 0; k < kKeys; ++k) ptrs[k] = {restored[k].data() + offset};
            const auto got = caller_->BatchGetRanges(keys, ptrs, sizes, offsets);
            for (size_t k = 0; k < kKeys; ++k) {
              if (!got[k]) {
                served[k] = false;
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        } else {
          std::vector<std::vector<void*>> ptrs(kKeys);
          std::vector<std::vector<size_t>> sizes(kKeys), offsets(kKeys);
          for (size_t k = 0; k < kKeys; ++k) {
            for (size_t g = 0; g < kGroups; ++g) {
              ptrs[k].push_back(restored[k].data() + g * kSlice);
              sizes[k].push_back(kSlice);
              offsets[k].push_back(g * kSlice);
            }
          }
          const auto got = caller_->BatchGetRanges(keys, ptrs, sizes, offsets);
          for (size_t k = 0; k < kKeys; ++k) {
            if (!got[k]) {
              served[k] = false;
              failures.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }

        // Only a key the client SAID it served is checked.  A refused read
        // leaves its buffer untouched, and counting that as corruption would
        // turn every capacity refusal into a false alarm.
        for (size_t k = 0; k < kKeys; ++k) {
          if (!served[k]) continue;
          if (std::memcmp(restored[k].data(), objects[k].data(), kObjectSize) != 0) {
            mismatches.fetch_add(1, std::memory_order_relaxed);
          }
        }
      }
    });
  }
  for (auto& thread : threads) thread.join();

  // A read may legitimately fail here -- the medium is intentionally too small,
  // so a slot or an arena round can be refused -- but it must never return the
  // wrong bytes.
  EXPECT_EQ(mismatches.load(), 0u) << "a caller buffer came back wrong";
  // Failures are reported, not asserted away: the medium really is too small
  // here, so a refusal is a legitimate outcome and pinning it to zero would
  // make this test fail for the one reason it is allowed to.
  if (failures.load() != 0) {
    GTEST_LOG_(INFO) << failures.load()
                     << " reads were refused (capacity), none returned bad bytes";
  }
}

}  // namespace
// ---- remote single-flight --------------------------------------------------

namespace {

std::vector<char> SingleFlightObject(size_t salt) {
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < kObjectSize; ++i) {
    object[i] = static_cast<char>((i * 89 + salt * 151 + 7) & 0xff);
  }
  return object;
}

// Whole-object read of `keys` into `out` as quarter spans, the shape a reader
// that restores every layer at once sends.
std::vector<bool> ReadWholeObjects(PoolClient* client, const std::vector<std::string>& keys,
                                   std::vector<std::vector<char>>* out) {
  constexpr size_t kQuarter = kObjectSize / 4;
  std::vector<std::vector<void*>> ptrs(keys.size());
  std::vector<std::vector<size_t>> sizes(keys.size()), offsets(keys.size());
  for (size_t k = 0; k < keys.size(); ++k) {
    for (size_t q = 0; q < 4; ++q) {
      ptrs[k].push_back((*out)[k].data() + q * kQuarter);
      sizes[k].push_back(kQuarter);
      offsets[k].push_back(q * kQuarter);
    }
  }
  return client->BatchGetRanges(keys, ptrs, sizes, offsets);
}

}  // namespace

// Eight readers of the same remote keys at once -- every TP rank of an engine
// restoring one TP-replicated prefix through a node-shared server.  Each key
// must cross the wire once: one leader per key, nobody re-pulling after the
// wait, and every reader still gets the right bytes.
TEST_F(PoolClientRangesTest, ConcurrentWholeObjectReadersPullEachRemoteKeyOnce) {
  constexpr size_t kKeys = 4;  // 8 pages of the caller's 16: every leader gets a slot
  constexpr size_t kReaders = 8;
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("single-flight-" + std::to_string(k));
    objects.push_back(SingleFlightObject(k));
    SeedRemoteObject(keys.back(), objects.back());
  }

  std::atomic<size_t> ready{0};
  std::atomic<size_t> bad{0};
  std::vector<std::thread> readers;
  for (size_t r = 0; r < kReaders; ++r) {
    readers.emplace_back([&] {
      std::vector<std::vector<char>> out(kKeys, std::vector<char>(kObjectSize, 0));
      ready.fetch_add(1);
      while (ready.load() < kReaders) std::this_thread::yield();
      const auto got = ReadWholeObjects(caller_.get(), keys, &out);
      for (size_t k = 0; k < kKeys; ++k) {
        if (!got[k] || out[k] != objects[k]) bad.fetch_add(1);
      }
    });
  }
  for (auto& t : readers) t.join();

  EXPECT_EQ(bad.load(), 0u);
  const SingleFlightActivity stats = caller_->RemoteSingleFlightStats();
  EXPECT_EQ(stats.lead, kKeys) << "one pull per key";
  EXPECT_EQ(stats.refetched, 0u) << "a reader that waited pulled the key again";
  EXPECT_EQ(stats.timed_out, 0u);
  // Readers that arrived after a commit hit phase 1 and never got this far.
  EXPECT_EQ(stats.served_local, stats.joined + stats.already_local);
  for (const auto& key : keys) EXPECT_TRUE(LocallyResident(caller_.get(), key));
}

// The same key twice in one call: the second entry follows the first's pull
// rather than allocating a second slot for it.
TEST_F(PoolClientRangesTest, SameRemoteKeyTwiceInOneCallIsPulledOnce) {
  const std::string key = "single-flight-twice";
  const std::vector<char> object = SingleFlightObject(99);
  SeedRemoteObject(key, object);

  std::vector<std::vector<char>> out(2, std::vector<char>(kObjectSize, 0));
  const auto got = ReadWholeObjects(caller_.get(), {key, key}, &out);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_TRUE(got[0]);
  EXPECT_TRUE(got[1]);
  EXPECT_EQ(out[0], object);
  EXPECT_EQ(out[1], object);

  const SingleFlightActivity stats = caller_->RemoteSingleFlightStats();
  EXPECT_EQ(stats.lead, 1u);
  EXPECT_EQ(stats.joined, 1u);
  EXPECT_EQ(stats.served_local, 1u);
  EXPECT_EQ(stats.refetched, 0u);
}

// Off means off: concurrent readers still get their bytes, and nothing is
// claimed, joined or counted.
TEST_F(PoolClientRangesTest, RemoteSingleFlightOffLeavesReadsAlone) {
  std::vector<char> off_get(kScratchSize), off_put(kScratchSize);
  auto off = MakeClient("ranges-single-flight-off", kCallerCapacity, off_get, off_put,
                        /*locality_prefetch=*/true, /*remote_single_flight=*/false);
  const std::string key = "single-flight-off";
  const std::vector<char> object = SingleFlightObject(7);
  PutLocalReplica(target_.get(), key, object);
  target_->Master().FlushHeartbeat();
  off->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitForExists(off.get(), key));

  constexpr size_t kReaders = 4;
  std::atomic<size_t> ready{0};
  std::atomic<size_t> bad{0};
  std::vector<std::thread> readers;
  for (size_t r = 0; r < kReaders; ++r) {
    readers.emplace_back([&] {
      std::vector<std::vector<char>> out(1, std::vector<char>(kObjectSize, 0));
      ready.fetch_add(1);
      while (ready.load() < kReaders) std::this_thread::yield();
      const auto got = ReadWholeObjects(off.get(), {key}, &out);
      if (!got[0] || out[0] != object) bad.fetch_add(1);
    });
  }
  for (auto& t : readers) t.join();

  EXPECT_EQ(bad.load(), 0u);
  const SingleFlightActivity stats = off->RemoteSingleFlightStats();
  EXPECT_EQ(stats.lead + stats.joined + stats.already_local + stats.served_local + stats.refetched +
                stats.timed_out,
            0u);
  off->Shutdown();
}

}  // namespace mori::umbp
