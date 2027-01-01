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

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <thread>
#include <tuple>

#include "reserved_port.h"
#include "umbp.grpc.pb.h"
#include "umbp/common/crash_hangup.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/host_registration.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool_client.h"
#include "umbp/distributed/pool_platform.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/mori_io_engine.h"
#include "umbp/sim/sim.h"
#include "umbp/sim/ssd.h"
#include "umbp/standalone/ipc.h"
#include "umbp/standalone/standalone_server.h"
#include "umbp/umbp_client.h"
#include "umbp_standalone.grpc.pb.h"

namespace mori::umbp {
namespace {
using MemLoc = mori::io::MemoryLocationType;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr size_t kPage = 4096;

// In a child: holds what it has inherited open, until it is killed.
void Linger() {
  std::signal(SIGALRM, SIG_DFL);
  alarm(60);
  while (true) pause();
}

// This program again with `variable` set, running only `test`, for the side that a test
// is to stop or kill. In a process group with what it leaves behind.
class TestProcess {
 public:
  TestProcess(const std::string& test, const char* variable, const std::string& value)
      : pid(fork()) {
    if (pid != 0) return;
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    setpgid(0, 0);
    setenv(variable, value.c_str(), 1);
    execl("/proc/self/exe", "test_umbp_sim", "--gtest_also_run_disabled_tests",
          ("--gtest_filter=" + test).c_str(), nullptr);
    _exit(1);
  }
  ~TestProcess() {
    kill(-pid, SIGKILL);
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
  }
  // Until SIGCONT. It stands still once this returns, which the signal does not wait for.
  void Freeze() const {
    kill(pid, SIGSTOP);
    waitpid(pid, nullptr, WUNTRACED);
  }
  const pid_t pid;
};

class ScopedEnv {
 public:
  ScopedEnv(const char* key, const char* value) : key_(key) {
    if (const char* old = std::getenv(key)) old_ = old;
    setenv(key, value, 1);
  }
  ~ScopedEnv() {
    if (old_)
      setenv(key_, old_->c_str(), 1);
    else
      unsetenv(key_);
  }

 private:
  const char* key_;
  std::optional<std::string> old_;
};

// Forwards a standalone client's calls to its server. The hook decides whether
// and when each call is forwarded; `key` is a put's first key.
class StandaloneProxy final : public ::umbp::UMBPStandalone::Service {
 public:
  using Hook = std::function<grpc::Status(const std::string& method, const std::string& key,
                                          const std::function<grpc::Status()>& forward)>;

  StandaloneProxy(const std::string& address, const std::string& target) {
    Connect(target);
    grpc::ServerBuilder builder;
    builder.AddListeningPort(address, grpc::InsecureServerCredentials());
    builder.RegisterService(this);
    server_ = builder.BuildAndStart();
  }
  ~StandaloneProxy() override { server_->Shutdown(std::chrono::system_clock::now() + 1s); }
  // A new channel per server process, so the restarted one is reached at once.
  void Connect(const std::string& target, Hook hook = {}) {
    std::lock_guard<std::mutex> lock(mu_);
    stub_ = ::umbp::UMBPStandalone::NewStub(
        grpc::CreateChannel(target, grpc::InsecureChannelCredentials()));
    hook_ = std::move(hook);
  }

#define FORWARD(Method, Request, Response, key)                               \
  grpc::Status Method(grpc::ServerContext*, const ::umbp::Request* request,   \
                      ::umbp::Response* response) override {                  \
    return Call(#Method, key, [&](auto& stub, grpc::ClientContext* context) { \
      return stub.Method(context, *request, response);                        \
    });                                                                       \
  }
  FORWARD(Ping, Empty, PingResponse, "")
  FORWARD(BatchPut, BatchDataRequest, BatchBoolResponse, request->keys(0))
  FORWARD(Get, GetRequest, BoolResponse, request->key())
  FORWARD(ConfigureKvIndexer, StandaloneKvIndexerConfig, BoolResponse, "")
  FORWARD(RegisterMemory, RegisterMemoryRequest, BoolResponse, "")
  FORWARD(DeregisterMemory, DeregisterMemoryRequest, Empty, "")
#undef FORWARD

 private:
  template <class Rpc>
  grpc::Status Call(const char* method, const std::string& key, Rpc rpc) {
    std::unique_lock<std::mutex> lock(mu_);
    const auto hook = hook_;
    const auto stub = stub_;
    lock.unlock();
    const std::function<grpc::Status()> forward = [&] {
      grpc::ClientContext context;
      return rpc(*stub, &context);
    };
    return hook ? hook(method, key, forward) : forward();
  }

  std::mutex mu_;
  std::shared_ptr<::umbp::UMBPStandalone::Stub> stub_;
  Hook hook_;
  std::unique_ptr<grpc::Server> server_;
};

// A block hash must keep the same keys, so each key gets its own.
std::vector<KvBlockMetadata> BlockPerKey(const std::vector<std::string>& keys) {
  const auto hash = static_cast<int64_t>(std::hash<std::string>{}(keys.front()) >> 1);
  return {{hash, std::nullopt, 16, {{1, keys}}}};
}

class SimTest : public ::testing::Test {
 protected:
  void SetUp() override {
    char path[] = "/tmp/umbp-sim-test-XXXXXX";
    ASSERT_NE(mkdtemp(path), nullptr);
    dir_ = path;
    Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":1000000,
                           "bandwidth_bytes_per_second":4096000}})");
  }
  void TearDown() override {
    servers_.clear();
    std::filesystem::remove_all(dir_);
  }
  void Profile(const std::string& paths) {
    std::ofstream(dir_ + "/profile.json") << R"({"id":"test","paths":)" << paths << "}";
  }
  UMBPConfig Config() {
    UMBPConfig config;
    config.sim.enabled = true;
    config.sim.profile_path = dir_ + "/profile.json";
    config.sim.trace_path = dir_ + "/trace.jsonl";
    config.dram.capacity_bytes = 32 * kPage;
    config.page_size = kPage;
    config.ssd.enabled = false;
    return config;
  }
  UMBPConfig RankConfig() {
    UMBPConfig config;
    config.sim.enabled = true;
    config.sim.trace_path = dir_ + "/rank.jsonl";
    config.standalone_process.emplace();
    config.standalone_process->address = "unix:" + dir_ + "/server.sock";
    return config;
  }
  SsdBackend::Config SsdConfig() {
    SsdBackend::Config config;
    config.page_size = kPage;
    config.staging_pages = 8;
    config.ssd.enabled = true;
    config.ssd.ssd.storage_dir = dir_ + "/ssd";
    config.ssd.ssd.capacity_bytes = 32 * kPage;
    config.ssd.ssd.segment_size_bytes = 4 * kPage;
    config.read_lease_ttl = 40ms;
    config.reaper_interval = 5ms;
    return config;
  }
  void SsdProfile() {
    Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":1e12},
      "gpu_cpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12},
      "cpu_gpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12},
      "cpu_file":{"channel":"disk","latency_ns":1000000,"bandwidth_bytes_per_second":1e12},
      "file_cpu":{"channel":"disk","latency_ns":3000000,"bandwidth_bytes_per_second":1e12},
      "file_gpu":{"channel":"disk","latency_ns":7000000,"bandwidth_bytes_per_second":1e12}})");
  }
  std::unique_ptr<IUMBPClient> Client(UMBPConfig config, bool use_standalone) {
    if (use_standalone) {
      auto rank = RankConfig();
      rank.sim.trace_path = config.sim.trace_path;
      rank.standalone_process->address =
          "unix:" + dir_ + "/server-" + std::to_string(servers_.size()) + ".sock";
      config.sim.trace_path += ".server";
      auto server =
          std::make_unique<standalone::StandaloneServer>(config, rank.standalone_process->address);
      if (!server->Start()) throw std::runtime_error("standalone server failed to start");
      servers_.push_back(std::move(server));
      config = rank;
    }
    return CreateUMBPClient(config);
  }
  std::unique_ptr<PageBackend> Backend(SimTransferEngine& engine, size_t pages = 4) {
    auto backend = std::make_unique<PageBackend>(
        TierType::DRAM, kPage, std::make_unique<SimPageMemorySource>(MemLoc::CPU, -1),
        std::vector<uint64_t>{pages * kPage + 1}, 40ms, 40ms, 5ms);
    EXPECT_TRUE(backend->Init(&engine));
    return backend;
  }
  uintptr_t Buffer(size_t bytes) {
    std::vector<PageMemorySource::Buffer> buffers;
    if (!memory_.Allocate({bytes}, &buffers)) throw std::bad_alloc();
    return reinterpret_cast<uintptr_t>(buffers.front().base);
  }
  template <class Predicate>
  bool Await(Predicate ready, std::chrono::seconds limit = 10s) {
    const auto deadline = Clock::now() + limit;
    while (!ready()) {
      if (Clock::now() >= deadline) return false;
      std::this_thread::sleep_for(1ms);
    }
    return true;
  }
  SimPageMemorySource memory_{MemLoc::CPU, -1};
  std::string dir_;
  std::vector<std::unique_ptr<standalone::StandaloneServer>> servers_;
};

// Exercise the same API contract embedded and through the standalone IPC boundary.
class SimApiTest : public SimTest, public ::testing::WithParamInterface<bool> {};
INSTANTIATE_TEST_SUITE_P(EmbeddedAndStandalone, SimApiTest, ::testing::Bool());

TEST_F(SimTest, PlatformPreservesRegionSplittingAndNumaPlacement) {
  auto platform = MakePoolPlatform(Config().sim);
  PoolClientConfig config;
  BackendInstanceConfig dram;
  dram.tier = TierType::DRAM;
  dram.dram.buffer_sizes = {4 * kPage, 4 * kPage};
  dram.dram.max_mr_bytes = 2 * kPage;
  dram.dram.numa_nodes = {1, 3};
  auto engines = platform->CreateTransferEngine(config, {dram});
  auto backend = platform->CreateBackend(dram, kPage, config);
  ASSERT_NE(backend, nullptr);
  ASSERT_TRUE(backend->Init(engines.transfer.get()));
  ASSERT_EQ(backend->BufferCount(), 4u);
  EXPECT_EQ(backend->Capacity().total_bytes, 8 * kPage);
  for (uint32_t i = 0; i < backend->BufferCount(); ++i)
    EXPECT_EQ(backend->BufferRef(i).size, 2 * kPage);

  const auto source = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(2 * kPage)), 2 * kPage);
  for (uint32_t buffer : {2u, 3u, 0u}) {
    const auto key = std::to_string(buffer);
    const int numa = buffer >= 2 ? 3 : -1;
    const auto slot = backend->BatchAllocate({AllocateRequest{key, 2 * kPage, numa}}).front();
    ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
    ASSERT_EQ(slot.pages.size(), 2u);
    ASSERT_EQ(slot.pages.front().buffer_index, buffer);
    // Both source and tier are PROT_NONE; a payload access would fault.
    ASSERT_TRUE(engines.transfer->Transfer(
        {{source, 0, backend->BufferRef(buffer), 0, 2 * kPage, 0}}, nullptr));
    ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, key}}).front().success);
    EXPECT_TRUE(backend->Contains(key));
  }
}

TEST_P(SimApiTest, PublicApisNeverAccessPayloadAndRecordOutcomes) {
  auto config = Config();
  const auto ptr = Buffer(8 * kPage);
  auto client = Client(config, GetParam());
  ASSERT_TRUE(client->RegisterMemory(ptr, 8 * kPage));
  EXPECT_TRUE(client->Put("scalar", ptr, 2 * kPage));
  EXPECT_TRUE(client->Get("scalar", ptr, 2 * kPage));
  EXPECT_FALSE(client->Get("missing", ptr, kPage));
  EXPECT_EQ(client->BatchPut({"a", "b"}, {ptr, ptr + kPage}, {kPage, kPage}),
            (std::vector<bool>{true, true}));
  EXPECT_EQ(client->BatchGet({"a", "missing"}, {ptr, ptr}, {kPage, kPage}),
            (std::vector<bool>{true, false}));
  ASSERT_TRUE(client->SupportsRangedIO());
  EXPECT_EQ(client->BatchPutRanges({"range"}, {2 * kPage}, {{ptr, ptr + kPage}}, {{kPage, kPage}},
                                   {{0, kPage}}),
            std::vector<bool>{true});
  EXPECT_EQ(client->BatchGetRanges({"range"}, {{ptr, ptr + kPage}}, {{128, 128}},
                                   {{kPage - 64, 2 * kPage - 128}}),
            std::vector<bool>{true});
  EXPECT_TRUE(client->Clear());
  EXPECT_EQ(client->BatchExists({"a", "scalar", "range"}), std::vector<bool>(3, false));
  client->Close();

  std::ifstream trace(config.sim.trace_path);
  std::string line;
  bool saw_put = false, saw_partial = false;
  while (std::getline(trace, line)) {
    google::protobuf::Struct record;
    ASSERT_TRUE(google::protobuf::util::JsonStringToMessage(line, &record).ok());
    const auto& f = record.fields();
    if (f.at("api").string_value() == "put") {
      saw_put = true;
      EXPECT_EQ(f.at("bytes").number_value(), 2 * kPage);
      EXPECT_EQ(f.at("result_count").number_value(), 1);
      EXPECT_GE(f.at("elapsed_ns").number_value(), 3000000);
    }
    if (f.at("api").string_value() == "batch_get") {
      saw_partial = true;
      EXPECT_EQ(f.at("result_count").number_value(), 1);
    }
  }
  EXPECT_TRUE(saw_put && saw_partial);
}

TEST_P(SimApiTest, IndexerMetadataPreservesScalarTraceAndFlushFailure) {
  auto config = Config();
  auto client = Client(config, GetParam());
  bool invalid = true;
  size_t callbacks = 0;
  client->ConfigureKvIndexer(
      {"127.0.0.1:1", "sim-pool", 10, [&](const auto& keys) {
         ++callbacks;
         return std::vector<KvBlockMetadata>{
             {42, invalid ? std::optional<int64_t>(42) : std::nullopt, 16, {{1, keys}}}};
       }});
  const auto ptr = Buffer(kPage);
  ASSERT_TRUE(client->RegisterMemory(ptr, kPage));
  EXPECT_THROW(client->Put("key", ptr, kPage), std::invalid_argument);
  EXPECT_FALSE(client->Exists("key"));
  invalid = false;
  EXPECT_TRUE(client->Put("key", ptr, kPage));
  EXPECT_TRUE(client->Exists("key"));
  EXPECT_EQ(callbacks, 2u);
  EXPECT_FALSE(client->Flush());  // Indexer failure must survive the sim trace wrapper.
  client->Close();

  std::ifstream trace(config.sim.trace_path);
  std::string line;
  size_t puts = 0, failures = 0, flushes = 0;
  while (std::getline(trace, line)) {
    google::protobuf::Struct record;
    ASSERT_TRUE(google::protobuf::util::JsonStringToMessage(line, &record).ok());
    const auto& f = record.fields();
    const auto& api = f.at("api").string_value();
    EXPECT_NE(api, "batch_put");  // Scalar metadata forwarding must not add a second trace.
    if (api == "put") {
      ++puts;
      failures += f.at("exception").bool_value();
      EXPECT_EQ(f.at("result_count").number_value(), f.at("exception").bool_value() ? -1 : 1);
    }
    if (api == "flush") {
      ++flushes;
      EXPECT_EQ(f.at("result_count").number_value(), 0);
    }
  }
  EXPECT_EQ(puts, 2u);
  EXPECT_EQ(failures, 1u);
  EXPECT_EQ(flushes, 1u);
}

TEST_P(SimApiTest, VirtualGpuCallerLoadsAndOffloadsWithoutDevice) {
  for (auto medium : {UMBPMedium::DRAM, UMBPMedium::HBM}) {
    Profile(
        medium == UMBPMedium::HBM
            ? R"({"gpu_gpu":{"channel":"hbm","latency_ns":0,"bandwidth_bytes_per_second":1e12}})"
            : R"({"gpu_cpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12},
                       "cpu_gpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12}})");
    auto config = Config();
    config.distributed.emplace();
    config.distributed->medium = medium;
    config.distributed->hbm.capacity_bytes = 32 * kPage;
    auto client = Client(config, GetParam());
    const auto ptr = Buffer(kPage);
    ASSERT_TRUE(client->RegisterMemory(ptr, kPage, MemLoc::GPU, 0));
    EXPECT_TRUE(client->Put("gpu", ptr, kPage));
    EXPECT_TRUE(client->Get("gpu", ptr, kPage));
  }
}

TEST_P(SimApiTest, SsdApisKeepSharedStorageVirtualAndGpuRegistrationsWork) {
  SsdProfile();
  auto config = Config();
  config.ssd = SsdConfig().ssd.ssd;
  config.distributed.emplace();
  config.distributed->medium = UMBPMedium::SSD;
  config.distributed->master_config.node_id = "ssd-api";
  config.distributed->master_config.node_address = "127.0.0.1:0";
  config.distributed->ssd_staging_buffer_slots = 8;
  const auto ptr = Buffer(8 * kPage);
  for (bool gds : {false, true}) {
    ScopedEnv mode("UMBP_ENABLE_GDS", gds ? "1" : "0");
    auto client = Client(config, GetParam());
    ASSERT_TRUE(client->RegisterMemory(ptr, 8 * kPage));
    EXPECT_EQ(client->BatchPutRanges({"range"}, {2 * kPage}, {{ptr, ptr + kPage}}, {{kPage, kPage}},
                                     {{0, kPage}}),
              std::vector<bool>{true});
    EXPECT_EQ(client->BatchGetRanges({"range"}, {{ptr}}, {{128}}, {{kPage - 64}}),
              std::vector<bool>{true});
    EXPECT_FALSE(client->Get("range", ptr, 3 * kPage));
    EXPECT_FALSE(client->Get("missing", ptr, kPage));
    client->DeregisterMemory(ptr);
    ASSERT_TRUE(client->RegisterMemory(ptr, 8 * kPage, MemLoc::GPU, 0));
    ASSERT_TRUE(client->Put("gpu", ptr, kPage));
    const auto start = Clock::now();
    EXPECT_TRUE(client->Get("gpu", ptr, kPage));
    EXPECT_GE(Clock::now() - start, gds ? 7ms : 3ms);
    if (gds) {
      const auto ranged_start = Clock::now();
      EXPECT_EQ(client->BatchGetRanges({"gpu"}, {{ptr}}, {{128}}, {{64}}), std::vector<bool>{true});
      EXPECT_GE(Clock::now() - ranged_start, 7ms);
    }
    EXPECT_TRUE(client->Clear());
    EXPECT_EQ(client->BatchExists({"gpu", "range"}), std::vector<bool>(2, false));
    EXPECT_FALSE(std::filesystem::exists(config.ssd.storage_dir));
  }
}

TEST_F(SimTest, SsdSegmentCapacityReservationsAndClearPreserveControlContracts) {
  SsdProfile();
  SimTransferEngine engine(Config().sim.profile_path);
  auto backend = MakeSimSsdBackend(SsdConfig(), engine);
  ASSERT_TRUE(backend->Init(&engine));
  const auto available = [&] { return backend->Capacity().available_bytes; };
  const auto capacity = available();
  auto reserve = [&](const std::string& key) {
    return backend->BatchAllocate({AllocateRequest{key, kPage, -1, true}}).front();
  };
  // A 4 KiB value occupies a padded 4 KiB prefix and 4 KiB value extent.
  for (const char* key : {"a", "b", "c"}) {
    auto slot = reserve(key);
    ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
    ASSERT_TRUE(slot.file_ref.IsFile());
    ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, key}}).front().success);
  }
  EXPECT_EQ(available(), capacity - 6 * kPage);
  EXPECT_EQ(backend->DrainPendingEvents().size(), 3u);
  EXPECT_TRUE(backend->OwnsEvictionOrder());
  backend->Evict({"a"});
  EXPECT_EQ(available(), capacity - 6 * kPage);  // b keeps a's segment live.
  backend->Evict({"b"});
  EXPECT_EQ(available(), capacity - 2 * kPage);
  auto aborted = reserve("pending");
  ASSERT_TRUE(aborted.file_ref.IsFile());
  EXPECT_TRUE(backend->BatchAbort({aborted.slot_id}).front());
  EXPECT_FALSE(backend->Contains("pending"));
  EXPECT_EQ(available(), capacity - 2 * kPage);
  auto stale = reserve("pending");
  backend->ClearLocal();
  EXPECT_TRUE(backend->IsClearFullSyncPending());
  EXPECT_NE(reserve("blocked").outcome, AllocateOutcome::kSuccessAllocated);
  backend->ClearFullSyncAcked();
  auto current = reserve("pending");
  ASSERT_TRUE(current.file_ref.IsFile());
  EXPECT_NE(stale.file_ref.file_fd, current.file_ref.file_fd);
  EXPECT_FALSE(backend->BatchCommit({{stale.slot_id, "pending"}}).front().success);
  EXPECT_TRUE(backend->BatchAbort({stale.slot_id}).front());  // Abort remains idempotent.
  EXPECT_TRUE(backend->BatchCommit({{current.slot_id, "pending"}}).front().success);
  EXPECT_TRUE(backend->Contains("pending"));
  EXPECT_FALSE(std::filesystem::exists(SsdConfig().ssd.ssd.storage_dir));
}

TEST_F(SimTest, SsdMissingModelRollsBackAndUnsupportedBackendsFailFast) {
  SimTransferEngine engine(Config().sim.profile_path);  // cpu_cpu only.
  auto config = SsdConfig();
  auto backend = MakeSimSsdBackend(config, engine);
  ASSERT_TRUE(backend->Init(&engine));
  const auto available = backend->Capacity().available_bytes;
  // The failed prefix reservation falls back to staging; the failed commit
  // must return both disk accounting and the staging slot.
  auto slot = backend->BatchAllocate({AllocateRequest{"failed", kPage, -1, true}}).front();
  ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_FALSE(slot.file_ref.IsFile());
  EXPECT_FALSE(backend->BatchCommit({{slot.slot_id, "failed"}}).front().success);
  EXPECT_FALSE(backend->Contains("failed"));
  EXPECT_EQ(backend->Capacity().available_bytes, available);
  EXPECT_TRUE(backend->DrainPendingEvents().empty());
  for (const char* kind : {"spdk", "spdk_proxy"}) {
    config.ssd.ssd.ssd_backend = kind;
    EXPECT_THROW(MakeSimSsdBackend(config, engine), std::invalid_argument);
  }
  config.ssd.ssd.ssd_backend = "file";
  config.ssd.enabled = false;
  EXPECT_THROW(MakeSimSsdBackend(config, engine), std::invalid_argument);
}

TEST_F(SimTest, FilePathsPreserveGroupingBoundsAndRejectGpuWrites) {
  SsdProfile();
  SimTransferEngine engine(Config().sim.profile_path);
  auto* ptr = reinterpret_cast<void*>(Buffer(2 * kPage));
  const auto small = TransferRef::HostBytes(ptr, kPage);
  const auto large = TransferRef::HostBytes(ptr, 2 * kPage);
  const auto file = engine.RegisterFile(123, 0, 2 * kPage);
  const auto gpu = TransferRef::HostBytes(ptr, 2 * kPage, MemLoc::GPU, 0);
  EXPECT_FALSE(engine.CanHandle(gpu, file));
  auto items =
      std::vector<TransferItem>{{small, 0, engine.RegisterFile(123, 0, kPage), 0, kPage, 0},
                                {large, kPage, file, kPage, kPage, 1}};
  auto plans = engine.Plan(items);
  ASSERT_EQ(plans.plans.size(), 1u);
  EXPECT_EQ(plans.plans.front().src.size, 2 * kPage);
  EXPECT_EQ(plans.plans.front().dst.size, 2 * kPage);
  EXPECT_TRUE(engine.Transfer(items, nullptr));
  items.push_back({large, 0, engine.RegisterFile(124, 0, 2 * kPage), 0, kPage, 2});
  EXPECT_EQ(engine.Plan(items).plans.size(), 2u);  // Distinct files cannot merge.
  EXPECT_FALSE(engine.Transfer({{file, 0, small, kPage, 1, 0}}, nullptr));
  EXPECT_FALSE(
      engine.Transfer({{engine.RegisterFile(125, INT64_MAX, kPage), 0, small, 0, 1, 0}}, nullptr));
  const auto start = Clock::now();
  EXPECT_TRUE(engine.Transfer({{file, 0, gpu, 0, kPage, 0}}, nullptr));
  EXPECT_GE(Clock::now() - start, 7ms);
  EXPECT_FALSE(engine.Transfer({{TransferRef::File(123, 0, kPage), 0, gpu, 0, kPage, 0}},
                               nullptr));  // GDS reads require a registered handle.
}

TEST_F(SimTest, SsdPayloadCurveIsOptionalAndSeparateFromDirectIo) {
  SsdProfile();
  SimTransferEngine legacy(Config().sim.profile_path);
  EXPECT_TRUE(legacy.SimulateStorage(true, kPage));
  Profile(R"({"file_cpu_staged":{"channel":"disk","latency_ns":0,
      "bandwidth_bytes_per_second":1e12}})");
  SimTransferEngine staged(Config().sim.profile_path);
  EXPECT_TRUE(staged.SimulateStorage(true, kPage));
  EXPECT_TRUE(staged.SimulateStorage(true, kPage, 1, false));  // Legacy staged-only estimate.
  EXPECT_FALSE(
      staged.CanHandle(TransferRef::File(1, 0, kPage),
                       TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage)));
  EXPECT_FALSE(staged.SimulateStorage(false, kPage));
  Profile(R"({"file_cpu_staged":{"channel":"disk","latency_ns":50000000,
      "bandwidth_bytes_per_second":1e12},
      "file_cpu_staged_no_crc":{"channel":"disk","latency_ns":0,
      "log_size_latency_ns":20000000,"batch_log_size_latency_ns":5000000,
      "bandwidth_bytes_per_second":1e12}})");
  SimTransferEngine variants(Config().sim.profile_path);
  auto start = Clock::now();
  EXPECT_TRUE(variants.SimulateStorage(true, 2 * kPage, 1, false));
  EXPECT_GE(Clock::now() - start, 25ms);
  EXPECT_LT(Clock::now() - start, 40ms);
  start = Clock::now();
  EXPECT_TRUE(variants.SimulateStorage(true, 4 * kPage, 2, false));
  EXPECT_GE(Clock::now() - start, 45ms);  // Batch latency is charged once, not per I/O.
  EXPECT_LT(Clock::now() - start, 60ms);
  start = Clock::now();
  EXPECT_TRUE(variants.SimulateStorage(true, 2 * kPage));
  EXPECT_GE(Clock::now() - start, 50ms);
}

TEST_F(SimTest, DisabledSsdChecksumsUseTheNoCrcCurve) {
  Profile(R"({"cpu_file_staged":{"channel":"disk","latency_ns":0,
      "bandwidth_bytes_per_second":1e12},
      "file_cpu_staged_no_crc":{"channel":"disk","latency_ns":0,
      "bandwidth_bytes_per_second":1e12}})");
  SimTransferEngine engine(Config().sim.profile_path);
  auto config = SsdConfig();
  config.ssd.ssd.verify_crc = false;
  auto backend = MakeSimSsdBackend(config, engine);
  ASSERT_TRUE(backend->Init(&engine));
  const auto slot = backend->BatchAllocate({AllocateRequest{"no-crc", kPage, -1, true}}).front();
  ASSERT_TRUE(slot.file_ref.IsFile());
  ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, "no-crc"}}).front().success);
  EXPECT_TRUE(backend->BatchResolve({"no-crc"}, false, false, ResolveReader::kLocal).front().found);
}

TEST_F(SimTest, GdsSingleCallerKeepsBatchCopyAndLogCosts) {
  Profile(R"({"file_gpu":{"channel":"disk","latency_ns":20000000,
    "copy_latency_ns":15000000,"log_size_latency_ns":8000000,
    "batch_log_size_latency_ns":10000000,"bandwidth_bytes_per_second":512000}})");
  SimTransferEngine engine(Config().sim.profile_path);
  const auto file = engine.RegisterFile(1, 0, 4 * kPage);
  const auto gpu =
      TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(4 * kPage)), 4 * kPage, MemLoc::GPU, 0);
  const auto started = Clock::now();
  ASSERT_TRUE(engine.Transfer(
      {{file, 0, gpu, 0, 2 * kPage, 0}, {file, 2 * kPage, gpu, 2 * kPage, 2 * kPage, 1}}, nullptr));
  // 30ms batch + 2 * 23ms private copy + 32ms byte service, all inline.
  EXPECT_GE(Clock::now() - started, 105ms);
  EXPECT_LT(Clock::now() - started, 150ms);
}

TEST_F(SimTest, GdsNewReaderDelaysActiveCompletionAndRejectsOverflow) {
  Profile(R"({"file_gpu":{"channel":"disk","latency_ns":0,
    "bandwidth_bytes_per_second":20480}})");
  SimTransferEngine engine(Config().sim.profile_path);
  const auto file = engine.RegisterFile(1, 0, kPage);
  const auto gpu =
      TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage, MemLoc::GPU, 0);
  std::promise<Clock::time_point> entered;
  auto first = std::async(std::launch::async, [&] {
    entered.set_value(Clock::now());
    return engine.Transfer({{file, 0, gpu, 0, kPage, 0}}, nullptr);
  });
  const auto started = entered.get_future().get();
  std::this_thread::sleep_for(50ms);
  const auto huge = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  EXPECT_FALSE(
      engine.Transfer({{engine.RegisterFile(2, 0, huge), 0,
                        TransferRef::HostBytes(gpu.host_ptr, huge, MemLoc::GPU, 0), 0, huge, 1}},
                      nullptr));
  auto second = std::async(std::launch::async,
                           [&] { return engine.Transfer({{file, 0, gpu, 0, kPage, 2}}, nullptr); });
  EXPECT_EQ(first.wait_for(230ms), std::future_status::timeout);
  EXPECT_TRUE(first.get());
  EXPECT_GE(Clock::now() - started, 310ms);  // First now finishes near 350ms, not 200ms.
  EXPECT_TRUE(second.get());
  EXPECT_LT(Clock::now() - started, 550ms);
}

TEST_F(SimTest, GdsAndOrdinarySameChannelReservationsDoNotOverlap) {
  Profile(R"({"file_gpu":{"channel":"disk","latency_ns":0,"bandwidth_bytes_per_second":20480},
    "cpu_gpu":{"channel":"disk","latency_ns":0,"bandwidth_bytes_per_second":20480,
    "interleave_copies":true}})");
  SimTransferEngine engine(Config().sim.profile_path);
  const auto file = engine.RegisterFile(1, 0, kPage);
  const auto gpu =
      TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage, MemLoc::GPU, 0);
  std::promise<Clock::time_point> entered;
  auto first = std::async(std::launch::async, [&] {
    entered.set_value(Clock::now());
    return engine.Transfer({{file, 0, gpu, 0, kPage, 0}}, nullptr);
  });
  const auto started = entered.get_future().get();
  std::this_thread::sleep_for(50ms);
  const auto host = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage);
  auto write = std::async(std::launch::async,
                          [&] { return engine.Transfer({{host, 0, gpu, 0, kPage, 0}}, nullptr); });
  std::this_thread::sleep_for(20ms);
  auto later = std::async(std::launch::async,
                          [&] { return engine.Transfer({{file, 0, gpu, 0, kPage, 1}}, nullptr); });
  EXPECT_EQ(write.wait_for(250ms), std::future_status::timeout);
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(write.get());
  EXPECT_GE(Clock::now() - started, 350ms);
  EXPECT_TRUE(later.get());
  EXPECT_GE(Clock::now() - started, 550ms);  // 200ms GDS, 200ms write, then 200ms GDS.
  EXPECT_LT(Clock::now() - started, 900ms);
}

TEST_F(SimTest, NativeSsdQueuesIoAndKeepsChecksumWorkPrivate) {
  Profile(R"({"file_cpu_staged":{"channel":"disk","latency_ns":200000000,
      "bandwidth_bytes_per_second":1e12,"serialize_latency":true},
      "file_cpu_staged_no_crc":{"channel":"disk","latency_ns":80000000,
      "bandwidth_bytes_per_second":1e12,"serialize_latency":true}})");
  SimTransferEngine engine(Config().sim.profile_path);
  std::promise<void> start;
  const auto gate = start.get_future().share();
  std::atomic<int> ready{0};
  auto read = [&] {
    ++ready;
    gate.wait();
    return engine.SimulateStorage(true, kPage);
  };
  auto first = std::async(std::launch::async, read);
  auto second = std::async(std::launch::async, read);
  const bool both_ready = Await([&] { return ready == 2; });
  const auto submitted = Clock::now();
  start.set_value();
  ASSERT_TRUE(both_ready);
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  // Two 80 ms I/Os queue; the last caller then pays its private 120 ms checksum.
  EXPECT_GE(Clock::now() - submitted, 240ms);
  EXPECT_LT(Clock::now() - submitted, 360ms);
}

TEST_F(SimTest, SsdReadLatencyOverlapsButBandwidthAndWritesQueue) {
  for (const auto [read, bandwidth, serial] :
       {std::tuple{true, false, false}, std::tuple{true, true, false},
        std::tuple{false, false, false}, std::tuple{true, false, true}}) {
    const auto curve = std::string(R"({"channel":"disk","latency_ns":)") +
                       (bandwidth ? "0" : "100000000") + R"(,"bandwidth_bytes_per_second":)" +
                       (bandwidth ? "40960" : "1e12") + "}";
    const auto read_curve =
        serial ? curve.substr(0, curve.size() - 1) + ",\"serialize_latency\":true}" : curve;
    Profile("{\"file_cpu\":" + read_curve + ",\"cpu_file\":" + curve + "}");
    SimTransferEngine engine(Config().sim.profile_path);
    std::promise<void> start;
    const auto gate = start.get_future().share();
    std::vector<std::future<bool>> pending;
    for (int i = 0; i < 4; ++i)
      pending.push_back(std::async(std::launch::async, [&] {
        gate.wait();
        return engine.SimulateStorage(read, kPage, 1, false);
      }));
    const auto submitted = Clock::now();
    start.set_value();
    for (auto& call : pending) EXPECT_TRUE(call.get());
    if (read && !bandwidth && !serial) {
      EXPECT_GE(Clock::now() - submitted, 100ms);
      EXPECT_LT(Clock::now() - submitted, 300ms);
    } else {
      EXPECT_GE(Clock::now() - submitted, 400ms);
    }
  }
  SimTransferEngine mixed(Config().sim.profile_path);
  const auto host = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage);
  const auto file = TransferRef::File(1, 0, kPage);
  const auto start = Clock::now();
  EXPECT_TRUE(
      mixed.Transfer({{file, 0, host, 0, kPage, 0}, {host, 0, file, 0, kPage, 1}}, nullptr));
  EXPECT_GE(Clock::now() - start, 200ms);
}

TEST_F(SimTest, GdsRegistrationCostEndsWithTheLastReference) {
  Profile(R"({"file_gpu":{"channel":"disk","latency_ns":0,
      "bandwidth_bytes_per_second":1e12,"registration_latency_ns":100000000}})");
  SimTransferEngine engine(Config().sim.profile_path);
  const auto first_start = Clock::now();
  auto first = engine.RegisterFile(1, 0, kPage);
  EXPECT_GE(Clock::now() - first_start, 100ms);
  const auto cached_start = Clock::now();
  auto second = engine.RegisterFile(1, kPage, kPage);
  engine.Deregister(first);
  auto third = engine.RegisterFile(1, 0, kPage);
  EXPECT_EQ(first.gds_handle, third.gds_handle);
  EXPECT_LT(Clock::now() - cached_start, 100ms);
  engine.Deregister(second);
  engine.Deregister(third);
  const auto next_start = Clock::now();
  EXPECT_TRUE(engine.RegisterFile(1, 0, kPage).gds_handle);
  EXPECT_GE(Clock::now() - next_start, 100ms);
}

TEST_F(SimTest, SsdSingleFlightCopyFailureWakesWholeAndRangeFollowers) {
  // No cpu_cpu model: the leader reads successfully, but simulated follower
  // fan-out fails without accessing its PROT_NONE staging pages.
  Profile(R"({"cpu_file":{"channel":"disk","latency_ns":0,"bandwidth_bytes_per_second":1e12},
      "file_cpu":{"channel":"disk","latency_ns":200000000,"bandwidth_bytes_per_second":1e12}})");
  for (bool ranged : {false, true}) {
    SimTransferEngine engine(Config().sim.profile_path);
    auto backend = MakeSimSsdBackend(SsdConfig(), engine);
    ASSERT_TRUE(backend->Init(&engine));
    auto slot = backend->BatchAllocate({AllocateRequest{"shared", 4 * kPage, -1, true}}).front();
    ASSERT_TRUE(slot.file_ref.IsFile());
    ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, "shared"}}).front().success);
    // Local readers of the same bytes share one stage, so the follower is a
    // remote whole read or a narrower local window.
    const std::vector<ObjectExtent> lead{{kPage, 2 * kPage}}, narrow{{kPage, kPage}};
    auto read = [&](ResolveReader reader, const std::vector<ObjectExtent>* extents) {
      return backend->BatchResolve({"shared"}, false, false, reader, extents).front();
    };
    auto metric = [&](const char* name) {
      for (const auto& sample : backend->SampleMetrics())
        if (sample.labels.front().second == name) return sample.value;
      return uint64_t{0};
    };
    auto leader =
        std::async(std::launch::async, read, ResolveReader::kLocal, ranged ? &lead : nullptr);
    ASSERT_TRUE(Await([&] { return metric("single_flight_lead") != 0; }));
    auto follower = std::async(std::launch::async, read,
                               ranged ? ResolveReader::kLocal : ResolveReader::kRemote,
                               ranged ? &narrow : nullptr);
    ASSERT_TRUE(Await([&] { return metric("single_flight_merged") != 0; }));
    EXPECT_EQ(backend->Evict({"shared"}).front().bytes_freed, 0u);
    ASSERT_EQ(follower.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(follower.get().outcome, ResolveOutcome::kFailed);
    auto loaded = leader.get();
    ASSERT_TRUE(loaded.found);
    // Whole reads lease the key; extent holds retain only their private staging
    // span, so deleting the original SSD record is safe while the extent lives.
    if (ranged)
      EXPECT_NE(backend->Evict({"shared"}).front().bytes_freed, 0u);
    else
      EXPECT_EQ(backend->Evict({"shared"}).front().bytes_freed, 0u);
    loaded.hold.reset();
    if (!ranged)
      ASSERT_TRUE(Await([&] { return backend->Evict({"shared"}).front().bytes_freed != 0; }));
  }
}

TEST_F(SimTest, StandaloneRanksShareCapacityLruAndRegistrationLifetime) {
  auto config = Config();
  config.dram.high_watermark = 0.6;
  config.dram.low_watermark = 0.5;
  standalone::StandaloneServer server(config, RankConfig().standalone_process->address);
  ASSERT_TRUE(server.Start());
  auto rank0 = CreateUMBPClient(RankConfig());
  auto other = RankConfig();
  other.sim.trace_path = dir_ + "/rank1.jsonl";
  auto rank1 = CreateUMBPClient(other);
  const auto ptr = Buffer(8 * kPage);
  // Identical virtual addresses in separate ranks must remain independent registrations.
  ASSERT_TRUE(rank0->RegisterMemory(ptr, 8 * kPage));
  ASSERT_TRUE(rank1->RegisterMemory(ptr, 8 * kPage));
  ASSERT_TRUE(rank0->Put("a", ptr, 8 * kPage));
  ASSERT_TRUE(rank1->Put("b", ptr, 8 * kPage));
  ASSERT_TRUE(rank1->Get("a", ptr, 8 * kPage));  // Touch a; b is now the oldest.
  ASSERT_TRUE(rank1->Put("c", ptr, 8 * kPage));
  ASSERT_TRUE(Await([&] { return !rank0->Exists("b"); }));
  EXPECT_EQ(rank1->BatchExists({"a", "b", "c"}), (std::vector<bool>{true, false, true}));
  rank0->Close();
  EXPECT_TRUE(rank1->Exists("a"));  // Rank exit does not clear the shared tier.
  rank1->DeregisterMemory(ptr);
  EXPECT_FALSE(rank1->Get("a", ptr, 8 * kPage));
  EXPECT_TRUE(rank1->Clear());
  EXPECT_FALSE(rank1->Exists("c"));
}

TEST_F(SimTest, StandaloneLookupsReportMissesOnceTheLookupTimeoutPasses) {
  const TestProcess server("SimTest.DISABLED_ServeAndLinger", "UMBP_TEST_SERVER_ADDRESS",
                           RankConfig().standalone_process->address);
  auto rank = RankConfig();
  rank.standalone_process->lookup_timeout_ms = 500;
  auto client = CreateUMBPClient(rank);
  const auto ptr = Buffer(kPage);
  ASSERT_TRUE(client->RegisterMemory(ptr, kPage));
  ASSERT_TRUE(client->Put("k", ptr, kPage));
  EXPECT_TRUE(client->Exists("k"));
  EXPECT_EQ(client->BatchExists({"k", "x"}), std::vector<bool>({true, false}));
  EXPECT_EQ(client->BatchExistsConsecutive({"k", "x"}), 1u);

  server.Freeze();
  const auto start = Clock::now();
  auto lookups = std::async(std::launch::async, [&] {
    return !client->Exists("k") && client->BatchExists({"k"}) == std::vector<bool>({false}) &&
           client->BatchExistsConsecutive({"k"}) == 0;
  });
  EXPECT_EQ(lookups.wait_for(10s), std::future_status::ready);
  EXPECT_GE(Clock::now() - start, 1400ms);  // each waits 500 ms
  kill(server.pid, SIGCONT);                // ends a lookup the deadline did not
  EXPECT_TRUE(lookups.get());
  EXPECT_TRUE(Await([&] { return client->Exists("k"); }));
}

// A client with two regions and a KV Indexer configuration, reaching its server
// through a proxy, so a test can restart the server and steer the restore.
class SimRestartTest : public SimTest {
 protected:
  void SetUp() override {
    SimTest::SetUp();
    target_ = "unix:" + dir_ + "/target.sock";
    server_ = std::make_unique<standalone::StandaloneServer>(Config(), target_);
    ASSERT_TRUE(server_->Start());
    auto rank = RankConfig();
    rank.standalone_process->startup_timeout_ms = 1000;
    proxy_ = std::make_unique<StandaloneProxy>(rank.standalone_process->address, target_);
    client_ = CreateUMBPClient(rank);
    client_->ConfigureKvIndexer({"127.0.0.1:1", "sim-pool", 10, BlockPerKey});
    ptr_ = Buffer(2 * kPage);
    ASSERT_TRUE(client_->RegisterMemory(ptr_, kPage));
    ASSERT_TRUE(client_->RegisterMemory(ptr_ + kPage, kPage));
  }
  void TearDown() override {
    if (proxy_) proxy_->Connect(target_);  // drops the hook and the locals it refers to
    client_.reset();
    proxy_.reset();
    server_.reset();
    SimTest::TearDown();
  }
  void Restart(StandaloneProxy::Hook hook) {
    server_->Shutdown();
    server_ = std::make_unique<standalone::StandaloneServer>(Config(), target_);
    ASSERT_TRUE(server_->Start());
    proxy_->Connect(target_, std::move(hook));
  }
  std::string target_;
  std::unique_ptr<standalone::StandaloneServer> server_;
  std::unique_ptr<StandaloneProxy> proxy_;
  std::unique_ptr<IUMBPClient> client_;
  uintptr_t ptr_ = 0;
};

TEST_F(SimRestartTest, NoCallWaitsWhileTheClientRegistersAgain) {
  std::atomic<bool> registering{false}, release{false};
  Restart([&](const std::string& method, const std::string&, const auto& forward) {
    if (method == "RegisterMemory") {
      registering = true;
      while (!release) std::this_thread::sleep_for(1ms);
    }
    return forward();
  });
  auto start = Clock::now();
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));  // tells the client of the restart
  EXPECT_LT(Clock::now() - start, 5s);
  ASSERT_TRUE(Await([&] { return registering.load(); }));
  start = Clock::now();
  EXPECT_FALSE(client_->Put("second", ptr_, kPage));
  EXPECT_FALSE(client_->Get("second", ptr_, kPage));
  EXPECT_FALSE(client_->Exists("second"));
  EXPECT_EQ(client_->BatchExistsConsecutive({"second"}), 0u);
  auto clear = std::async(std::launch::async, [&] { return client_->Clear(); });
  EXPECT_EQ(clear.wait_for(5s), std::future_status::ready);
  EXPECT_LT(Clock::now() - start, 5s);
  release = true;
  EXPECT_FALSE(clear.get());
  EXPECT_TRUE(Await([&] { return client_->Put("third", ptr_ + kPage, kPage); }));
}

// What the dead server had asked its NIC for can still arrive in that memory.
TEST_F(SimRestartTest, CallCutOffByTheServersDeathKeepsItsMemoryAMomentLonger) {
  Restart([](const std::string& method, const std::string&, const auto& forward) {
    return method == "Get" ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "killed") : forward();
  });
  EXPECT_FALSE(client_->Put("key", ptr_, kPage));  // tells the client of the restart
  ASSERT_TRUE(Await([&] { return client_->Put("key", ptr_, kPage); }));
  const auto start = Clock::now();
  EXPECT_FALSE(client_->Get("key", ptr_, kPage));
  EXPECT_GE(Clock::now() - start, 500ms);
}

TEST_F(SimRestartTest, RegistrationMayTakeLongerThanTheServersStart) {
  // Pinning a big pool takes minutes.
  std::atomic<int> registrations{0};
  Restart([&](const std::string& method, const std::string&, const auto& forward) {
    if (method == "RegisterMemory" && ++registrations == 2) std::this_thread::sleep_for(1200ms);
    return forward();
  });
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));
  EXPECT_TRUE(Await([&] { return client_->Put("second", ptr_ + kPage, kPage); }));
  EXPECT_EQ(registrations.load(), 2);  // each region once
}

TEST_F(SimRestartTest, ClientRegistersAgainAfterARegionWasRefused) {
  // Holding the first region, the server then knows the client in part.
  std::atomic<int> registrations{0};
  Restart([&](const std::string& method, const std::string&, const auto& forward) {
    if (method == "RegisterMemory" && ++registrations == 2)
      return grpc::Status(grpc::StatusCode::UNAVAILABLE, "refused once");
    return forward();
  });
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));
  Await([&] { return registrations == 2; });
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));
  Await([&] { return registrations == 4; });
  EXPECT_TRUE(Await([&] { return client_->Put("second", ptr_ + kPage, kPage); }));
  EXPECT_EQ(registrations.load(), 4);
}

TEST_F(SimRestartTest, ClientRegistersAgainAfterARestartBetweenTwoRegions) {
  // The server restarts again once the first region is in, so registering seems
  // to succeed while the new process lacks that region.
  std::atomic<bool> restarted{false};
  Restart([&](const std::string& method, const std::string&, const auto& forward) {
    const auto status = forward();
    if (method == "RegisterMemory" && !restarted.exchange(true)) Restart(nullptr);
    return status;
  });
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));
  EXPECT_TRUE(Await([&] { return client_->Put("second", ptr_, kPage); }));
  EXPECT_TRUE(restarted);
  EXPECT_TRUE(client_->Put("third", ptr_ + kPage, kPage));
}

TEST_F(SimRestartTest, ClientConfiguresTheKvIndexerAgainUntilThatSucceeds) {
  std::atomic<int> configures{0};
  Restart([&](const std::string& method, const std::string&, const auto& forward) {
    if (method == "ConfigureKvIndexer" && ++configures == 1)
      return grpc::Status(grpc::StatusCode::UNAVAILABLE, "refused once");
    return forward();
  });
  bool stored = false;
  EXPECT_NO_THROW(stored = Await([&] { return client_->Put("key", ptr_, kPage); }));
  EXPECT_TRUE(stored);
  EXPECT_EQ(configures.load(), 2);
}

// Such a put can be under way when the server restarts, and has to be refused
// rather than called invalid, which the client throws at the engine.
TEST_F(SimRestartTest, ServerWithoutTheKvIndexerRefusesMetadataPuts) {
  Restart(nullptr);
  auto stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(target_, grpc::InsecureChannelCredentials()));
  {
    grpc::ClientContext context;
    ::umbp::RegisterMemoryRequest request;
    request.set_client_id("raw");
    request.set_worker_base(ptr_);
    request.set_size(kPage);
    request.set_kind(::umbp::MEMORY_KIND_VIRTUAL);
    request.set_device_id(-1);
    ::umbp::BoolResponse response;
    ASSERT_TRUE(stub->RegisterMemory(&context, request, &response).ok() && response.ok());
  }
  grpc::ClientContext context;
  ::umbp::BatchDataRequest request;
  request.set_client_id("raw");
  request.add_keys("key");
  request.add_shm_offsets(0);
  request.add_sizes(kPage);
  request.add_region_bases(ptr_);
  request.add_kv_blocks()->set_hash(1);
  ::umbp::BatchBoolResponse response;
  ASSERT_TRUE(stub->BatchPut(&context, request, &response).ok());
  EXPECT_TRUE(response.client_unknown());
  ASSERT_EQ(response.ok_size(), 1);
  EXPECT_FALSE(response.ok(0));
}

TEST_F(SimRestartTest, MemoryDeregisteredDuringTheOutageStaysOut) {
  server_->Shutdown();
  proxy_.reset();
  EXPECT_NO_THROW(client_->DeregisterMemory(ptr_));
  proxy_ = std::make_unique<StandaloneProxy>(RankConfig().standalone_process->address, target_);
  Restart(nullptr);
  // The indexer configuration comes after the regions would have.
  EXPECT_TRUE(Await([&] { return client_->RegisterMemory(ptr_ + kPage, kPage); }));
  EXPECT_TRUE(Await([&] { return client_->Put("other", ptr_ + kPage, kPage); }));
  EXPECT_FALSE(client_->Put("key", ptr_, kPage));
}

TEST_F(SimRestartTest, CloseEndsARegistrationThatIsNotAnswered) {
  struct State {
    std::atomic<bool> registering{false}, release{false};
  };
  const auto state = std::make_shared<State>();  // the hook outlives this test's locals
  Restart([state](const std::string& method, const std::string&, const auto& forward) {
    if (method == "RegisterMemory") {
      state->registering = true;
      while (!state->release) std::this_thread::sleep_for(1ms);
    }
    return forward();
  });
  EXPECT_FALSE(client_->Put("first", ptr_, kPage));  // tells the client of the restart
  ASSERT_TRUE(Await([&] { return state->registering.load(); }));
  auto closed = std::async(std::launch::async, [&] { client_->Close(); });
  EXPECT_EQ(closed.wait_for(3s), std::future_status::ready);
  state->release = true;
}

TEST_F(SimRestartTest, CallsAfterCloseAreRefused) {
  client_->Close();
  EXPECT_FALSE(client_->ReportExternalKvBlocks({"hash"}, TierType::HBM));
  EXPECT_FALSE(client_->RevokeExternalKvBlocks({"hash"}, TierType::HBM));
  EXPECT_FALSE(client_->RevokeAllExternalKvBlocksAtTier(TierType::HBM));
  EXPECT_TRUE(client_->MatchExternalKv({"hash"}).empty());
  EXPECT_TRUE(client_->GetExternalKvHitCounts({"hash"}).empty());
}

// The data calls of busy engines overlap without end. One that starts, or registers
// again after a restart, or exits, still gets its turn.
class SimMediumTest : public SimTest, public ::testing::WithParamInterface<UMBPMedium> {};
INSTANTIATE_TEST_SUITE_P(DramAndSsd, SimMediumTest,
                         ::testing::Values(UMBPMedium::DRAM, UMBPMedium::SSD));

TEST_P(SimMediumTest, StandaloneRegistrationAndReleaseGetTheirTurn) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":20000000,"bandwidth_bytes_per_second":1e12},
      "file_cpu":{"channel":"disk","latency_ns":100000000,"bandwidth_bytes_per_second":1e12},
      "cpu_file":{"channel":"disk","latency_ns":1000000,"bandwidth_bytes_per_second":1e12}})");
  auto config = Config();
  config.ssd = SsdConfig().ssd.ssd;
  config.ssd.enabled = GetParam() == UMBPMedium::SSD;
  config.distributed.emplace();
  config.distributed->medium = GetParam();
  config.distributed->ssd_staging_buffer_slots = 8;
  standalone::StandaloneServer server(config, RankConfig().standalone_process->address);
  ASSERT_TRUE(server.Start());
  auto busy = CreateUMBPClient(RankConfig());
  auto other = RankConfig();
  other.sim.trace_path = dir_ + "/rank1.jsonl";
  auto late = CreateUMBPClient(other);
  const auto ptr = Buffer(9 * kPage);
  ASSERT_TRUE(busy->RegisterMemory(ptr, 8 * kPage));
  ASSERT_TRUE(busy->Put("key", ptr, kPage));
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i)
    threads.emplace_back([&, i] {
      while (!stop) busy->Get("key", ptr + i * kPage, kPage);
    });
  std::this_thread::sleep_for(100ms);
  auto turn = std::async(std::launch::async, [&] {
    const bool registered = late->RegisterMemory(ptr + 8 * kPage, kPage);
    late->DeregisterMemory(ptr + 8 * kPage);
    return registered && late->Flush() && late->Clear();  // these want the store for themselves
  });
  EXPECT_EQ(turn.wait_for(4s), std::future_status::ready);
  stop = true;
  for (auto& thread : threads) thread.join();
  EXPECT_TRUE(turn.get());
}

// Nor does it wait for a data call that takes long, for example one to a slow node, and
// the data calls of the others do not wait for it.
TEST_F(SimTest, StandaloneRegistrationAndReleaseDoNotWaitForALongDataCallOfAnother) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,
                         "bandwidth_bytes_per_second":[16384,32768,49152]}})");
  standalone::StandaloneServer server(Config(), RankConfig().standalone_process->address);
  ASSERT_TRUE(server.Start());
  auto busy = CreateUMBPClient(RankConfig());
  auto other = RankConfig();
  other.sim.trace_path = dir_ + "/rank1.jsonl";
  auto late = CreateUMBPClient(other);
  const auto ptr = Buffer(18 * kPage);
  ASSERT_TRUE(busy->RegisterMemory(ptr, 17 * kPage));
  auto slow = std::async(std::launch::async, [&] { return busy->Put("slow", ptr, 16 * kPage); });
  std::this_thread::sleep_for(200ms);
  EXPECT_TRUE(late->RegisterMemory(ptr + 17 * kPage, kPage));
  EXPECT_TRUE(busy->Put("quick", ptr + 16 * kPage, kPage));
  late->DeregisterMemory(ptr + 17 * kPage);
  EXPECT_EQ(slow.wait_for(0s), std::future_status::timeout);  // it takes 4 s
  EXPECT_TRUE(slow.get());
}

// A worker that dies leaves calls behind. Its memory is released once the server is done
// with those, nobody else waits for that, and nothing that is still in the queue is
// registered for it.
TEST_F(SimTest, StandaloneServerIsDoneWithAClientThatExited) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":16384}})");
  const auto address = RankConfig().standalone_process->address;
  standalone::StandaloneServer server(Config(), address);
  ASSERT_TRUE(server.Start());
  int death_notice = -1;
  std::string error;
  const int lifeline = standalone::OpenLifeline(standalone::DeriveFdSocketPath(address), "gone",
                                                1000, &death_notice, &error);
  ASSERT_GE(lifeline, 0) << error;
  close(death_notice);
  auto stub = ::umbp::UMBPStandalone::NewStub(
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
  const auto ptr = Buffer(8 * kPage);
  const auto registers = [&] {
    grpc::ClientContext context;
    ::umbp::RegisterMemoryRequest request;
    request.set_client_id("gone");
    request.set_worker_base(ptr);
    request.set_size(8 * kPage);
    request.set_kind(::umbp::MEMORY_KIND_VIRTUAL);
    request.set_device_id(-1);
    ::umbp::BoolResponse response;
    return stub->RegisterMemory(&context, request, &response).ok() && response.ok();
  };
  EXPECT_TRUE(registers());
  auto left = std::async(std::launch::async, [&] {
    grpc::ClientContext context;
    ::umbp::PutRequest request;
    request.set_key("left");
    request.set_client_id("gone");
    request.set_size(8 * kPage);  // 2 s
    request.set_region_base(ptr);
    ::umbp::BoolResponse response;
    return stub->Put(&context, request, &response).ok() && response.ok();
  });
  std::this_thread::sleep_for(200ms);
  close(lifeline);
  std::this_thread::sleep_for(100ms);  // for the server to see that before the next one comes
  EXPECT_TRUE(Await([&] { return !registers(); }));
  auto next = CreateUMBPClient(RankConfig());
  EXPECT_TRUE(next->RegisterMemory(ptr, kPage));
  EXPECT_EQ(left.wait_for(0s), std::future_status::timeout);
  EXPECT_TRUE(left.get());
}

// A process of the test below: a server that on SIGUSR1 leaves one behind which keeps
// its connections open.
TEST_F(SimTest, DISABLED_ServeAndLinger) {
  const char* address = std::getenv("UMBP_TEST_SERVER_ADDRESS");
  if (address == nullptr) GTEST_SKIP();
  std::signal(SIGUSR1, [](int) {
    if (fork() == 0) Linger();
  });
  standalone::StandaloneServer server(Config(), address);
  std::filesystem::remove_all(dir_);  // nobody will once this is killed
  ASSERT_TRUE(server.Start());
  while (true) pause();
}

// The kernel frees a killed server's memory before it closes its connections, which
// takes half a minute for a big pool. An engine must not wait for that, nor its
// scheduler, whose client only looks up and has no memory registered.
TEST_F(SimTest, CallsEndWithTheServerNotWithItsConnections) {
  const TestProcess server("SimTest.DISABLED_ServeAndLinger", "UMBP_TEST_SERVER_ADDRESS",
                           RankConfig().standalone_process->address);
  constexpr int kClients = 4;
  const auto ptr = Buffer(kClients * kPage);
  std::vector<std::shared_ptr<IUMBPClient>> clients;
  for (int i = 0; i < kClients; ++i) {
    auto config = RankConfig();
    config.sim.trace_path = dir_ + "/rank" + std::to_string(i) + ".jsonl";
    config.standalone_process->startup_timeout_ms = 30000;
    clients.emplace_back(CreateUMBPClient(config));
    if (i == 0) continue;
    ASSERT_TRUE(clients.back()->RegisterMemory(ptr + i * kPage, kPage));
    ASSERT_TRUE(clients.back()->Put("key" + std::to_string(i), ptr + i * kPage, kPage));
  }
  EXPECT_TRUE(clients[0]->Exists("key1"));
  kill(server.pid, SIGUSR1);
  std::this_thread::sleep_for(300ms);
  kill(server.pid, SIGKILL);
  std::vector<std::future<bool>> calls;
  for (int i = 0; i < kClients; ++i) {
    calls.push_back(std::async(std::launch::async, [&, i] {
      return clients[i]->Exists("key1") || clients[i]->Get("key1", ptr + i * kPage, kPage);
    }));
  }
  for (auto& call : calls) EXPECT_EQ(call.wait_for(3s), std::future_status::ready);
  kill(-server.pid, SIGKILL);  // closes the connections
  for (auto& call : calls) EXPECT_FALSE(call.get());
}

// Close() waits for the data calls, and is then the only one to look for the server's death.
TEST_F(SimTest, CloseEndsADataCallWhoseServerDies) {
  const TestProcess server("SimTest.DISABLED_ServeAndLinger", "UMBP_TEST_SERVER_ADDRESS",
                           RankConfig().standalone_process->address);
  auto client = CreateUMBPClient(RankConfig());
  const auto ptr = Buffer(kPage);
  ASSERT_TRUE(client->RegisterMemory(ptr, kPage));
  kill(server.pid, SIGUSR1);
  std::this_thread::sleep_for(300ms);
  server.Freeze();
  auto put = std::async(std::launch::async, [&] { return client->Put("k", ptr, kPage); });
  EXPECT_EQ(put.wait_for(300ms), std::future_status::timeout);
  auto closed = std::async(std::launch::async, [&] { client->Close(); });
  EXPECT_EQ(closed.wait_for(300ms), std::future_status::timeout);
  kill(server.pid, SIGKILL);
  EXPECT_EQ(closed.wait_for(5s), std::future_status::ready);
  kill(-server.pid, SIGKILL);  // closes the connections
  EXPECT_FALSE(put.get());
  closed.get();
}

TEST_F(SimTest, StandaloneShutdownAnswersADataCallThatOutlastsItsDeadline) {
  // The put's copy takes 2 s; the shutdown's gRPC deadline is 1 s.
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":16384}})");
  ScopedEnv deadline("UMBP_STANDALONE_GRPC_SHUTDOWN_DEADLINE_SEC", "1");
  standalone::StandaloneServer server(Config(), RankConfig().standalone_process->address);
  ASSERT_TRUE(server.Start());
  auto client = CreateUMBPClient(RankConfig());
  const auto ptr = Buffer(8 * kPage);
  ASSERT_TRUE(client->RegisterMemory(ptr, 8 * kPage));
  auto put = std::async(std::launch::async, [&] { return client->Put("slow", ptr, 8 * kPage); });
  std::this_thread::sleep_for(200ms);
  server.Shutdown();
  // A cancelled put would tell the client to reuse a buffer the copy still reads.
  EXPECT_TRUE(put.get());
}

TEST_F(SimTest, StandaloneServerRefusesTheAddressOfALiveServer) {
  const auto address = RankConfig().standalone_process->address;
  auto first = std::make_unique<standalone::StandaloneServer>(Config(), address);
  ASSERT_TRUE(first->Start());
  // And leaves the first server's sockets in place.
  EXPECT_THROW(standalone::StandaloneServer(Config(), address), std::runtime_error);
  EXPECT_TRUE(std::filesystem::exists(standalone::UnixPathFromGrpcAddress(address)));
  EXPECT_TRUE(std::filesystem::exists(standalone::DeriveFdSocketPath(address)));
  auto client = CreateUMBPClient(RankConfig());
  const auto ptr = Buffer(kPage);
  ASSERT_TRUE(client->RegisterMemory(ptr, kPage));
  EXPECT_TRUE(client->Put("k", ptr, kPage));
  client->Close();
  first->Shutdown();
  standalone::StandaloneServer third(Config(), address);
  EXPECT_TRUE(third.Start());
}

// The kernel closes the connections of a process that crashed only once its core is
// written. Here a child of it is what keeps them open.
class HangUpOnCrashTest : public ::testing::TestWithParam<int> {};
INSTANTIATE_TEST_SUITE_P(AbortAndFault, HangUpOnCrashTest, ::testing::Values(SIGABRT, SIGSEGV));

TEST_P(HangUpOnCrashTest, ConnectionsEndBeforeTheProcessIsGone) {
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  const pid_t server = fork();
  if (server == 0) {
    const rlimit no_core{0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    setpgid(0, 0);
    close(sockets[0]);
    if (fork() == 0) Linger();
    std::signal(GetParam(), SIG_DFL);  // not that of a sanitizer
    HangUpOnCrash();
    if (GetParam() == SIGABRT) std::abort();
    // A fault that is over by the time the handler returns still ends the process.
    static char* page;
    page = static_cast<char*>(mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    std::thread([fd = sockets[1]] {
      char byte;
      while (recv(fd, &byte, 1, 0) != 0) {
      }
      mprotect(page, kPage, PROT_READ | PROT_WRITE);
    }).detach();
    *page = 1;
    _exit(0);
  }
  close(sockets[1]);
  const timeval limit{5, 0};
  setsockopt(sockets[0], SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
  char byte;
  EXPECT_EQ(recv(sockets[0], &byte, 1, 0), 0);
  int end = 0;
  ASSERT_EQ(waitpid(server, &end, 0), server);
  EXPECT_TRUE(WIFSIGNALED(end) && WTERMSIG(end) == GetParam()) << end;  // as without it
  kill(-server, SIGKILL);
  close(sockets[0]);
}

TEST_F(SimTest, StandaloneRejectsMismatchedModes) {
  for (bool sim : {false, true}) {
    auto config = Config();
    config.sim.enabled = sim;
    standalone::StandaloneServer server(config, RankConfig().standalone_process->address);
    ASSERT_TRUE(server.Start());
    auto rank = RankConfig();
    rank.sim.enabled = !sim;
    EXPECT_THROW(CreateUMBPClient(rank), std::runtime_error);
  }
}

TEST_F(SimTest, StandaloneRegistrationRejectsWrongKindsAndVirtualFdHandoffs) {
  for (bool sim : {false, true}) {
    auto config = Config();
    config.sim.enabled = sim;
    const auto address = RankConfig().standalone_process->address;
    standalone::StandaloneServer server(config, address);
    ASSERT_TRUE(server.Start());
    auto stub = ::umbp::UMBPStandalone::NewStub(
        grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
    HostMemAllocator allocator;
    HostBufferOptions options;
    options.backing = HostBufferBacking::kAnonymousShm;
    options.prefault = false;
    auto memory = allocator.Alloc(kPage, options);
    ASSERT_TRUE(memory.valid());
    const auto ptr = reinterpret_cast<uintptr_t>(memory.ptr);
    const auto shm = HostMemAllocator::LookupShmAllocation(ptr, kPage);
    ASSERT_TRUE(shm);
    std::string error;
    const auto status =
        standalone::SendFdRegistration(standalone::DeriveFdSocketPath(address), shm->fd, "rank",
                                       ptr, memory.mapped_size, 1000, &error);
    EXPECT_EQ(status, sim ? -1 : 0) << error;

    ::umbp::RegisterMemoryRequest request;
    request.set_client_id("rank");
    request.set_worker_base(ptr);
    request.set_size(kPage);
    request.set_device_id(-1);
    auto register_kind = [&](::umbp::MemoryKind kind) {
      request.set_kind(kind);
      grpc::ClientContext context;
      ::umbp::BoolResponse response;
      EXPECT_TRUE(stub->RegisterMemory(&context, request, &response).ok());
      return response.ok();
    };
    EXPECT_FALSE(register_kind(sim ? ::umbp::MEMORY_KIND_HOST_SHM : ::umbp::MEMORY_KIND_VIRTUAL));
    if (sim) EXPECT_FALSE(register_kind(::umbp::MEMORY_KIND_GPU_IPC));
    EXPECT_TRUE(register_kind(sim ? ::umbp::MEMORY_KIND_VIRTUAL : ::umbp::MEMORY_KIND_HOST_SHM));
    if (sim) {
      request.set_ipc_handle("invalid");
      EXPECT_FALSE(register_kind(::umbp::MEMORY_KIND_VIRTUAL));
    }
    allocator.Free(memory);
  }
}

TEST_F(SimTest, ParallelCopiesKeepSingleStreamFloorAndSharedCapacity) {
  // A 1 MiB copy needs 80 ms alone, while four copies share a 4x faster channel.
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,
      "bandwidth_bytes_per_second":[13107200,26214400,39321600,52428800]}})");
  constexpr size_t bytes = 1 << 20;
  SimTransferEngine engine(Config().sim.profile_path);
  const auto ptr = Buffer(4 * bytes);
  std::vector<TransferItem> items;
  for (size_t i = 0; i < 4; ++i) {
    auto ref = TransferRef::HostBytes(reinterpret_cast<void*>(ptr + i * bytes), bytes);
    items.push_back({ref, 0, ref, 0, bytes, i});
  }
  auto start = Clock::now();
  EXPECT_TRUE(engine.Transfer({items[0]}, nullptr));
  EXPECT_GE(Clock::now() - start, 80ms);

  std::promise<void> go;
  const auto gate = go.get_future().share();
  std::vector<std::future<bool>> pending;
  for (size_t i = 0; i < 8; ++i) {
    pending.push_back(std::async(std::launch::async, [&, i] {
      gate.wait();
      return engine.Transfer({items[i % 4]}, nullptr);
    }));
  }
  start = Clock::now();
  go.set_value();
  for (auto& result : pending) EXPECT_TRUE(result.get());
  EXPECT_GE(Clock::now() - start, 160ms);  // Concurrent streams still share the cap.
  EXPECT_LT(Clock::now() - start, 500ms);

  // A registered caller arena must not merge the API's distinct KV blocks into
  // one copy: real BuildLocalPageTransfers retains a per-key buffer view.
  auto config = Config();
  config.page_size = bytes;
  config.dram.capacity_bytes = 8 * bytes;
  auto client = CreateUMBPClient(config);
  ASSERT_TRUE(client->RegisterMemory(ptr, 4 * bytes));
  const std::vector<std::string> keys{"a", "b", "c", "d"};
  const std::vector<uintptr_t> ptrs{ptr, ptr + bytes, ptr + 2 * bytes, ptr + 3 * bytes};
  const std::vector<size_t> sizes(4, bytes);
  ASSERT_EQ(client->BatchPut(keys, ptrs, sizes), std::vector<bool>(4, true));
  start = Clock::now();
  EXPECT_EQ(client->BatchGet(keys, ptrs, sizes), std::vector<bool>(4, true));
  const auto expected = 320ms / LocalCopyThreads(4 * bytes, 4);
  EXPECT_GE(Clock::now() - start, expected);
  EXPECT_LT(Clock::now() - start, expected + 170ms);
}

TEST_F(SimTest, ModelCountsBytesOnceAndUsesCoalescedCopyCosts) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":40000000,"copy_latency_ns":40000000,
                           "bandwidth_bytes_per_second":409600}})");
  SimTransferEngine engine(Config().sim.profile_path);
  auto backend = Backend(engine);
  const auto ref = backend->BufferRef(0);
  auto start = Clock::now();
  EXPECT_TRUE(
      engine.Transfer({{ref, 0, ref, 0, kPage, 0}, {ref, kPage, ref, kPage, kPage, 1}}, nullptr));
  EXPECT_GE(Clock::now() - start, 100ms);  // 40 ms fixed + 40 ms/copy + 20 ms bytes.
  EXPECT_LT(Clock::now() - start, 130ms);
  start = Clock::now();
  EXPECT_TRUE(engine.Transfer(
      {{ref, 0, ref, 0, kPage, 0}, {ref, 2 * kPage, ref, 2 * kPage, kPage, 1}}, nullptr));
  EXPECT_GE(Clock::now() - start, 140ms);  // Same bytes and fixed cost, one extra copy.
  EXPECT_LT(Clock::now() - start, 170ms);
}

TEST_F(SimTest, GatherModelRequiresRegisteredHostAndEligibleDeviceBatch) {
  Profile(R"({"cpu_gpu":{"channel":"link","latency_ns":30000000,"bandwidth_bytes_per_second":1e12,
    "interleave_copies":true},
    "cpu_gpu_gather":{"channel":"link","latency_ns":5000000,"bandwidth_bytes_per_second":1e12}})");
  SimTransferEngine engine(Config().sim.profile_path);
  constexpr size_t bytes = 256 << 10;
  const auto host = Buffer(2 * bytes), gpu = Buffer(2 * bytes);
  auto item = [&](size_t offset, size_t size, int device = 0) {
    return TransferItem{
        TransferRef::HostBytes(reinterpret_cast<void*>(host + offset), size),
        0,
        TransferRef::HostBytes(reinterpret_cast<void*>(gpu + offset), size, MemLoc::GPU, device),
        0,
        size,
        offset};
  };
  auto run = [&](std::vector<TransferItem> items, bool gather) {
    const auto start = Clock::now();
    ASSERT_TRUE(engine.Transfer(items, nullptr));
    if (gather)
      EXPECT_LT(Clock::now() - start, 20ms);
    else
      EXPECT_GE(Clock::now() - start, 30ms);
  };
  run({item(0, kPage), item(kPage, kPage)}, false);
  engine.AddHostGatherRegion(reinterpret_cast<void*>(host), 2 * bytes);
  run({item(0, kPage), item(kPage, kPage)}, DeviceGatherEnabled() && HostRegistrationEnabled());
  run({item(0, kPage)}, false);                         // One fragment takes memcpy.
  run({item(0, kPage), item(kPage, kPage, 1)}, false);  // One fragment per device.
  run({item(0, 128 << 10), item(128 << 10, 128 << 10)}, false);
  engine.ClearHostGatherRegions();
  run({item(0, kPage), item(kPage, kPage)}, false);
}

TEST_F(SimTest, EachGpuHasItsOwnHostLink) {
  // 100 pages take 100 ms on the link.
  constexpr size_t bytes = 100 * kPage;
  const auto host = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(bytes)), bytes);
  const auto gpu = [&](int device) {
    return TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(bytes)), bytes, MemLoc::GPU,
                                  device);
  };
  const TransferItem load0{host, 0, gpu(0), 0, bytes, 0}, load1{host, 0, gpu(1), 0, bytes, 1};
  const TransferItem store0{gpu(0), 0, host, 0, bytes, 2};
  for (const bool interleave : {false, true}) {
    for (const bool shared : {false, true}) {
      SCOPED_TRACE(std::string(interleave ? "interleaved" : "batched") +
                   (shared ? ", channel shared with files" : ""));
      const std::string link = std::string(R"({"channel":"link","latency_ns":0,)") +
                               R"("bandwidth_bytes_per_second":4096000,"interleave_copies":)" +
                               (interleave ? "true}" : "false}");
      Profile(R"({"cpu_gpu":)" + link + R"(,"gpu_cpu":)" + link + R"(,"file_cpu":{"channel":")" +
              (shared ? "link" : "disk") +
              R"(","latency_ns":0,"bandwidth_bytes_per_second":1e12}})");
      SimTransferEngine engine(Config().sim.profile_path);
      const auto expect = [&](std::vector<std::vector<TransferItem>> callers, int copies) {
        const auto start = Clock::now();
        std::vector<std::future<bool>> pending;
        for (const auto& items : callers) {
          pending.push_back(std::async(std::launch::async,
                                       [&, items] { return engine.Transfer(items, nullptr); }));
        }
        for (auto& result : pending) EXPECT_TRUE(result.get());
        const auto elapsed = Clock::now() - start;
        EXPECT_GE(elapsed, copies * 100ms);
        EXPECT_LT(elapsed, copies * 100ms + 60ms);
      };
      expect({{load0}, {load1}}, shared ? 2 : 1);
      expect({{load0, load1}}, shared ? 2 : 1);
      expect({{load0}, {load0}}, 2);
      expect({{load0}, {store0}}, 2);  // The profile gives both directions one channel.
    }
  }
}

TEST_F(SimTest, StandaloneRanksCopyOverTheirOwnGpuLinks) {
  Profile(R"({"cpu_gpu":{"channel":"load","latency_ns":0,"bandwidth_bytes_per_second":409600},
    "gpu_cpu":{"channel":"store","latency_ns":0,"bandwidth_bytes_per_second":409600}})");
  auto config = Config();
  config.dram.capacity_bytes = 128 * kPage;
  auto rank = RankConfig();
  standalone::StandaloneServer server(config, rank.standalone_process->address);
  ASSERT_TRUE(server.Start());
  int run = 0;
  // Each rank puts 10 pages, 100 ms on the link of its GPU: (HIP_VISIBLE_DEVICES, ordinal).
  const auto put_ms = [&](std::vector<std::pair<const char*, int>> ranks) {
    ++run;
    std::vector<std::unique_ptr<IUMBPClient>> clients;
    std::vector<uintptr_t> buffers;
    for (size_t i = 0; i < ranks.size(); ++i) {
      rank.sim.trace_path = dir_ + "/rank" + std::to_string(i) + ".jsonl";
      clients.push_back(CreateUMBPClient(rank));
      buffers.push_back(Buffer(10 * kPage));
      ScopedEnv visible("HIP_VISIBLE_DEVICES", ranks[i].first);
      EXPECT_TRUE(
          clients.back()->RegisterMemory(buffers[i], 10 * kPage, MemLoc::GPU, ranks[i].second));
    }
    const auto start = Clock::now();
    std::vector<std::future<bool>> pending;
    for (size_t i = 0; i < ranks.size(); ++i) {
      pending.push_back(std::async(std::launch::async, [&, i] {
        const auto key = std::to_string(run) + "-" + std::to_string(i);
        return clients[i]->Put(key, buffers[i], 10 * kPage);
      }));
    }
    for (auto& result : pending) EXPECT_TRUE(result.get());
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  EXPECT_NEAR(put_ms({{"", 0}, {"", 1}}), 130, 40);
  EXPECT_NEAR(put_ms({{"", 0}, {"", 0}}), 230, 40);
  // An ordinal is the rank's own: both see one GPU as 0, or one GPU under two ordinals.
  EXPECT_NEAR(put_ms({{"2", 0}, {"3", 0}}), 130, 40);
  EXPECT_NEAR(put_ms({{"2", 0}, {"", 2}}), 230, 40);
}

TEST_F(SimTest, LinkModelLimitsTheHostLinkOfEachGpu) {
  Profile(R"({"cpu_gpu":{"channel":"load","latency_ns":0,"bandwidth_bytes_per_second":8192000},
    "gpu_cpu":{"channel":"store","latency_ns":0,"bandwidth_bytes_per_second":8192000}})");
  ScopedEnv links("MORI_SIM_LINK_LIB", TEST_SIM_LINK_LIB);
  SimTransferEngine engine(Config().sim.profile_path);
  constexpr size_t bytes = 100 * kPage;
  const auto host = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(bytes)), bytes);
  const auto run = [&](int device, bool load) {
    const auto gpu =
        TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(bytes)), bytes, MemLoc::GPU, device);
    const auto start = Clock::now();
    EXPECT_TRUE(engine.Transfer({{load ? host : gpu, 0, load ? gpu : host, 0, bytes, 0}}, nullptr));
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  EXPECT_NEAR(run(0, true), 110, 10);  // The link: 4.096 MB/s.
  EXPECT_NEAR(run(0, false), 60, 10);
  EXPECT_NEAR(run(3, true), 60, 10);  // The profile is the slower one.
  EXPECT_NEAR(run(9, true), 60, 10);  // The model does not know GPU 9.

  // The ranks of a standalone server place their GPUs themselves.
  auto rank = RankConfig();
  auto config = Config();
  config.dram.capacity_bytes = 256 * kPage;
  standalone::StandaloneServer server(config, rank.standalone_process->address);
  ASSERT_TRUE(server.Start());
  for (const int gpu : {0, 1}) {
    rank.sim.trace_path = dir_ + "/placed" + std::to_string(gpu) + ".jsonl";
    auto client = CreateUMBPClient(rank);
    const auto ptr = Buffer(bytes);
    ASSERT_TRUE(client->RegisterMemory(ptr, bytes, MemLoc::GPU, gpu));
    const auto key = "placed" + std::to_string(gpu);
    ASSERT_TRUE(client->Put(key, ptr, bytes));
    const auto start = Clock::now();
    ASSERT_TRUE(client->Get(key, ptr, bytes));
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    EXPECT_NEAR(ms, gpu == 0 ? 115 : 65, 15);
  }

  ScopedEnv missing("MORI_SIM_LINK_LIB", "/nonexistent.so");
  EXPECT_THROW(SimTransferEngine(Config().sim.profile_path), std::runtime_error);
}

TEST_F(SimTest, CalibrationOptionsValidateTypesAndPathRestrictions) {
  Profile(R"({"cpu_gpu":{"channel":"link","latency_ns":0,
    "bandwidth_bytes_per_second":1e12,"interleave_copies":false}})");
  EXPECT_NO_THROW(SimTransferEngine(Config().sim.profile_path));
  for (const auto& [path, fields] : std::vector<std::pair<std::string, std::string>>{
           {"cpu_gpu", R"("interleave_copies":1)"},
           {"gpu_gpu", R"("interleave_copies":false)"},
           {"cpu_staging", R"("size_knee_bytes":4096)"},
           {"cpu_staging", R"("large_size_ns_per_byte":1)"},
           {"cpu_staging", R"("size_knee_bytes":0,"large_size_ns_per_byte":1)"},
           {"cpu_staging", R"("size_knee_bytes":4096,"large_size_ns_per_byte":-1)"}}) {
    Profile("{\"" + path + R"(":{"channel":"link","latency_ns":0,
      "bandwidth_bytes_per_second":1e12,)" +
            fields + "}}");
    EXPECT_THROW(SimTransferEngine(Config().sim.profile_path), std::invalid_argument);
  }
}

TEST_F(SimTest, GpuInterleavingCountsNonzeroCopiesAndValidatesTheWholeInput) {
  Profile(R"({"cpu_gpu":{"channel":"link","latency_ns":40000000,"copy_latency_ns":20000000,
    "bandwidth_bytes_per_second":409600,"interleave_copies":true}})");
  SimTransferEngine engine(Config().sim.profile_path);
  TransferPlan plan;
  plan.src = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(2 * kPage)), 2 * kPage);
  plan.dst =
      TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(2 * kPage)), 2 * kPage, MemLoc::GPU, 0);
  plan.sizes = {kPage, 0, kPage};
  plan.src_offsets = plan.dst_offsets = {0, 0, kPage};
  auto invalid = plan;
  invalid.src_offsets.back() = 2 * kPage;
  auto started = Clock::now();
  EXPECT_EQ(engine.Submit({invalid}), nullptr);
  auto huge = plan;
  huge.src.size = huge.dst.size = std::numeric_limits<uint64_t>::max();
  huge.sizes = {huge.src.size};
  huge.src_offsets = huge.dst_offsets = {0};
  EXPECT_EQ(engine.Submit({huge}), nullptr);
  EXPECT_LT(Clock::now() - started, 20ms);
  started = Clock::now();
  ASSERT_NE(engine.Submit({plan}), nullptr);
  EXPECT_GE(Clock::now() - started, 100ms);  // Fixed once, two copies, two pages.
  EXPECT_LT(Clock::now() - started, 130ms);
}

TEST_F(SimTest, GpuInterleavingLetsOtherCallersRunBetweenFallbackCopies) {
  Profile(R"({"cpu_gpu":{"channel":"link","latency_ns":0,"copy_latency_ns":40000000,
    "bandwidth_bytes_per_second":1e12,"interleave_copies":true}})");
  for (bool registered : {false, true}) {
    SimTransferEngine engine(Config().sim.profile_path);
    TransferPlan plan;
    plan.src = TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage);
    plan.dst =
        TransferRef::HostBytes(reinterpret_cast<void*>(Buffer(kPage)), kPage, MemLoc::GPU, 0);
    plan.sizes.assign(4, kPage);
    plan.src_offsets = plan.dst_offsets = {0, 0, 0, 0};
    if (registered) engine.AddHostGatherRegion(plan.src.host_ptr, kPage);
    auto first =
        std::async(std::launch::async, [&, plan] { return engine.Submit({plan}) != nullptr; });
    std::this_thread::sleep_for(20ms);
    plan.sizes.resize(1);
    plan.src_offsets = plan.dst_offsets = {0};
    auto second =
        std::async(std::launch::async, [&, plan] { return engine.Submit({plan}) != nullptr; });
    const bool gathered = registered && DeviceGatherEnabled() && HostRegistrationEnabled();
    EXPECT_EQ(second.wait_for(110ms),
              gathered ? std::future_status::timeout : std::future_status::ready);
    EXPECT_EQ(first.wait_for(0ms), std::future_status::timeout);
    EXPECT_TRUE(second.get());
    EXPECT_TRUE(first.get());
  }
}

TEST_F(SimTest, ReusesCapacityLeasesAndProductionReaper) {
  SimTransferEngine engine(Config().sim.profile_path);
  auto backend = Backend(engine);
  EXPECT_EQ(backend->Capacity().total_bytes, 4 * kPage);
  uint64_t committed = 0;
  auto slot = backend->Allocate("a", kPage);
  ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(backend->Commit(slot.slot_id, "a", committed));
  EXPECT_TRUE(backend->Resolve("a").found);
  EXPECT_EQ(backend->Evict({"a"})[0].bytes_freed, 0u);
  auto pending = backend->Allocate("uncommitted", 2 * kPage);
  ASSERT_EQ(pending.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_FALSE(backend->Contains("uncommitted"));
  // No manual reaper call: the production Init must have started it.
  ASSERT_TRUE(Await([&] { return backend->Capacity().available_bytes == 3 * kPage; }));
  EXPECT_EQ(backend->Evict({"a"})[0].bytes_freed, kPage);
  EXPECT_EQ(backend->Capacity().available_bytes, 4 * kPage);
}

TEST_F(SimTest, MissingPathAbortsReservationAndDefaultModeStillCopies) {
  Profile(R"({"gpu_gpu":{"channel":"hbm","latency_ns":0,
                           "bandwidth_bytes_per_second":1e12}})");
  auto client = CreateUMBPClient(Config());
  char src = 'x', dst = 'y';
  EXPECT_FALSE(client->Put("unsupported", reinterpret_cast<uintptr_t>(&src), 1));
  EXPECT_FALSE(client->Exists("unsupported"));
  auto config = Config();
  config.sim.enabled = false;
  config.sim.profile_path = "/does/not/exist";
  config.sim.trace_path = "/does/not/exist";
  auto real = CreateUMBPClient(config);
  EXPECT_TRUE(real->Put("real", reinterpret_cast<uintptr_t>(&src), 1));
  EXPECT_TRUE(real->Get("real", reinterpret_cast<uintptr_t>(&dst), 1));
  EXPECT_EQ(dst, src);
}

TEST_F(SimTest, DefaultGpuPointerClassificationKeepsRealAndSimCopies) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "needs a GPU";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  void* raw = nullptr;
  ASSERT_EQ(hipMalloc(&raw, kPage), hipSuccess);
  std::unique_ptr<char, decltype(&hipFree)> buffer(static_cast<char*>(raw), hipFree);
  std::vector<char> expected(kPage, 'x'), actual(kPage);
  ASSERT_EQ(hipMemcpy(raw, expected.data(), kPage, hipMemcpyHostToDevice), hipSuccess);
  auto config = Config();
  config.sim.enabled = false;
  auto client = CreateUMBPClient(config);
  const auto ptr = reinterpret_cast<uintptr_t>(raw);
  ASSERT_TRUE(client->RegisterMemory(ptr, kPage));  // Existing two-argument API.
  ASSERT_TRUE(client->Put("gpu", ptr, kPage));
  ASSERT_EQ(hipMemset(raw, 0, kPage), hipSuccess);
  ASSERT_TRUE(client->Get("gpu", ptr, kPage));
  ASSERT_EQ(hipMemcpy(actual.data(), raw, kPage, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
  Profile(R"({"cpu_gpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12},
      "gpu_cpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e12}})");
  for (bool standalone : {false, true}) {
    auto simulated = Client(Config(), standalone);
    if (standalone) ASSERT_TRUE(simulated->RegisterMemory(ptr, kPage));
    // Embedded callers may omit registration; standalone keeps its existing requirement.
    EXPECT_TRUE(simulated->Put("gpu", ptr, kPage));
    EXPECT_TRUE(simulated->Get("gpu", ptr, kPage));
  }
  SsdProfile();
  auto ssd = Config();
  ssd.ssd = SsdConfig().ssd.ssd;
  ssd.distributed.emplace();
  ssd.distributed->medium = UMBPMedium::SSD;
  ssd.distributed->master_config.node_id = "ssd-gpu";
  ssd.distributed->master_config.node_address = "127.0.0.1:0";
  ssd.distributed->ssd_staging_buffer_slots = 8;
  for (bool standalone : {false, true}) {
    for (bool gds : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "standalone=" << standalone << " gds=" << gds);
      ScopedEnv mode("UMBP_ENABLE_GDS", gds ? "1" : "0");
      auto simulated = Client(ssd, standalone);
      // Distributed registration's location is explicit; the standalone client
      // also detects physical GPU pointers when the location is omitted.
      ASSERT_TRUE(standalone ? simulated->RegisterMemory(ptr, kPage)
                             : simulated->RegisterMemory(ptr, kPage, MemLoc::GPU, 0));
      ASSERT_TRUE(simulated->Put("gpu", ptr, kPage));
      const auto start = Clock::now();
      EXPECT_TRUE(simulated->Get("gpu", ptr, kPage));
      EXPECT_GE(Clock::now() - start, gds ? 7ms : 3ms);
    }
  }
}

std::string Packed(const PeerDirectory& engine) {
  const auto bytes = engine.PackedLocalEngineDesc();
  return {bytes.begin(), bytes.end()};
}

TEST_F(SimTest, MixedSubmitWaitsForLocalPrefixAndReservesRemoteCompletion) {
  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared ? "shared channel" : "independent channels");
    Profile(std::string(R"({"cpu_cpu":{"channel":"host","latency_ns":20000000,
      "bandwidth_bytes_per_second":1e12},"remote_write":{"channel":")") +
            (shared ? "host" : "nic") +
            R"(","latency_ns":100000000,"bandwidth_bytes_per_second":1e12}})");
    SimTransferEngine caller(Config().sim.profile_path, "caller");
    SimTransferEngine owner(Config().sim.profile_path, "owner");
    SimTransferEngine other(Config().sim.profile_path, "other");
    ASSERT_TRUE(caller.EnsureRemoteEngine("owner", Packed(owner)));
    ASSERT_TRUE(caller.EnsureRemoteEngine("other", Packed(other)));
    auto* buffer = reinterpret_cast<void*>(Buffer(kPage));
    const auto local = caller.RegisterMemory(buffer, kPage, MemLoc::CPU, -1);
    const auto remote =
        TransferRef::Remote(owner.RegisterMemory(buffer, kPage, MemLoc::CPU, -1).mem);
    const auto another =
        TransferRef::Remote(other.RegisterMemory(buffer, kPage, MemLoc::CPU, -1).mem);
    auto plans = caller.Plan({{local, 0, local, 0, kPage, 0},
                              {local, 0, remote, 0, kPage, 1},
                              {local, 0, another, 0, kPage, 2}});
    ASSERT_EQ(plans.plans.size(), 3u);  // Equal addresses on different peers stay distinct.
    EXPECT_NE(plans.plans[1].dst.mem.engineKey, plans.plans[2].dst.mem.engineKey);
    const auto start = Clock::now();
    auto mixed = caller.Submit(std::move(plans.plans));
    ASSERT_NE(mixed, nullptr);
    EXPECT_GE(Clock::now() - start, 20ms);
    EXPECT_LT(Clock::now() - start, 80ms);  // The remote part remains asynchronous.
    auto next = caller.Plan({{local, 0, remote, 0, kPage, 0}});
    auto queued = caller.Submit(std::move(next.plans));
    ASSERT_NE(queued, nullptr);
    std::vector<TransferFailure> failures;
    mixed->Wait(&failures);
    EXPECT_GE(Clock::now() - start, shared ? 120ms : 100ms);
    queued->Wait(&failures);
    EXPECT_GE(Clock::now() - start, shared ? 220ms : 200ms);
    EXPECT_TRUE(failures.empty());
  }
}

class SimClusterTest : public SimTest {
 protected:
  void SetUp() override {
    SimTest::SetUp();
    Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":1e10},
      "cpu_gpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e10},
      "gpu_cpu":{"channel":"link","latency_ns":0,"bandwidth_bytes_per_second":1e10},
      "remote_read":{"channel":"nic","latency_ns":1000000,"bandwidth_bytes_per_second":4096000},
      "remote_write":{"channel":"nic","latency_ns":1000000,"bandwidth_bytes_per_second":4096000}})");
    StartMaster();
    ptr_ = Buffer(64 * kPage);
  }
  void TearDown() override {
    SimTest::TearDown();
    StopMaster();
  }
  void StartMaster() {
    MasterServerConfig config;
    config.listen_address = port_.Address();
    master_ = std::make_unique<MasterServer>(std::move(config));
    thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 200 && master_->GetBoundPort() == 0; ++i) std::this_thread::sleep_for(5ms);
    ASSERT_NE(master_->GetBoundPort(), 0);
  }
  void StopMaster() {
    if (!thread_.joinable()) return;
    master_->Shutdown();
    thread_.join();
  }
  UMBPConfig Node(const std::string& id, size_t pages = 32) {
    auto config = Config();
    config.dram.capacity_bytes = pages * kPage;
    config.distributed.emplace();
    auto& dc = *config.distributed;
    dc.master_config.node_id = id;
    dc.master_config.node_address = "127.0.0.1";
    dc.master_config.master_address = port_.Address();
    dc.auto_peer_service_port = true;
    dc.io_engine.host = "0.0.0.0";  // Existing deployment setting, no actual RDMA started.
    dc.ranged_scratch_size = 32 * kPage;
    dc.cache_remote_fetches = false;
    dc.ranged_locality_prefetch = false;
    config.sim.trace_path = dir_ + "/" + id + ".jsonl";
    return config;
  }
  std::unique_ptr<PoolClient> Pool(const std::string& id, bool recache,
                                   std::shared_ptr<PoolPlatform> platform = nullptr) {
    const auto config = Node(id);
    PoolClientConfig pc;
    pc.sim = config.sim;
    pc.master_config = config.distributed->master_config;
    pc.auto_peer_service_port = true;
    pc.dram.buffer_sizes = {32 * kPage};
    pc.dram_page_size = kPage;
    pc.cache_remote_fetches = recache;
    pc.ranged_get_scratch = {{reinterpret_cast<void*>(ptr_), 32 * kPage}};
    auto client = std::make_unique<PoolClient>(pc, std::move(platform));
    EXPECT_TRUE(client->Init());
    EXPECT_TRUE(client->RegisterMemory(reinterpret_cast<void*>(ptr_), 64 * kPage));
    return client;
  }
  uintptr_t ptr_ = 0;
  ReservedPort port_;
  std::unique_ptr<MasterServer> master_;
  std::thread thread_;
};

class SimClusterApiTest : public SimClusterTest, public ::testing::WithParamInterface<bool> {};
INSTANTIATE_TEST_SUITE_P(EmbeddedAndStandalone, SimClusterApiTest, ::testing::Bool());

class RetryPageBackend : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::vector<ResolvedEntry> BatchResolve(const std::vector<std::string>& keys, bool descriptors,
                                          bool files, ResolveReader reader,
                                          const std::vector<ObjectExtent>* extents) override {
    auto results = PageBackend::BatchResolve(keys, descriptors, files, reader, extents);
    for (size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] != "retry" || extents == nullptr || !retry_once_) continue;
      retry_once_ = false;
      results[i] = {};
      results[i].outcome = ResolveOutcome::kBusy;
    }
    return results;
  }

 private:
  bool retry_once_ = true;
};

// Keep the existing simulator; script only one BUSY resolve and the GPU result.
class FusedRetryPlatform : public PoolPlatform {
 public:
  explicit FusedRetryPlatform(const UMBPSimConfig& sim) : inner_(MakePoolPlatform(sim)) {}
  Engines CreateTransferEngine(const PoolClientConfig& config,
                               const std::vector<BackendInstanceConfig>& backends) override {
    return inner_->CreateTransferEngine(config, backends);
  }
  std::unique_ptr<MediumBackend> CreateBackend(const BackendInstanceConfig& config,
                                               uint64_t page_size,
                                               const PoolClientConfig&) override {
    return std::make_unique<RetryPageBackend>(
        TierType::DRAM, page_size, std::make_unique<SimPageMemorySource>(MemLoc::CPU, -1),
        config.dram.buffer_sizes, 30s);
  }
  TransferRef LocalUserBytes(void* ptr, size_t size, const TransferRef& registered) const override {
    return inner_->LocalUserBytes(ptr, size, registered);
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
    EXPECT_EQ(candidates, std::vector<size_t>{2});  // Only the retried key remains.
    ++gather_calls;
    return true;
  }
  size_t gather_calls = 0;

 private:
  std::shared_ptr<PoolPlatform> inner_;
};

TEST_F(SimClusterTest, FusedRetryStillFetchesEarlierRemoteMiss) {
  auto platform = std::make_shared<FusedRetryPlatform>(Node("reader").sim);
  auto reader = Pool("reader", false, platform);
  auto* source = reinterpret_cast<void*>(ptr_);
  auto* destination = reinterpret_cast<void*>(Buffer(kPage));
  ASSERT_TRUE(reader->RegisterMemory(destination, kPage, MemLoc::GPU, 0));
  ASSERT_TRUE(reader->Put("local", source, kPage));
  ASSERT_TRUE(reader->Put("retry", source, kPage));
  auto owner = Client(Node("owner"), false);
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage));
  ASSERT_TRUE(owner->Put("remote", ptr_, kPage));
  ASSERT_TRUE(owner->Flush());
  ASSERT_TRUE(Await([&] { return reader->BatchExists({"remote"}) == std::vector<bool>{true}; }));
  ASSERT_FALSE(reader->Backends().All().front()->Contains("remote"));
  EXPECT_EQ(reader->BatchGetRanges({"remote", "local", "retry"},
                                   {{destination}, {destination}, {destination}},
                                   {{kPage}, {kPage}, {kPage}}, {{0}, {0}, {0}}),
            (std::vector<bool>{true, true, true}));
  const char* fused = std::getenv("UMBP_FUSED_PAGED_GATHER");
  const bool fused_enabled = fused != nullptr && std::string(fused) == "1";
  EXPECT_EQ(platform->gather_calls, fused_enabled ? 1u : 0u);
}

// Fails the transfers with other nodes, for a reason on this side or on theirs.
class FailingTransfers final : public TransferEngine {
 public:
  enum Fault { kNone, kHere, kThere };
  FailingTransfers(std::unique_ptr<TransferEngine> inner, const Fault& fault)
      : inner_(std::move(inner)), fault_(fault) {}
  const char* Name() const override { return inner_->Name(); }
  TransferRef RegisterMemory(void* base, size_t size, MemLoc loc, int device) override {
    return inner_->RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_->Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_->CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t items) const override {
    return inner_->CreatePlanBuilder(items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    if (fault_ == kNone) return inner_->Submit(std::move(plans));
    struct Failed final : TransferHandle {
      void Wait(std::vector<TransferFailure>* out) override {
        if (out != nullptr) out->insert(out->end(), failures.begin(), failures.end());
      }
      std::vector<TransferFailure> failures;
    };
    auto handle = std::make_unique<Failed>();
    for (const auto& plan : plans) {
      handle->failures.emplace_back();
      handle->failures.back().tags = plan.tags;
      handle->failures.back().refused = fault_ == kHere;
    }
    return handle;
  }

 private:
  std::unique_ptr<TransferEngine> inner_;
  const Fault& fault_;
};

class FailingPlatform final : public FusedRetryPlatform {
 public:
  using FusedRetryPlatform::FusedRetryPlatform;
  Engines CreateTransferEngine(const PoolClientConfig& config,
                               const std::vector<BackendInstanceConfig>& backends) override {
    auto engines = FusedRetryPlatform::CreateTransferEngine(config, backends);
    engines.transfer = std::make_unique<FailingTransfers>(std::move(engines.transfer), fault);
    return engines;
  }
  FailingTransfers::Fault fault = FailingTransfers::kNone;
};

// One of its NICs is down, say: another engine's reads from the same node may work. A node
// is left out only once two reads in a row have failed that this side did not refuse.
TEST_F(SimClusterTest, AFailedReadLeavesOutItsKeyAndTheSecondTheNode) {
  auto owner = Client(Node("owner"), false);  // the only node when they are put
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage));
  const std::vector<std::string> keys = {"a", "b", "c", "d"};
  for (const auto& key : keys) ASSERT_TRUE(owner->Put(key, ptr_, kPage));
  ASSERT_TRUE(owner->Flush());
  auto platform = std::make_shared<FailingPlatform>(Node("reader").sim);
  auto reader = Pool("reader", /*recache=*/false, platform);
  using Found = std::vector<bool>;
  ASSERT_TRUE(Await([&] { return reader->BatchExists(keys) == Found{true, true, true, true}; }));
  auto* buffer = reinterpret_cast<void*>(ptr_);

  // Neither is left out for good, so a machine that stands still for long shows nothing.
  auto since = Clock::now();
  const auto expect = [&](const Found& found, Clock::duration within) {
    const auto is = reader->BatchExists(keys);
    if (Clock::now() - since < within) EXPECT_EQ(is, found);
  };

  platform->fault = FailingTransfers::kHere;
  EXPECT_FALSE(reader->Get("a", buffer, kPage));
  EXPECT_FALSE(reader->Get("a", buffer, kPage));
  expect({false, true, true, true}, UnreadableKeys::kPause);

  platform->fault = FailingTransfers::kThere;
  EXPECT_FALSE(reader->Get("b", buffer, kPage));
  expect({false, false, true, true}, UnreadableKeys::kPause);
  platform->fault = FailingTransfers::kNone;
  EXPECT_TRUE(reader->Get("c", buffer, kPage));
  platform->fault = FailingTransfers::kThere;
  EXPECT_FALSE(reader->Get("c", buffer, kPage));
  expect({false, false, false, true}, UnreadableKeys::kPause);
  since = Clock::now();
  EXPECT_FALSE(reader->Get("c", buffer, kPage));
  expect({false, false, false, false}, UnreadablePeers::kFirstPause);
}

// A put goes to the node with the most room, but not again and again if that cannot be reached.
TEST_F(SimClusterTest, PutsGoElsewhereOnceTheyFailedToReachANode) {
  auto large = Client(Node("large", 64), false), small = Client(Node("small", 32), false);
  auto platform = std::make_shared<FailingPlatform>(Node("writer").sim);
  auto config = Node("writer", 1);
  PoolClientConfig pc;
  pc.sim = config.sim;
  pc.master_config = config.distributed->master_config;
  pc.auto_peer_service_port = true;
  pc.dram.buffer_sizes = {kPage};  // holds nothing of two pages itself
  pc.dram_page_size = kPage;
  PoolClient writer(pc, platform);
  ASSERT_TRUE(writer.Init());
  auto* buffer = reinterpret_cast<void*>(ptr_);
  ASSERT_TRUE(writer.RegisterMemory(buffer, 64 * kPage));
  ASSERT_TRUE(Await([&] { return writer.Put("first", buffer, 2 * kPage); }));
  // Two failures that are not in a row change nothing.
  int number = 0;
  const auto put = [&](FailingTransfers::Fault fault) {
    platform->fault = fault;
    return writer.Put("key" + std::to_string(++number), buffer, 2 * kPage);
  };
  for (int i = 0; i < 3; ++i) {
    EXPECT_FALSE(put(FailingTransfers::kThere));
    EXPECT_TRUE(put(FailingTransfers::kNone));
  }
  EXPECT_FALSE(put(FailingTransfers::kThere));
  const auto since = Clock::now();
  EXPECT_FALSE(put(FailingTransfers::kThere));
  EXPECT_TRUE(put(FailingTransfers::kNone));
  if (Clock::now() - since > UnreadablePeers::kFirstPause) GTEST_SKIP() << "too slow a machine";
  small->RegisterMemory(ptr_, 64 * kPage);
  large->Close();
  EXPECT_TRUE(small->Get("key" + std::to_string(number), ptr_, 2 * kPage));
  EXPECT_FALSE(small->Get("key2", ptr_, 2 * kPage));
}

TEST_P(SimClusterApiTest, PublicShareAndRangedOffloadRunRealControlRpcs) {
  auto owner = Client(Node("owner", 64), GetParam());
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage));
  ASSERT_TRUE(owner->Put("shared", ptr_, 2 * kPage));
  ASSERT_TRUE(owner->Flush());
  auto reader = Client(Node("reader", 1), GetParam());
  ASSERT_TRUE(reader->SupportsRangedIO());
  ASSERT_TRUE(reader->RegisterMemory(ptr_, 64 * kPage));
  ASSERT_TRUE(Await([&] { return reader->Exists("shared"); }));
  auto start = Clock::now();
  ASSERT_TRUE(reader->Get("shared", ptr_, 2 * kPage));
  EXPECT_GE(Clock::now() - start, 3ms);
  EXPECT_EQ(reader->BatchGet({"shared", "missing"}, {ptr_, ptr_}, {2 * kPage, kPage}),
            (std::vector<bool>{true, false}));
  EXPECT_EQ(reader->BatchGetRanges({"shared"}, {{ptr_, ptr_ + kPage}}, {{128, 128}},
                                   {{kPage - 64, 2 * kPage - 128}}),
            std::vector<bool>{true});
  // Object exceeds reader capacity: Master must place both forms on owner.
  EXPECT_TRUE(reader->Put("offload", ptr_, 4 * kPage));
  EXPECT_EQ(reader->BatchPutRanges({"ranged-offload"}, {4 * kPage}, {{ptr_, ptr_ + 2 * kPage}},
                                   {{2 * kPage, 2 * kPage}}, {{0, 2 * kPage}}),
            std::vector<bool>{true});
  EXPECT_TRUE(owner->Get("offload", ptr_, 4 * kPage));
  EXPECT_TRUE(owner->Get("ranged-offload", ptr_, 4 * kPage));
  ASSERT_TRUE(owner->Clear());
  EXPECT_FALSE(reader->Get("shared", ptr_, 2 * kPage));
  EXPECT_FALSE(reader->Get("offload", ptr_, 4 * kPage));
  EXPECT_FALSE(reader->Get("ranged-offload", ptr_, 4 * kPage));
}

// Neither the master nor its nodes have to start first: a node that finds no master joins once
// one is up, and tells a new one what it holds. Meanwhile it is a cache of its own.
TEST_P(SimClusterApiTest, MasterMayStartLastAndRestart) {
  StopMaster();
  auto owner = Client(Node("owner"), GetParam());
  auto reader = Client(Node("reader"), GetParam());
  const auto received = Buffer(kPage);
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage));
  ASSERT_TRUE(reader->RegisterMemory(received, kPage));
  std::vector<std::string> keys;
  for (int round = 0; round < 3; ++round) {
    keys.push_back("round-" + std::to_string(round));
    ASSERT_TRUE(owner->Put(keys.back(), ptr_, kPage));
    ASSERT_TRUE(owner->Get(keys.back(), ptr_, kPage));
    ASSERT_FALSE(reader->Get(keys.back(), received, kPage));
    StartMaster();
    for (const auto& key : keys)
      ASSERT_TRUE(Await([&] { return reader->Get(key, received, kPage); })) << key;
    StopMaster();
  }
}

// The master still holds the record of a server that crashed when the next one starts.
TEST_F(SimClusterTest, StandaloneServerStartsWhileItsPredecessorsRecordLives) {
  auto stub = ::umbp::UMBPMaster::NewStub(
      grpc::CreateChannel(port_.Address(), grpc::InsecureChannelCredentials()));
  ::umbp::RegisterClientRequest predecessor;
  predecessor.set_node_id("server");
  predecessor.set_node_address("127.0.0.1");
  ::umbp::RegisterClientResponse response;
  grpc::ClientContext context;
  ASSERT_TRUE(stub->RegisterClient(&context, predecessor, &response).ok());

  auto owner = Client(Node("server"), /*use_standalone=*/true);
  ASSERT_TRUE(owner->RegisterMemory(ptr_, kPage));
  ASSERT_TRUE(owner->Put("key", ptr_, kPage));
  ASSERT_TRUE(owner->Flush());
  auto reader = Client(Node("reader"), /*use_standalone=*/false);
  EXPECT_TRUE(Await([&] { return reader->Exists("key"); }));
}

// For the test below, in a process of its own: a node with two keys.
TEST_F(SimClusterTest, DISABLED_HoldTwoKeys) {
  const char* master = std::getenv("UMBP_TEST_MASTER_ADDRESS");
  if (master == nullptr) GTEST_SKIP();
  auto config = Node("owner");
  config.distributed->master_config.master_address = master;
  auto owner = Client(config, /*use_standalone=*/false);
  std::filesystem::remove_all(dir_);  // nobody will once this is killed
  ASSERT_TRUE(owner->RegisterMemory(ptr_, kPage));
  ASSERT_TRUE(owner->Put("key0", ptr_, kPage) && owner->Put("key1", ptr_, kPage));
  while (true) pause();
}

// A killed process keeps its connections, and answers nothing, until the kernel has
// freed its memory: half a minute for a big pool. One that is stopped looks the same.
TEST_F(SimClusterTest, NodeThatNoLongerAnswersIsMissedNotWaitedFor) {
  const TestProcess owner("SimClusterTest.DISABLED_HoldTwoKeys", "UMBP_TEST_MASTER_ADDRESS",
                          port_.Address());
  auto reader = Client(Node("reader"), /*use_standalone=*/false);
  ASSERT_TRUE(reader->RegisterMemory(ptr_, kPage));
  ASSERT_TRUE(Await([&] { return reader->Get("key0", ptr_, kPage); }, 10s));
  owner.Freeze();
  const auto start = Clock::now();
  EXPECT_FALSE(reader->Get("key1", ptr_, kPage));
  EXPECT_LT(Clock::now() - start, 10s);
  // Nor is an engine told to load it again before the master has noticed.
  EXPECT_FALSE(reader->Exists("key1"));
  EXPECT_TRUE(Await([&] { return !reader->Exists("key1"); }, 10s));
  kill(owner.pid, SIGCONT);
  EXPECT_TRUE(Await([&] { return reader->Get("key1", ptr_, kPage); }, 10s));
}

// A worker that makes no call finds its server again, and with it its place at the master; what
// the server can do is learned anew.
TEST_F(SimClusterTest, IdleWorkerFindsItsRestartedServer) {
  const auto address = RankConfig().standalone_process->address;
  auto config = Node("server");
  auto server = std::make_unique<standalone::StandaloneServer>(config, address);
  ASSERT_TRUE(server->Start());
  auto rank = RankConfig();
  rank.standalone_process->worker_node_id = "worker";
  rank.standalone_process->worker_node_address = "127.0.0.1";
  auto client = CreateUMBPClient(rank);
  ASSERT_TRUE(client->RegisterMemory(ptr_, kPage));
  EXPECT_TRUE(client->SupportsRangedIO());
  const auto registered = [&] {
    const auto worker = master_->GetClient("worker");
    return worker.has_value() && worker->status == ClientStatus::ALIVE;
  };
  ASSERT_TRUE(registered());

  server->Shutdown();
  ASSERT_FALSE(registered());
  config.distributed->ranged_scratch_size = 0;
  server = std::make_unique<standalone::StandaloneServer>(config, address);
  ASSERT_TRUE(server->Start());
  EXPECT_TRUE(Await(registered));
  EXPECT_FALSE(client->SupportsRangedIO());
  EXPECT_TRUE(Await([&] { return client->ReportExternalKvBlocks({"hash"}, TierType::HBM); }));
  EXPECT_EQ(client->MatchExternalKv({"hash"}).size(), 1u);
}

TEST_P(SimClusterApiTest, RemoteRangedIoRequiresScratch) {
  auto owner = Client(Node("owner", 64), GetParam());
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage));
  ASSERT_TRUE(owner->Put("shared", ptr_, 2 * kPage));
  ASSERT_TRUE(owner->Flush());
  auto config = Node("reader", 1);
  config.distributed->ranged_scratch_size = 0;
  auto reader = Client(config, GetParam());
  EXPECT_FALSE(reader->SupportsRangedIO());
  ASSERT_TRUE(reader->RegisterMemory(ptr_, 64 * kPage));
  // Flush() does not wait until the master knows the key.
  ASSERT_TRUE(Await([&] { return reader->Get("shared", ptr_, 2 * kPage); }));
  EXPECT_EQ(reader->BatchGetRanges({"shared"}, {{ptr_}}, {{kPage}}, {{0}}),
            std::vector<bool>{false});
  EXPECT_EQ(reader->BatchPutRanges({"offload"}, {2 * kPage}, {{ptr_}}, {{2 * kPage}}, {{0}}),
            std::vector<bool>{false});
  EXPECT_FALSE(owner->Exists("offload"));
}

class SimRecacheTest : public SimClusterTest, public ::testing::WithParamInterface<MemLoc> {};
INSTANTIATE_TEST_SUITE_P(CpuAndGpuCallers, SimRecacheTest,
                         ::testing::Values(MemLoc::CPU, MemLoc::GPU));

TEST_P(SimRecacheTest, RemoteRecacheAndEvictionKeepRealMetadata) {
  auto owner = Pool("owner", false);
  auto* payload = reinterpret_cast<void*>(ptr_);
  ASSERT_TRUE(owner->Put("cached", payload, kPage));
  ASSERT_TRUE(owner->Put("evicted", payload, kPage));
  owner->Master().FlushHeartbeat();
  auto reader = Pool("reader", true);
  ASSERT_TRUE(
      reader->RegisterMemory(payload, 64 * kPage, GetParam(), GetParam() == MemLoc::GPU ? 0 : -1));
  ASSERT_TRUE(Await([&] { return reader->Exists("cached"); }));
  ASSERT_TRUE(reader->Get("cached", reinterpret_cast<void*>(ptr_ + kPage), kPage));
  auto* backend = reader->Backends().Get(TierType::DRAM);
  ASSERT_TRUE(Await([&] { return backend->Contains("cached"); }));
  EXPECT_EQ(owner->Backends().Get(TierType::DRAM)->Evict({"evicted"}).front().bytes_freed, kPage);
  owner->Master().FlushHeartbeat();
  EXPECT_FALSE(reader->Get("evicted", payload, kPage));
  ASSERT_TRUE(owner->Clear());
  EXPECT_TRUE(reader->Get("cached", payload, kPage));
  reader->Master().FlushHeartbeat();
  auto observer = Pool("observer", false);
  ASSERT_TRUE(Await([&] { return observer->Exists("cached"); }));
  EXPECT_TRUE(observer->Get("cached", payload, kPage));  // Re-cached replica serves another peer.
}

TEST_F(SimClusterTest, MissingNetworkPathAbortsRemoteWrite) {
  auto owner = Pool("owner", false);
  auto* backend = owner->Backends().Get(TierType::DRAM);
  const auto available = backend->Capacity().available_bytes;
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":1e10}})");
  auto reader = CreateUMBPClient(Node("reader", 1));
  ASSERT_TRUE(reader->RegisterMemory(ptr_, 64 * kPage));
  EXPECT_FALSE(reader->Put("failed", ptr_, 2 * kPage));
  EXPECT_FALSE(owner->Exists("failed"));
  EXPECT_EQ(backend->Capacity().available_bytes, available);
  EXPECT_TRUE(owner->Put("failed", reinterpret_cast<void*>(ptr_), 2 * kPage));
}

TEST_F(SimTest, PeerDescriptorsRejectStaleGenerationsAndRealEngines) {
  SimTransferEngine caller(Config().sim.profile_path, "caller");
  SimTransferEngine owner(Config().sim.profile_path, "owner");
  ASSERT_TRUE(caller.EnsureRemoteEngine("owner", Packed(owner)));
  auto first = owner.RegisterMemory(reinterpret_cast<void*>(0x10000), kPage, MemLoc::CPU, -1);
  auto descriptor = [](const TransferRef& ref, uint32_t backend) {
    msgpack::sbuffer bytes;
    msgpack::pack(bytes, ref.mem);
    BufferMemoryDescBytes desc;
    desc.backend_id = backend;
    desc.buffer_index = 0;
    desc.desc_bytes.assign(bytes.data(), bytes.data() + bytes.size());
    return desc;
  };
  caller.CacheRemoteBuffers("owner", {descriptor(first, 0)});
  ASSERT_TRUE(caller.HasRemoteBuffers("owner"));
  EXPECT_EQ(caller.RemoteBufferSnapshot("owner", 0).front().mem.id, first.mem.id);
  SimTransferEngine restarted(Config().sim.profile_path, "owner");
  ASSERT_TRUE(caller.EnsureRemoteEngine("owner", Packed(restarted)));
  EXPECT_FALSE(caller.HasRemoteBuffers("owner"));
  caller.CacheRemoteBuffers("owner", {descriptor(first, 0)});  // Old process generation.
  EXPECT_FALSE(caller.HasRemoteBuffers("owner"));
  MoriIoEngine real("real", mori::io::IOEngineConfig{}, 0);
  EXPECT_FALSE(real.EnsureRemoteEngine("sim", Packed(caller)));
  mori::io::EngineDesc real_desc{};
  real_desc.key = "real";
  msgpack::sbuffer packed;
  msgpack::pack(packed, real_desc);
  EXPECT_FALSE(caller.EnsureRemoteEngine("real", {packed.data(), packed.size()}));
}

TEST_F(SimClusterTest, VirtualHbmOwnerServesRegisteredGpuCaller) {
  Profile(R"({"gpu_gpu":{"channel":"hbm","latency_ns":0,"bandwidth_bytes_per_second":1e10},
    "remote_read":{"channel":"nic","latency_ns":1000000,"bandwidth_bytes_per_second":4096000},
    "remote_write":{"channel":"nic","latency_ns":1000000,"bandwidth_bytes_per_second":4096000}})");
  auto config = Node("hbm-owner", 64);
  config.distributed->medium = UMBPMedium::HBM;
  config.distributed->hbm.capacity_bytes = 64 * kPage;
  auto owner = CreateUMBPClient(config);
  ASSERT_TRUE(owner->RegisterMemory(ptr_, 64 * kPage, MemLoc::GPU, 0));
  ASSERT_TRUE(owner->Put("hbm-shared", ptr_, 2 * kPage));
  ASSERT_TRUE(owner->Flush());
  auto reader = CreateUMBPClient(Node("gpu-reader", 1));
  ASSERT_TRUE(reader->RegisterMemory(ptr_, 64 * kPage, MemLoc::GPU, 0));
  ASSERT_TRUE(Await([&] { return reader->Exists("hbm-shared"); }));
  EXPECT_TRUE(reader->Get("hbm-shared", ptr_, 2 * kPage));
  EXPECT_TRUE(reader->Put("hbm-offload", ptr_, 4 * kPage));
  EXPECT_TRUE(owner->Get("hbm-offload", ptr_, 4 * kPage));
}

TEST_F(SimTest, BounceCopiesUseSerialCpuBandwidth) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,
    "bandwidth_bytes_per_second":[10485760,20971520,31457280,41943040]},
    "remote_read":{"channel":"nic","latency_ns":0,"bandwidth_bytes_per_second":1e12},
    "remote_write":{"channel":"nic","latency_ns":0,"bandwidth_bytes_per_second":1e12}})");
  constexpr size_t bytes = 1 << 20;
  SimTransferEngine caller(Config().sim.profile_path, "caller", bytes);
  SimTransferEngine owner(Config().sim.profile_path, "owner");
  ASSERT_TRUE(caller.EnsureRemoteEngine("owner", Packed(owner)));
  auto* buffer = reinterpret_cast<void*>(Buffer(bytes));
  auto local = TransferRef::HostBytes(buffer, bytes);
  auto remote = TransferRef::Remote(owner.RegisterMemory(buffer, bytes, MemLoc::CPU, -1).mem);
  std::vector<TransferItem> items;
  for (size_t i = 0; i < 4; ++i)
    items.push_back({local, i * bytes / 4, remote, i * bytes / 4, bytes / 4, i});
  const auto start = Clock::now();
  ASSERT_TRUE(caller.Transfer(items, nullptr));
  EXPECT_GE(Clock::now() - start, 100ms);  // CPU staging is serial even with four copy threads.
  EXPECT_TRUE(caller.Transfer({{remote, 0, local, 0, bytes, 0}}, nullptr));
}

TEST_F(SimTest, CalibratedStagingChargesDirectionAndBytesAboveTheKnee) {
  Profile(R"({"cpu_cpu":{"channel":"host","latency_ns":0,"bandwidth_bytes_per_second":1e12},
    "cpu_staging":{"channel":"host","latency_ns":20000000,"bandwidth_bytes_per_second":1e12,
      "size_knee_bytes":4096,"large_size_ns_per_byte":20000},
    "cpu_staging_read":{"channel":"host","latency_ns":40000000,"bandwidth_bytes_per_second":1e12,
      "size_knee_bytes":4096,"large_size_ns_per_byte":20000},
    "remote_read":{"channel":"nic","latency_ns":0,"bandwidth_bytes_per_second":1e12},
    "remote_write":{"channel":"nic","latency_ns":0,"bandwidth_bytes_per_second":1e12}})");
  SimTransferEngine caller(Config().sim.profile_path, "caller", 2 * kPage);
  SimTransferEngine owner(Config().sim.profile_path, "owner");
  ASSERT_TRUE(caller.EnsureRemoteEngine("owner", Packed(owner)));
  auto* buffer = reinterpret_cast<void*>(Buffer(2 * kPage));
  auto local = TransferRef::HostBytes(buffer, 2 * kPage);
  auto remote = TransferRef::Remote(owner.RegisterMemory(buffer, 2 * kPage, MemLoc::CPU, -1).mem);
  for (bool read : {false, true}) {
    for (size_t bytes : {kPage / 2, kPage, 2 * kPage}) {
      const auto start = Clock::now();
      ASSERT_TRUE(caller.Transfer({{read ? remote : local, 0, read ? local : remote, 0, bytes, 0}},
                                  nullptr));
      const auto elapsed = Clock::now() - start;
      const auto expected = (read ? 40ms : 20ms) + (bytes > kPage ? 80ms : 0ms);
      EXPECT_GE(elapsed, expected);
      EXPECT_LT(elapsed, expected + 20ms);
    }
  }
}

}  // namespace
}  // namespace mori::umbp
