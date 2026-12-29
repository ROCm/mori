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

// What the owner of L1 blocks spends on a push into a reader's HBM before its
// GPU starts: the request, its unpacking and the planning, everything but the
// copy itself. Blocks of 360 pieces, over a real gRPC call.
//   bench_umbp_fabric_push <blocks a call> <callers> <calls> <0: a descriptor
//   with every range | 1: only where the memory changes>
#include <grpcpp/grpcpp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <msgpack.hpp>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/peer_service.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/mori_io_engine.h"
#include "umbp_peer.grpc.pb.h"

using namespace mori::umbp;
using Clock = std::chrono::steady_clock;

namespace {
constexpr size_t kPieces = 360, kPiece = 13824, kBlock = kPieces * kPiece, kPage = 2 << 20;
double Ms(Clock::time_point a) {
  return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

mori::io::MemoryDesc Hbm(const std::string& key, mori::io::MemoryUniqueId id, size_t bytes) {
  mori::io::MemoryDesc desc;
  desc.engineKey = key;
  desc.id = id;
  desc.deviceId = 1;
  desc.deviceBusId = "0001:01:00.0";
  desc.size = bytes;
  desc.loc = mori::io::MemoryLocationType::GPU;
  desc.fabricHandle.fill(7);
  desc.ipcHandle.fill(9);
  desc.vpodId = 2;
  desc.vpodPpodId = "7f3c2c1e-9f0b-4a4e-8a55-0d6b1f0c9a10";
  return desc;
}

// The planner of the real engine over made-up device views; copies nothing.
class PlanOnlyEngine final : public TransferEngine {
 public:
  PlanOnlyEngine() {
    api_.find = [this](uintptr_t address) { return View(address); };
    api_.required = true;
  }
  const char* Name() const override { return "plan-only"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    auto view = std::make_shared<HostFabricView>();
    view->host_base = reinterpret_cast<uintptr_t>(base);
    view->bytes = size;
    view->ref = TransferRef::HostBytes(base, size, mori::io::MemoryLocationType::GPU, 0);
    view->ref.mem = Hbm(key_, 1, size);
    std::lock_guard<std::mutex> lock(mutex_);
    view_ = std::move(view);
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  // As MoriIoEngine::CanHandle asks: the view of the endpoint, under its lock.
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    const TransferRef& local = src.HasHostPtr() ? src : dst;
    const TransferRef& remote = src.HasHostPtr() ? dst : src;
    const auto view = View(reinterpret_cast<uintptr_t>(local.host_ptr));
    return view != nullptr && FabricReaches(view->ref.mem, remote.mem);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return MakeFabricPlanBuilder(key_, 0, none_, true, &api_);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    struct Done final : TransferHandle {
      void Wait(std::vector<TransferFailure>*) override {}
    };
    for (const auto& plan : plans) segments += plan.sizes.size();
    return std::make_unique<Done>();
  }
  std::atomic<size_t> segments{0};

 private:
  std::shared_ptr<const HostFabricView> View(uintptr_t address) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return view_ && address - view_->host_base < view_->bytes ? view_ : nullptr;
  }
  const std::string key_ = "owner-node-0003.cluster.example.net:41000:0";
  const TransferRef none_;
  mutable std::mutex mutex_;
  std::shared_ptr<const HostFabricView> view_;
  HostFabricViews api_;
};

class Peers final : public PeerDirectory {
 public:
  std::vector<uint8_t> PackedLocalEngineDesc() const override { return {}; }
  bool EnsureRemoteEngine(const std::string&, const std::string&) override { return true; }
  bool HasRemoteEngine(const std::string&) const override { return true; }
  void ForgetRemote(const std::string&) override {}
  void CacheRemoteBuffers(const std::string&, const std::vector<BufferMemoryDescBytes>&) override {}
  bool HasRemoteBuffers(const std::string&) const override { return true; }
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string&, uint32_t) const override {
    return {};
  }
};
}  // namespace

int main(int argc, char** argv) {
  const size_t blocks = argc > 1 ? atol(argv[1]) : 256, callers = argc > 2 ? atol(argv[2]) : 1;
  const size_t calls = argc > 3 ? atol(argv[3]) : 4;
  const bool once = argc > 4 && atoi(argv[4]) != 0;
  auto composite = std::make_unique<CompositeTransferEngine>();
  auto owned = std::make_unique<PlanOnlyEngine>();
  PlanOnlyEngine* plan_only = owned.get();
  composite->AddEngine(std::move(owned));
  BackendRegistry registry;
  PageBackend::OwnershipConfig ownership;
  constexpr size_t kPages = (kBlock + kPage - 1) / kPage;
  ownership.buffer_sizes = {blocks * kPages * kPage};
  auto backend = MakePageBackend(TierType::DRAM, kPage, ownership, std::chrono::seconds(30),
                                 std::chrono::seconds(30));
  if (!backend->Init(composite.get()) || !registry.Register("dram", std::move(backend))) return 1;
  Peers peers;
  PeerPool pool(&registry, MakeSingleBackendPolicy(), composite.get());
  pool.EnableFabricDirect(&peers);
  for (size_t b = 0; b < blocks; ++b) {
    PoolPlacementRequest put;
    put.key = "l1/space/s/block-" + std::to_string(b);
    put.size = kBlock;
    put.tier = TierType::DRAM;
    const auto at = pool.BatchAllocate({put}).front();
    if (!pool.BatchCommit({PoolCommitRequest{{at.backend_id, at.allocation.slot_id}, put.key, {}}})
             .front()
             .commit.success)
      return 2;
  }
  PeerServiceServer server(pool);
  uint16_t port = 0;
  for (uint16_t p = 23000; p < 23100 && port == 0; ++p)
    if (server.Start(p)) port = p;
  if (port == 0) return 3;

  mori::io::EngineDesc engine;
  engine.key = "reader-node-0002.cluster.example.net:42000:0";
  msgpack::sbuffer packed_engine;
  msgpack::pack(packed_engine, engine);
  std::string descs[2];
  for (int d = 0; d < 2; ++d) {
    msgpack::sbuffer buffer;
    msgpack::pack(buffer, Hbm(engine.key, 10 + d, size_t{1} << 40));
    descs[d].assign(buffer.data(), buffer.size());
  }
  std::mutex mutex;
  std::vector<double> built, called;
  size_t wire = 0;
  const auto started = Clock::now();
  std::vector<std::thread> threads;
  for (size_t c = 0; c < callers; ++c) {
    threads.emplace_back([&, c] {
      grpc::ChannelArguments args;
      args.SetMaxReceiveMessageSize(-1);
      args.SetMaxSendMessageSize(-1);
      args.SetInt("caller", static_cast<int>(c));
      auto stub = ::umbp::UMBPPeer::NewStub(grpc::CreateCustomChannel(
          "127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials(), args));
      for (size_t n = 0; n < calls; ++n) {
        const auto t0 = Clock::now();
        ::umbp::BatchPushKeysRequest request;
        request.set_reader_id("tray-p");
        request.set_engine_desc(packed_engine.data(), packed_engine.size());
        int last = -1;
        for (size_t b = 0; b < blocks; ++b) {
          auto* key = request.add_keys();
          key->set_key("l1/space/s/block-" + std::to_string(b));
          for (size_t i = 0; i < kPieces; ++i) {
            auto* range = key->add_ranges();
            const int part = i < kPieces / 2 ? 0 : 1;
            range->set_object_offset(i * kPiece);
            range->set_length(kPiece);
            range->set_offset(i * (size_t{1} << 30) + (b * 7919 % 48000) * kPiece);
            if (!once || part != last) range->set_desc(descs[part]);
            last = part;
          }
        }
        const double b_ms = Ms(t0);
        const auto t1 = Clock::now();
        ::umbp::BatchPushKeysResponse response;
        grpc::ClientContext context;
        const auto status = stub->BatchPushKeys(&context, request, &response);
        const double c_ms = Ms(t1);
        size_t ok = 0;
        for (const bool s : response.success()) ok += s;
        std::lock_guard<std::mutex> lock(mutex);
        if (!status.ok() || ok != blocks)
          printf("call failed: %s, %zu of %zu\n", status.error_message().c_str(), ok, blocks);
        built.push_back(b_ms);
        called.push_back(c_ms);
        wire = request.ByteSizeLong();
      }
    });
  }
  for (auto& t : threads) t.join();
  const double all = Ms(started) / 1e3;
  double b = 0, c = 0;
  for (double x : built) b += x / built.size();
  for (double x : called) c += x / called.size();
  printf(
      "%zu blocks a call, %zu callers, descriptor %s: request %.1f MB, built in %.1f ms, call %.1f "
      "ms = %.2f us a piece | all callers %.1f GB/s worth of blocks | segments %zu\n",
      blocks, callers, once ? "once" : "with every range", wire / 1e6, b, c,
      1e3 * c / (blocks * kPieces), callers * calls * blocks * kBlock / all / 1e9,
      plan_only->segments.load());
  server.Stop();
  return 0;
}
