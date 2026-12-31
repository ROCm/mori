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

// Host buffers can use staging without triggering a registration warning.

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "spdlog/sinks/base_sink.h"
#include "spdlog/spdlog.h"
#include "umbp/common/nic_limits.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool_client.h"

namespace mori::umbp {
namespace {

constexpr size_t kPageSize = 4096;
constexpr size_t kPerKey = kPageSize;
constexpr size_t kCallerBuf = 1 << 20;
constexpr size_t kRemoteCap = 8 << 20;

constexpr const char* kBatchPutWarnSubstr = "BatchPut: src not registered for key=";

// Minimal sink that copies every payload into a vector for later
// substring inspection.  Derived from base_sink (mt) so it is safe to
// share across the umbp logger's worker.
class CapturingSink : public spdlog::sinks::base_sink<std::mutex> {
 public:
  std::vector<std::string> Lines() {
    std::lock_guard<std::mutex> lock(mu_);
    return lines_;
  }

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    std::lock_guard<std::mutex> lock(mu_);
    lines_.emplace_back(msg.payload.data(), msg.payload.size());
  }
  void flush_() override {}

 private:
  std::mutex mu_;
  std::vector<std::string> lines_;
};

// Attaches a CapturingSink to the umbp logger for the helper's lifetime
// and restores the original log level on destruction.
class UmbpLogCapture {
 public:
  UmbpLogCapture() {
    logger_ = mori::ModuleLogger::GetInstance().GetLogger(mori::modules::UMBP);
    saved_level_ = logger_->level();
    // Force WARN-level so MORI_UMBP_WARN reaches sinks regardless of any
    // env override that may have left the module at ERROR.
    logger_->set_level(spdlog::level::warn);
    sink_ = std::make_shared<CapturingSink>();
    sink_->set_level(spdlog::level::warn);
    logger_->sinks().push_back(sink_);
  }

  ~UmbpLogCapture() {
    auto& sinks = logger_->sinks();
    sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
    logger_->set_level(saved_level_);
  }

  size_t CountSubstring(const std::string& needle) const {
    auto lines = sink_->Lines();
    size_t n = 0;
    for (const auto& line : lines) {
      if (line.find(needle) != std::string::npos) ++n;
    }
    return n;
  }

 private:
  std::shared_ptr<spdlog::logger> logger_;
  std::shared_ptr<CapturingSink> sink_;
  spdlog::level::level_enum saved_level_ = spdlog::level::off;
};

// 2-node fixture: caller pinned to a tiny local DRAM (forces remote
// routing) + target with full 8 MiB.  Caller owns two src buffers:
// caller_buf_ (ad-hoc malloc) and registered_buf_ (registered with
// caller_->RegisterMemory).  Tests choose which one to feed BatchPut.
class BatchPutWarnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    caller_buf_ = std::malloc(kCallerBuf);
    registered_buf_ = std::malloc(kCallerBuf);
    ASSERT_NE(caller_buf_, nullptr);
    ASSERT_NE(registered_buf_, nullptr);
    std::memset(caller_buf_, 0, kCallerBuf);
    std::memset(registered_buf_, 0, kCallerBuf);

    MasterServerConfig master_cfg;
    master_cfg.listen_address = "0.0.0.0:0";
    master_ = std::make_unique<MasterServer>(std::move(master_cfg));
    server_thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 50 && master_->GetBoundPort() == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_NE(master_->GetBoundPort(), 0) << "Master failed to start";
    const std::string master_addr = "localhost:" + std::to_string(master_->GetBoundPort());

    // Caller: 1 page of local DRAM ~= zero practical capacity, so any
    // multi-key BatchPut is forced to route to the target node.  We do
    // NOT call RegisterMemory in SetUp; tests opt in by registering
    // registered_buf_ explicitly.
    PoolClientConfig cfg_caller;
    cfg_caller.master_config.node_id = "node-caller";
    cfg_caller.master_config.node_address = "127.0.0.1";
    cfg_caller.master_config.master_address = master_addr;
    cfg_caller.io_engine.host = "0.0.0.0";
    cfg_caller.io_engine.port = 0;
    // A peer service is required for the node to register a peer_address and
    // serve remote AllocateSlot/CommitSlot RPCs; without one, remote access
    // fails with "peer service connection unavailable".  Let gRPC choose the
    // port: probing for a free one and closing the socket before PoolClient
    // binds it races with everything else on a shared CI host.
    cfg_caller.auto_peer_service_port = true;
    cfg_caller.dram_page_size = kPageSize;
    cfg_caller.dram.buffer_sizes = {kPageSize};
    caller_ = std::make_unique<PoolClient>(std::move(cfg_caller));
    ASSERT_TRUE(caller_->Init());

    StartTarget("node-target", kRemoteCap);
  }

  void StartTarget(const std::string& node_id, size_t capacity) {
    PoolClientConfig cfg_target;
    cfg_target.master_config.node_id = node_id;
    cfg_target.master_config.node_address = "127.0.0.1";
    cfg_target.master_config.master_address =
        "localhost:" + std::to_string(master_->GetBoundPort());
    cfg_target.io_engine.host = "0.0.0.0";
    cfg_target.io_engine.port = 0;
    cfg_target.auto_peer_service_port = true;
    cfg_target.dram_page_size = kPageSize;
    cfg_target.dram.buffer_sizes = {capacity};
    target_ = std::make_unique<PoolClient>(std::move(cfg_target));
    ASSERT_TRUE(target_->Init());
  }

  void TearDown() override {
    if (caller_) caller_->Shutdown();
    if (target_) target_->Shutdown();
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
    std::free(caller_buf_);
    std::free(registered_buf_);
  }

  // Build a batch backed by `base` (one slot per page).  Caller chooses
  // whether `base` is a registered region (zero-copy) or a fresh malloc
  // (staging fallback).
  void MakeBatch(void* base, size_t n, std::vector<std::string>* keys,
                 std::vector<const void*>* srcs, std::vector<size_t>* sizes,
                 const std::string& key_prefix) {
    keys->clear();
    srcs->clear();
    sizes->clear();
    for (size_t i = 0; i < n; ++i) {
      auto* slot = static_cast<char*>(base) + i * kPerKey;
      std::memset(slot, static_cast<int>(0x10 + i), kPerKey);
      keys->push_back(key_prefix + std::to_string(i));
      srcs->push_back(slot);
      sizes->push_back(kPerKey);
    }
  }

  void* caller_buf_ = nullptr;
  void* registered_buf_ = nullptr;
  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  std::unique_ptr<PoolClient> caller_;
  std::unique_ptr<PoolClient> target_;
};

TEST_F(BatchPutWarnTest, StagingFallbackSucceedsWithoutWarn) {
  UmbpLogCapture cap;

  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  MakeBatch(caller_buf_, /*n=*/3, &keys, &srcs, &sizes, "stg-");

  auto results = caller_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), 3u);
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_TRUE(results[i]) << "key=" << keys[i];
  }
  EXPECT_EQ(cap.CountSubstring(kBatchPutWarnSubstr), 0u);
}

// BatchDiscard with a master: a local copy is freed at once, a copy on the
// other node through its peer service, and a copy a lookup has just leased is
// kept until the lease runs out.
TEST_F(BatchPutWarnTest, BatchDiscardFreesLocalAndRemoteCopiesWithAMaster) {
  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;

  MakeBatch(caller_buf_, /*n=*/3, &keys, &srcs, &sizes, "disc-local-");
  for (bool ok : target_->BatchPut(keys, srcs, sizes)) ASSERT_TRUE(ok);
  std::vector<bool> gone = target_->BatchDiscard(keys);
  ASSERT_EQ(gone.size(), 3u);
  for (size_t i = 0; i < gone.size(); ++i) EXPECT_TRUE(gone[i]) << "local " << keys[i];

  MakeBatch(caller_buf_, /*n=*/3, &keys, &srcs, &sizes, "disc-leased-");
  for (bool ok : target_->BatchPut(keys, srcs, sizes)) ASSERT_TRUE(ok);
  for (bool found : target_->BatchExists(keys)) EXPECT_TRUE(found);  // a lookup: leases them
  gone = target_->BatchDiscard(keys);
  for (size_t i = 0; i < gone.size(); ++i) EXPECT_FALSE(gone[i]) << "leased " << keys[i];
  std::this_thread::sleep_for(std::chrono::milliseconds(5500));
  gone = target_->BatchDiscard(keys);
  for (size_t i = 0; i < gone.size(); ++i) EXPECT_TRUE(gone[i]) << "lease over " << keys[i];

  MakeBatch(caller_buf_, /*n=*/3, &keys, &srcs, &sizes, "disc-remote-");
  std::vector<bool> put = caller_->BatchPut(keys, srcs, sizes);  // the caller has no room: routed
  bool all_put = true;
  for (bool ok : put) all_put = all_put && ok;
  if (!all_put) GTEST_SKIP() << "no transport to the other node here";
  // The master hears of the new copies on the other node's next heartbeat,
  // and the write leaves them leased for a moment: ask until they are gone.
  std::vector<bool> freed(keys.size(), false);
  for (int attempt = 0; attempt < 24; ++attempt) {
    gone = caller_->BatchDiscard(keys);
    bool all_freed = true;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (i < gone.size() && gone[i]) freed[i] = true;
      all_freed = all_freed && freed[i];
    }
    if (all_freed) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  for (size_t i = 0; i < freed.size(); ++i) EXPECT_TRUE(freed[i]) << "remote " << keys[i];
}

TEST_F(BatchPutWarnTest, RegisteredSrcsNoWarn) {
  ASSERT_TRUE(caller_->RegisterMemory(registered_buf_, kCallerBuf));

  UmbpLogCapture cap;

  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  MakeBatch(registered_buf_, /*n=*/4, &keys, &srcs, &sizes, "zc-");

  auto results = caller_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), 4u);
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_TRUE(results[i]) << "key=" << keys[i];
  }
  EXPECT_EQ(cap.CountSubstring(kBatchPutWarnSubstr), 0u);

  caller_->DeregisterMemory(registered_buf_);
}

// All-LOCAL BatchPut: even if srcs are un-registered, the WARN must
// stay silent because the local memcpy branch does not exercise
// FindRegisteredMemory and the staging fallback never applies.  The
// fixture forces this by having target_ run BatchPut on itself.
TEST_F(BatchPutWarnTest, AllLocalBatchNoWarn) {
  UmbpLogCapture cap;

  std::vector<char> unreg(4 * kPerKey, 0);
  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  for (size_t i = 0; i < 4; ++i) {
    auto* slot = unreg.data() + i * kPerKey;
    std::memset(slot, static_cast<int>(0x70 + i), kPerKey);
    keys.push_back("local-" + std::to_string(i));
    srcs.push_back(slot);
    sizes.push_back(kPerKey);
  }

  auto results = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), 4u);
  size_t ok = 0;
  for (bool b : results) {
    if (b) ++ok;
  }
  EXPECT_GT(ok, 0u);
  EXPECT_EQ(cap.CountSubstring(kBatchPutWarnSubstr), 0u)
      << "Local-route BatchPut must not emit the batch-level WARN even with "
         "un-registered srcs (the WARN lives in the remote else branch only).";
}

// Use target_ directly to keep this check independent of remote RDMA.
TEST_F(BatchPutWarnTest, ZeroSizePutEntriesFailOthersSucceed) {
  std::vector<char> buf(3 * kPerKey, 0);
  std::memset(buf.data(), 0x21, kPerKey);
  std::memset(buf.data() + 2 * kPerKey, 0x23, kPerKey);

  std::vector<std::string> keys = {"zs-a", "zs-zero", "zs-b"};
  std::vector<const void*> srcs = {buf.data(), buf.data() + kPerKey, buf.data() + 2 * kPerKey};
  std::vector<size_t> sizes = {kPerKey, 0, kPerKey};

  auto results = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), 3u);
  EXPECT_TRUE(results[0]) << "key=" << keys[0];
  EXPECT_FALSE(results[1]) << "zero-size put must be filtered to failure";
  EXPECT_TRUE(results[2]) << "key=" << keys[2];
}

// The second entry finds the first one's reservation: the key is being stored, so not a failure.
TEST_F(BatchPutWarnTest, KeyAlreadyBeingStoredIsNotAFailure) {
  std::vector<char> buf(kPerKey, 0x31);
  std::vector<std::string> keys = {"dup", "dup"};
  std::vector<const void*> srcs = {buf.data(), buf.data()};
  std::vector<size_t> sizes = {kPerKey, kPerKey};

  auto results = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_TRUE(results[0]);
  EXPECT_TRUE(results[1]);
}

// Read locally on target_ to isolate zero-size handling from RDMA.
TEST_F(BatchPutWarnTest, ZeroSizeGetEntriesFailOthersSucceed) {
  std::vector<char> src(2 * kPerKey, 0);
  std::memset(src.data(), 0x31, kPerKey);
  std::memset(src.data() + kPerKey, 0x32, kPerKey);
  std::vector<std::string> pkeys = {"zg-a", "zg-b"};
  std::vector<const void*> psrcs = {src.data(), src.data() + kPerKey};
  std::vector<size_t> psizes = {kPerKey, kPerKey};
  auto pres = target_->BatchPut(pkeys, psrcs, psizes);
  ASSERT_EQ(pres.size(), 2u);
  ASSERT_TRUE(pres[0]);
  ASSERT_TRUE(pres[1]);

  std::vector<char> dst(3 * kPerKey, 0);
  std::vector<std::string> gkeys = {"zg-a", "zg-zero", "zg-b"};
  std::vector<void*> gdsts = {dst.data(), dst.data() + kPerKey, dst.data() + 2 * kPerKey};
  std::vector<size_t> gsizes = {kPerKey, 0, kPerKey};

  auto gres = target_->BatchGet(gkeys, gdsts, gsizes);
  ASSERT_EQ(gres.size(), 3u);
  EXPECT_TRUE(gres[0]) << "key=" << gkeys[0];
  EXPECT_FALSE(gres[1]) << "zero-size get must be filtered to failure";
  EXPECT_TRUE(gres[2]) << "key=" << gkeys[2];
}

// Check a varying byte pattern because an incorrect coalesced run can still report success.

namespace {
void FillPattern(char* buf, size_t bytes, uint8_t seed) {
  for (size_t i = 0; i < bytes; ++i) {
    buf[i] = static_cast<char>((i * 31u + seed) & 0xFFu);
  }
}
}  // namespace

TEST_F(BatchPutWarnTest, MultiPageObjectRoundTripsByteExact) {
  constexpr size_t kPages = 4;
  constexpr size_t kSize = kPages * kPageSize;  // whole pages, no partial tail

  std::vector<char> src(kSize);
  FillPattern(src.data(), kSize, 0x5A);
  std::vector<std::string> keys = {"mp-full"};
  std::vector<const void*> srcs = {src.data()};
  std::vector<size_t> sizes = {kSize};
  auto pres = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(pres.size(), 1u);
  ASSERT_TRUE(pres[0]);

  std::vector<char> dst(kSize, 0);
  std::vector<void*> dsts = {dst.data()};
  auto gres = target_->BatchGet(keys, dsts, sizes);
  ASSERT_EQ(gres.size(), 1u);
  ASSERT_TRUE(gres[0]);
  EXPECT_EQ(std::memcmp(src.data(), dst.data(), kSize), 0)
      << "multi-page object did not round trip byte-exact";
}

TEST_F(BatchPutWarnTest, MultiPageObjectWithPartialTailRoundTripsByteExact) {
  // Deliberately not a page multiple: the final page is short, which is the
  // one place LogicalPageBytes differs and the easiest boundary to get wrong
  // when accumulating a run length.
  constexpr size_t kSize = 3 * kPageSize + 1234;

  std::vector<char> src(kSize);
  FillPattern(src.data(), kSize, 0xA5);
  std::vector<std::string> keys = {"mp-tail"};
  std::vector<const void*> srcs = {src.data()};
  std::vector<size_t> sizes = {kSize};
  auto pres = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(pres.size(), 1u);
  ASSERT_TRUE(pres[0]);

  // One extra byte of guard on each side catches a run that copies too much.
  std::vector<char> dst(kSize + 2, 0x7E);
  std::vector<void*> dsts = {dst.data() + 1};
  auto gres = target_->BatchGet(keys, dsts, sizes);
  ASSERT_EQ(gres.size(), 1u);
  ASSERT_TRUE(gres[0]);
  EXPECT_EQ(std::memcmp(src.data(), dst.data() + 1, kSize), 0)
      << "partial-tail object did not round trip byte-exact";
  EXPECT_EQ(dst.front(), static_cast<char>(0x7E)) << "run underran the destination";
  EXPECT_EQ(dst.back(), static_cast<char>(0x7E)) << "run overran the destination";
}

namespace {

// Device memory is not available on every machine that runs this suite (and is
// not available at all in a container without /dev/kfd), so the GPU cases skip
// rather than fail. A skip here is not a pass — it means the case did not run.
bool DeviceMemoryAvailable() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return count > 0;
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) {
    if (hipMalloc(&ptr_, bytes) != hipSuccess) {
      (void)hipGetLastError();
      ptr_ = nullptr;
    }
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) (void)hipFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* get() const { return ptr_; }
  bool Valid() const { return ptr_ != nullptr; }

 private:
  void* ptr_ = nullptr;
};

}  // namespace

// The multi-page local copy must coalesce runs without treating a device pointer as host memory.
TEST_F(BatchPutWarnTest, DeviceBufferRoundTripsByteExactOnLocalPath) {
  if (!DeviceMemoryAvailable()) GTEST_SKIP() << "no HIP device available";

  constexpr size_t kSize = 3 * kPageSize + 512;  // multi-page with a short tail
  DeviceBuffer device_src(kSize);
  DeviceBuffer device_dst(kSize);
  if (!device_src.Valid() || !device_dst.Valid()) GTEST_SKIP() << "hipMalloc failed";

  std::vector<char> host(kSize);
  FillPattern(host.data(), kSize, 0x3C);
  ASSERT_EQ(hipMemcpy(device_src.get(), host.data(), kSize, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipMemset(device_dst.get(), 0, kSize), hipSuccess);

  std::vector<std::string> keys = {"gpu-local"};
  std::vector<const void*> srcs = {device_src.get()};
  std::vector<size_t> sizes = {kSize};
  auto pres = target_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(pres.size(), 1u);
  ASSERT_TRUE(pres[0]) << "device-source put must be handled by HbmCopyEngine";

  std::vector<void*> dsts = {device_dst.get()};
  auto gres = target_->BatchGet(keys, dsts, sizes);
  ASSERT_EQ(gres.size(), 1u);
  ASSERT_TRUE(gres[0]) << "device-destination get must be handled by HbmCopyEngine";

  std::vector<char> back(kSize, 0);
  ASSERT_EQ(hipMemcpy(back.data(), device_dst.get(), kSize, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(std::memcmp(host.data(), back.data(), kSize), 0)
      << "device round trip through the local path was not byte-exact";
}

// Host staging would dereference a device pointer. Check the warning to distinguish a rejected
// transfer from an unrelated failure.
TEST_F(BatchPutWarnTest, UnregisteredDeviceSourceIsRejectedNotHostStaged) {
  if (!DeviceMemoryAvailable()) GTEST_SKIP() << "no HIP device available";

  constexpr size_t kKeys = 4;
  DeviceBuffer device_src(kKeys * kPerKey);
  if (!device_src.Valid()) GTEST_SKIP() << "hipMalloc failed";
  ASSERT_EQ(hipMemset(device_src.get(), 0x6B, kKeys * kPerKey), hipSuccess);

  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  for (size_t i = 0; i < kKeys; ++i) {
    keys.push_back("gpu-remote-" + std::to_string(i));
    srcs.push_back(static_cast<const char*>(device_src.get()) + i * kPerKey);
    sizes.push_back(kPerKey);
  }

  UmbpLogCapture cap;
  auto results = caller_->BatchPut(keys, srcs, sizes);
  ASSERT_EQ(results.size(), keys.size()) << "result vector length must be preserved";
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_FALSE(results[i]) << "key=" << keys[i]
                             << ": unregistered device memory must not be host-staged";
  }
  EXPECT_GE(cap.CountSubstring("transfer unplannable"), 1u)
      << "the batch failed, but not because the transfer layer refused the GPU endpoint";

  // None of the keys may have been published either, or a later Get would hand
  // back whatever the staging buffer happened to hold.
  auto exists = caller_->BatchExists(keys);
  ASSERT_EQ(exists.size(), keys.size());
  for (size_t i = 0; i < exists.size(); ++i) {
    EXPECT_FALSE(exists[i]) << "key=" << keys[i] << " was published despite a failed put";
  }
}

// AINIC firmware before 1.117.5-a-190 translates 1 GiB of 4 KiB pages of a region. What
// lies past that read as other bytes, or as zeros, and the transfer succeeded. With other
// NICs only a limit of the test's own shows that nothing gets lost where memory is divided.
class PastRegionLimitTest : public BatchPutWarnTest, public ::testing::WithParamInterface<size_t> {
 protected:
  void SetUp() override {
    SetNicRegionLimitForTest(GetParam());
    BatchPutWarnTest::SetUp();
  }
  void TearDown() override {
    BatchPutWarnTest::TearDown();
    SetNicRegionLimitForTest(0);
  }
  static size_t Limit() { return (GetParam() != 0 ? GetParam() : kAinicRegionPages) * 4096; }
};
INSTANTIATE_TEST_SUITE_P(, PastRegionLimitTest, ::testing::Values(256, 0), [](const auto& info) {
  return std::string(info.param != 0 ? "OfTheTest" : "OfTheNic");
});

TEST_P(PastRegionLimitTest, ABufferArrivesWhole) {
  const size_t kLimit = Limit(), kTotal = kLimit + kCallerBuf;
  auto* pages = static_cast<char*>(mmap(nullptr, kTotal + kPageSize, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, /*fd=*/-1, /*offset=*/0));
  ASSERT_NE(pages, MAP_FAILED);
  madvise(pages, kTotal + kPageSize, MADV_NOHUGEPAGE);
  auto* buffer = pages + 64;  // as malloc returns one
  ASSERT_TRUE(caller_->RegisterMemory(buffer, kTotal));
  EXPECT_TRUE(caller_->RegisterMemory(buffer, kTotal));  // again is no error
  EXPECT_FALSE(caller_->RegisterMemory(buffer, kTotal + kPageSize));
  const std::vector<size_t> offsets = {0, kLimit - kPerKey - 64, kLimit - kPerKey, kLimit - 64,
                                       kTotal - kPerKey};
  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<void*> dsts;
  std::vector<std::vector<char>> read(offsets.size(), std::vector<char>(kPerKey));
  for (size_t i = 0; i < offsets.size(); ++i) {
    for (size_t b = 0; b < kPerKey; ++b)
      buffer[offsets[i] + b] = static_cast<char>((offsets[i] + b) * 31 >> 3);
    keys.push_back("past-" + std::to_string(i));
    srcs.push_back(buffer + offsets[i]);
    dsts.push_back(read[i].data());
  }
  const std::vector<size_t> sizes(offsets.size(), kPerKey);
  const std::vector<bool> all(offsets.size(), true);
  EXPECT_EQ(caller_->BatchPut(keys, srcs, sizes), all);
  ASSERT_EQ(target_->BatchGet(keys, dsts, sizes), all);  // which holds them
  for (size_t i = 0; i < offsets.size(); ++i)
    EXPECT_EQ(std::memcmp(read[i].data(), buffer + offsets[i], kPerKey), 0)
        << "written from offset " << offsets[i];
  // And into the buffer, once the master has heard of them with the other node's heartbeat.
  for (int attempt = 0; attempt < 100 && caller_->BatchExists(keys) != all; ++attempt)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  for (size_t i = 0; i < offsets.size(); ++i) {
    std::memset(buffer + offsets[i], 0, kPerKey);
    ASSERT_TRUE(caller_->Get(keys[i], buffer + offsets[i], kPerKey));
    EXPECT_EQ(std::memcmp(buffer + offsets[i], read[i].data(), kPerKey), 0)
        << "read to offset " << offsets[i];
  }
  caller_->DeregisterMemory(buffer);
  EXPECT_TRUE(caller_->RegisterMemory(buffer + kLimit, kCallerBuf));  // no piece is left
  caller_->DeregisterMemory(buffer + kLimit);
  munmap(pages, kTotal + kPageSize);
}

// The same of a node's own pool, in 4 KiB pages: what other nodes store past the limit.
TEST_P(PastRegionLimitTest, APoolKeepsWhatArrives) {
  const size_t kLimit = Limit();
  target_->Shutdown();
  StartTarget("node-large-target", kLimit + kRemoteCap);
  auto* filler = static_cast<char*>(mmap(nullptr, kLimit, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, /*fd=*/-1, /*offset=*/0));
  ASSERT_NE(filler, MAP_FAILED);
  ASSERT_TRUE(target_->Put("filler", filler, kLimit));
  munmap(filler, kLimit);

  constexpr size_t kKeys = 4;
  std::vector<char> values(kKeys * kPerKey), read(kKeys * kPerKey);
  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<void*> dsts;
  for (size_t b = 0; b < values.size(); ++b) values[b] = static_cast<char>(b * 31 >> 3);
  for (size_t i = 0; i < kKeys; ++i) {
    keys.push_back("beyond-" + std::to_string(i));
    srcs.push_back(values.data() + i * kPerKey);
    dsts.push_back(read.data() + i * kPerKey);
  }
  const std::vector<size_t> sizes(kKeys, kPerKey);
  const std::vector<bool> all(kKeys, true);
  ASSERT_EQ(caller_->BatchPut(keys, srcs, sizes), all);
  ASSERT_EQ(target_->BatchGet(keys, dsts, sizes), all);
  EXPECT_EQ(read, values) << "written by another node";
  std::fill(read.begin(), read.end(), 0);
  for (int attempt = 0; attempt < 100 && caller_->BatchExists(keys) != all; ++attempt)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ASSERT_EQ(caller_->BatchGet(keys, dsts, sizes), all);
  EXPECT_EQ(read, values) << "read by another node";
}

}  // namespace
}  // namespace mori::umbp
