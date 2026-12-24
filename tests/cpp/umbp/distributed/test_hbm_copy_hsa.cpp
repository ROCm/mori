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
//
// The SDMA batch copy (UMBP_HBM_COPY_HSA): the copy unit itself, then
// HbmCopyEngine::Submit taking plans through it.  ROCr reads
// HSA_SDMA_LINEAR_B2B once, when it initialises, so main() sets both variables
// before anything touches HIP.  Needs a GPU and ROCr's batch copy; skips without.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"

namespace mori::umbp {
namespace {

constexpr size_t kFragment = 8448;         // an indexer row of the KV pool
constexpr size_t kStride = 2 * kFragment;  // gaps keep neighbouring fragments apart
// Two ops: 4096 + 904.
constexpr int kFragments = 5000;

// Why these tests cannot run here, or null.
const char* Unavailable(int devices_needed = 1) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < devices_needed) {
    return devices_needed > 2   ? "needs three GPUs"
           : devices_needed > 1 ? "needs two GPUs"
                                : "needs a GPU";
  }
  if (!HsaBatchCopyEnabled()) return "HSA batch copy unavailable here";
  return nullptr;
}

#define SKIP_UNLESS_READY(...)                          \
  if (const char* why_not = Unavailable(__VA_ARGS__)) { \
    GTEST_SKIP() << why_not;                            \
  }

// Page-aligned host memory, so that it can be registered.
class HostBuffer {
 public:
  explicit HostBuffer(size_t bytes) : bytes_(bytes) {
    ptr_ = static_cast<char*>(
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ptr_ == MAP_FAILED) ptr_ = nullptr;
    if (ptr_ != nullptr) std::memset(ptr_, 0, bytes);
  }
  ~HostBuffer() {
    if (registered_) (void)hipHostUnregister(ptr_);
    if (ptr_ != nullptr) munmap(ptr_, bytes_);
  }
  bool Register() {
    registered_ = hipHostRegister(ptr_, bytes_, hipHostRegisterMapped | hipHostRegisterPortable) ==
                  hipSuccess;
    return registered_;
  }
  char* data() { return ptr_; }
  size_t size() const { return bytes_; }
  // The address the GPU uses for this memory once it is registered.  It is the
  // host address when ROCr registers host memory as SVM, and another one when it
  // does not (HSA_USE_SVM=0, or a driver without SVM).
  char* GpuAddress() const {
    void* address = nullptr;
    return hipHostGetDevicePointer(&address, ptr_, 0) == hipSuccess ? static_cast<char*>(address)
                                                                    : nullptr;
  }

 private:
  char* ptr_ = nullptr;
  size_t bytes_;
  bool registered_ = false;
};

void FillPattern(char* p, size_t bytes, unsigned seed) {
  for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<char>(i * 131 + seed * 7919 + (i >> 7));
}

// Every fragment equals `expected`; every byte between fragments equals `gap`.
void ExpectFragments(const char* actual, const char* expected, char gap, const char* what,
                     int count = kFragments, size_t fragment = kFragment, size_t stride = kStride) {
  for (int i = 0; i < count; ++i) {
    const size_t at = i * stride;
    ASSERT_EQ(std::memcmp(actual + at, expected + at, fragment), 0) << what << " fragment " << i;
    for (size_t j = fragment; j < stride; j += 997) {
      ASSERT_EQ(actual[at + j], gap) << what << " gap after fragment " << i;
    }
  }
}

HsaCopyList Fragments(const char* src, char* dst, int count = kFragments) {
  HsaCopyList fragments;
  for (int i = 0; i < count; ++i) fragments.Add(src + i * kStride, dst + i * kStride, kFragment);
  return fragments;
}

// The lists hold the fragments in order, leave out those of 0 bytes, and keep a prefix.
TEST(HsaCopyList, KeepsOrderLeavesOutEmptyFragmentsAndTruncates) {
  char a[4], b[4];
  HsaCopyList list;
  list.Add(a, b, 1);
  list.Add(a + 1, b + 1, 0);
  list.Add(a + 2, b + 2, 2);
  ASSERT_EQ(list.size(), 2u);
  EXPECT_EQ(list.src()[1], a + 2);
  EXPECT_EQ(list.dst()[1], b + 2);
  EXPECT_EQ(list.bytes()[1], 2u);
  list.Truncate(1);
  ASSERT_EQ(list.size(), 1u);
  EXPECT_EQ(list.src()[0], a);
  EXPECT_EQ(list.bytes()[0], 1u);
}

TEST(HsaBatchCopy, HostToGpuAndBackAcrossSeveralOps) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * kFragments;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  FillPattern(host.data(), span, 1);
  const std::vector<char> original(host.data(), host.data() + span);

  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream

  std::string error;
  auto fragments = Fragments(host_gpu, static_cast<char*>(device));
  ASSERT_EQ(HsaBatchCopy(-1, 0, fragments, &error), HsaCopyStatus::kDone) << error;
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  // And back, into a host region that was zeroed.
  std::memset(host.data(), 0, span);
  auto back = Fragments(static_cast<char*>(device), host_gpu);
  ASSERT_EQ(HsaBatchCopy(0, -1, back, &error), HsaCopyStatus::kDone) << error;
  ExpectFragments(host.data(), original.data(), 0, "from the device");
  (void)hipFree(device);
}

TEST(HsaBatchCopy, BetweenTwoGpus) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 2);

  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  (void)hipDeviceEnablePeerAccess(1, 0);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(0, 0);
  (void)hipGetLastError();
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream

  std::string error;
  auto fragments = Fragments(static_cast<char*>(from), static_cast<char*>(to));
  ASSERT_EQ(HsaBatchCopy(0, 1, fragments, &error), HsaCopyStatus::kDone) << error;
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu");
  (void)hipFree(from);
  (void)hipFree(to);
}

// Peer access both ways between every pair of `devices`: what a relay's copy engine
// needs to read the source and write the destination (HbmCopyEngine checks the same
// before it hands a relay to HsaBatchCopy).
void EnablePeers(const std::vector<int>& devices) {
  for (const int x : devices) {
    for (const int y : devices) {
      if (x == y) continue;
      (void)hipSetDevice(x);
      (void)hipDeviceEnablePeerAccess(y, 0);
    }
  }
  (void)hipGetLastError();
}

// UMBP_HBM_COPY_HSA_RELAY (the test_hbm_copy_hsa_relay and _pull runs set it): a batch
// between two GPUs shared out over the source's engine and the relays' engines lands in
// full, and the relays were used.  Skips without the variable, or with "all" on a host
// with no third GPU.
TEST(HsaBatchCopy, BetweenTwoGpusThroughRelays) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  const std::vector<int> relays = HsaBatchRelayCandidates(0, 1, span);
  if (relays.empty()) GTEST_SKIP() << "no relay for GPU 0 -> 1 (UMBP_HBM_COPY_HSA_RELAY)";
  std::vector<int> devices = {0, 1};
  devices.insert(devices.end(), relays.begin(), relays.end());
  EnablePeers(devices);

  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 5);
  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  const uint64_t relayed = HsaBatchRelayCount();
  auto fragments = Fragments(static_cast<char*>(from), static_cast<char*>(to));
  ASSERT_EQ(HsaBatchCopy(0, 1, fragments, &error, relays), HsaCopyStatus::kDone) << error;
  EXPECT_EQ(HsaBatchRelayCount(), relayed + 1);
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu through relays");
  (void)hipFree(from);
  (void)hipFree(to);
}

// Paths share a batch by bytes: a batch under 64 KiB per path stays on the source's engine
// whatever its fragment count, and one large fragment is cut between the paths and still
// lands byte for byte, its neighbours untouched.
TEST(HsaBatchCopy, RelaysShareBytesNotFragments) {
  SKIP_UNLESS_READY(2)
  const std::vector<int> relays = HsaBatchRelayCandidates(0, 1, 1ULL << 30);
  if (relays.empty()) GTEST_SKIP() << "no relay for GPU 0 -> 1 (UMBP_HBM_COPY_HSA_RELAY)";
  std::vector<int> devices = {0, 1};
  devices.insert(devices.end(), relays.begin(), relays.end());
  EnablePeers(devices);

  // Odd sizes, so the cuts are not all on 4 KiB boundaries.
  const size_t big = (5ULL << 20) + 333, guard = 4096, span = guard + big + guard;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 6);
  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  std::vector<char> landed(span);
  auto run = [&](const HsaCopyList& fragments, bool expect_relayed, const char* what) {
    ASSERT_EQ(hipSetDevice(1), hipSuccess);
    ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const uint64_t relayed = HsaBatchRelayCount();
    ASSERT_EQ(HsaBatchCopy(0, 1, fragments, &error, relays), HsaCopyStatus::kDone) << error;
    EXPECT_EQ(HsaBatchRelayCount(), relayed + (expect_relayed ? 1 : 0)) << what;
    ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  };

  // Two fragments of 8448 B: under 64 KiB per path, so no relay.
  run(Fragments(static_cast<char*>(from), static_cast<char*>(to), 2), false, "two small");
  ExpectFragments(landed.data(), pattern.data(), 0, "two small fragments", 2);

  // One fragment of 5 MiB + 333 B: cut over every path.
  HsaCopyList one;
  one.Add(static_cast<char*>(from) + guard, static_cast<char*>(to) + guard, big);
  run(one, true, "one large");
  EXPECT_EQ(std::memcmp(landed.data() + guard, pattern.data() + guard, big), 0);
  for (size_t j = 0; j < guard; ++j) {
    ASSERT_EQ(landed[j], 0) << "before the fragment, byte " << j;
    ASSERT_EQ(landed[guard + big + j], 0) << "after the fragment, byte " << j;
  }
  (void)hipFree(from);
  (void)hipFree(to);
}

// Which GPUs may be relays: the configured ones, never the source, the destination
// only first and only with "pull", no GPU twice, and only for a GPU -> GPU batch of at
// least the minimum size.
TEST(HsaBatchCopy, RelayCandidatesLeaveOutEndpointsHostAndSmallBatches) {
  SKIP_UNLESS_READY(2)
  const std::vector<int> relays = HsaBatchRelayCandidates(0, 1, 1ULL << 30);
  if (relays.empty()) GTEST_SKIP() << "no relay for GPU 0 -> 1 (UMBP_HBM_COPY_HSA_RELAY)";
  for (size_t i = 0; i < relays.size(); ++i) {
    EXPECT_NE(relays[i], 0);
    if (i > 0) EXPECT_NE(relays[i], 1) << "the destination can only come first";
    for (size_t j = 0; j < i; ++j) EXPECT_NE(relays[i], relays[j]);
  }
  EXPECT_TRUE(HsaBatchRelayCandidates(0, 1, 4096).empty());         // under the minimum
  EXPECT_TRUE(HsaBatchRelayCandidates(-1, 1, 1ULL << 30).empty());  // a host side
  EXPECT_TRUE(HsaBatchRelayCandidates(0, -1, 1ULL << 30).empty());
  EXPECT_TRUE(HsaBatchRelayCandidates(1, 1, 1ULL << 30).empty());  // one device
}

// Which GPUs may be host -> GPU relays: the configured ones, never the destination, no
// GPU twice, and only for a batch of at least the minimum size to a GPU.
TEST(HsaBatchCopy, H2DRelayCandidatesLeaveOutTheDestinationAndSmallBatches) {
  SKIP_UNLESS_READY(2)
  const std::vector<int> relays = HsaBatchH2DRelayCandidates(1, 1ULL << 30);
  if (relays.empty()) GTEST_SKIP() << "no relay for host -> GPU 1 (UMBP_HBM_COPY_HSA_RELAY_H2D)";
  for (size_t i = 0; i < relays.size(); ++i) {
    EXPECT_NE(relays[i], 1);
    for (size_t j = 0; j < i; ++j) EXPECT_NE(relays[i], relays[j]);
  }
  EXPECT_TRUE(HsaBatchH2DRelayCandidates(1, 4096).empty());  // under the minimum
  EXPECT_TRUE(HsaBatchH2DRelayCandidates(-1, 1ULL << 30).empty());
}

// UMBP_HBM_COPY_HSA_RELAY_H2D (the test_hbm_copy_hsa_relay_h2d run sets it): a host ->
// GPU batch shared out over the destination's engine and the relays' engines lands in
// full, and the relays were used.  A relay's engine reads the host at the address the
// destination uses, so this needs every GPU involved to map the buffer at one address.
TEST(HsaBatchCopy, HostToGpuThroughRelays) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  const std::vector<int> relays = HsaBatchH2DRelayCandidates(1, span);
  if (relays.empty()) GTEST_SKIP() << "no relay for host -> GPU 1 (UMBP_HBM_COPY_HSA_RELAY_H2D)";
  std::vector<int> devices = {1};
  devices.insert(devices.end(), relays.begin(), relays.end());
  EnablePeers(devices);

  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  for (const int relay : relays) {
    ASSERT_EQ(hipSetDevice(relay), hipSuccess);
    if (host.GpuAddress() != host_gpu) {
      GTEST_SKIP() << "GPU " << relay << " maps the host buffer at another address";
    }
  }
  FillPattern(host.data(), span, 9);
  const std::vector<char> original(host.data(), host.data() + span);

  void* to = nullptr;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  const uint64_t relayed = HsaBatchRelayCount();
  auto fragments = Fragments(host_gpu, static_cast<char*>(to));
  ASSERT_EQ(HsaBatchCopy(-1, 1, fragments, &error, relays), HsaCopyStatus::kDone) << error;
  EXPECT_EQ(HsaBatchRelayCount(), relayed + 1);
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), original.data(), 0, "host to gpu through relays");
  (void)hipFree(to);
}

// With skip_busy, the paths whose engine is in use are left out, the source's included,
// and the batch lands over the others; with every path busy it goes over the source's
// engine alone; without skip_busy a busy engine is used as before.
TEST(HsaBatchCopy, BusyEnginesAreLeftOut) {
  SKIP_UNLESS_READY(3)
  const size_t span = kStride * kFragments;
  EnablePeers({0, 1, 2});
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 11);
  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  auto fragments = Fragments(static_cast<char*>(from), static_cast<char*>(to));
  const std::vector<int> relays = {1, 2};  // the destination's engine (pull) and GPU 2's
  std::vector<char> landed(span);
  auto copy = [&](bool skip_busy, uint64_t skipped, bool relayed, const char* what) {
    ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const uint64_t skips = HsaBatchBusySkipCount();
    const uint64_t relays_before = HsaBatchRelayCount();
    std::string error;
    ASSERT_EQ(HsaBatchCopy(0, 1, fragments, &error, relays, skip_busy), HsaCopyStatus::kDone)
        << what << ": " << error;
    EXPECT_EQ(HsaBatchBusySkipCount(), skips + skipped) << what;
    EXPECT_EQ(HsaBatchRelayCount(), relays_before + (relayed ? 1 : 0)) << what;
    ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
    ExpectFragments(landed.data(), pattern.data(), 0, what);
  };
  {
    const ScopedCopyEngineUse busy(0);
    copy(true, 1, true, "the source's engine busy");
  }
  {
    const ScopedCopyEngineUse busy0(0), busy1(1), busy2(2);
    copy(true, 2, false, "every engine busy");
  }
  {
    const ScopedCopyEngineUse busy(0);
    copy(false, 0, true, "busy, without skip_busy");
  }
  copy(true, 0, true, "nothing busy");
  (void)hipFree(from);
  (void)hipFree(to);
}

// Host -> GPU with skip_busy: a busy destination engine is left out and the relay copies
// the whole batch.
TEST(HsaBatchCopy, HostToGpuLeavesOutABusyDestinationEngine) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  EnablePeers({0, 1});
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  if (host.GpuAddress() != host_gpu) GTEST_SKIP() << "GPU 0 maps the host buffer elsewhere";
  FillPattern(host.data(), span, 12);
  const std::vector<char> original(host.data(), host.data() + span);
  void* to = nullptr;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  const uint64_t skips = HsaBatchBusySkipCount();
  std::string error;
  {
    const ScopedCopyEngineUse busy(1);
    auto fragments = Fragments(host_gpu, static_cast<char*>(to));
    ASSERT_EQ(HsaBatchCopy(-1, 1, fragments, &error, {0}, true), HsaCopyStatus::kDone) << error;
  }
  EXPECT_EQ(HsaBatchBusySkipCount(), skips + 1);
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), original.data(), 0, "host to gpu over the relay alone");
  (void)hipFree(to);
}

// The destination's own engine as the second path ("pull"), whatever the variable says:
// half of the batch is copied by GPU 0's engine, half by GPU 1's, which reads GPU 0's
// memory through peer access.  ROCr takes a GPU named as the op's src_agent as the copy
// engine even when it holds the destination and not the source.
TEST(HsaBatchCopy, TheDestinationsEngineCopiesHalf) {
  SKIP_UNLESS_READY(2)
  EnablePeers({0, 1});
  const size_t span = kStride * kFragments;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 7);
  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  const uint64_t relayed = HsaBatchRelayCount();
  auto fragments = Fragments(static_cast<char*>(from), static_cast<char*>(to));
  ASSERT_EQ(HsaBatchCopy(0, 1, fragments, &error, {1}), HsaCopyStatus::kDone) << error;
  EXPECT_EQ(HsaBatchRelayCount(), relayed + 1);
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu, half pulled");
  (void)hipFree(from);
  (void)hipFree(to);
}

// Several threads copying at once, each over the source's and the destination's engines
// and any relays: each thread hands the paths beyond the first to its own submit
// threads.  Every batch is checked.  Between some batches a thread waits long enough for
// its submit threads to fall asleep, so that waking them is covered as well as finding
// them awake.
TEST(HsaBatchCopy, ConcurrentCallersOverSeveralPaths) {
  SKIP_UNLESS_READY(2)
  std::vector<int> relays = {1};
  for (const int device : HsaBatchRelayCandidates(0, 1, 1ULL << 30)) {
    if (device != 1) relays.push_back(device);
  }
  std::vector<int> devices = {0, 1};
  devices.insert(devices.end(), relays.begin() + 1, relays.end());
  EnablePeers(devices);

  constexpr int kThreads = 4;
  constexpr int kRounds = 12;
  constexpr int kCount = 1200;
  const size_t span = kStride * kCount;
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      std::vector<char> pattern(span);
      FillPattern(pattern.data(), span, 11 + t);
      void *from = nullptr, *to = nullptr;
      if (hipSetDevice(0) != hipSuccess || hipMalloc(&from, span) != hipSuccess ||
          hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice) != hipSuccess ||
          hipSetDevice(1) != hipSuccess || hipMalloc(&to, span) != hipSuccess) {
        ++failures;
        return;
      }
      const HsaCopyList fragments =
          Fragments(static_cast<char*>(from), static_cast<char*>(to), kCount);
      std::vector<char> landed(span);
      for (int round = 0; round < kRounds && failures.load() == 0; ++round) {
        std::string error;
        if (hipMemset(to, 0, span) != hipSuccess || hipDeviceSynchronize() != hipSuccess ||
            HsaBatchCopy(0, 1, fragments, &error, relays) != HsaCopyStatus::kDone ||
            hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost) != hipSuccess) {
          ADD_FAILURE() << "thread " << t << " round " << round << ": " << error;
          ++failures;
          break;
        }
        for (int i = 0; i < kCount; ++i) {
          if (std::memcmp(landed.data() + i * kStride, pattern.data() + i * kStride, kFragment) !=
              0) {
            ADD_FAILURE() << "thread " << t << " round " << round << " fragment " << i;
            ++failures;
            break;
          }
        }
        if (round % 2 == 1) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      (void)hipFree(from);
      (void)hipFree(to);
    });
  }
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(failures.load(), 0);
}

// One fragment far over an op's usual entries, at an odd offset: host -> GPU 0
// -> GPU 1 -> GPU 0 -> host.  What UMBP_HBM_COPY_HSA_FORCE and the size rule's
// missing upper bound both send here (a pool-to-pool copy of a run of blocks is
// a few MiB a fragment).
TEST(HsaBatchCopy, OneLargeFragmentAcrossHostAndTwoGpus) {
  SKIP_UNLESS_READY(2)
  const size_t big = (24ULL << 20) + 12345;
  const size_t lead = 4096 + 96;
  const size_t span = lead + big + 8192;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  FillPattern(host.data(), span, 5);
  const std::vector<char> original(host.data(), host.data() + span);

  void *a = nullptr, *back = nullptr, *b = nullptr;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&b, span), hipSuccess);
  ASSERT_EQ(hipMemset(b, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(0, 0);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&a, span), hipSuccess);
  ASSERT_EQ(hipMalloc(&back, span), hipSuccess);
  ASSERT_EQ(hipMemset(a, 0, span), hipSuccess);
  ASSERT_EQ(hipMemset(back, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(1, 0);
  (void)hipGetLastError();
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  auto one = [&](const char* src, void* dst) {
    HsaCopyList step;
    step.Add(src + lead, static_cast<char*>(dst) + lead, big);
    return step;
  };
  ASSERT_EQ(HsaBatchCopy(-1, 0, one(host_gpu, a), &error), HsaCopyStatus::kDone) << error;
  ASSERT_EQ(HsaBatchCopy(0, 1, one(static_cast<char*>(a), b), &error), HsaCopyStatus::kDone)
      << error;
  ASSERT_EQ(HsaBatchCopy(1, 0, one(static_cast<char*>(b), back), &error), HsaCopyStatus::kDone)
      << error;
  std::memset(host.data(), 0, span);
  ASSERT_EQ(HsaBatchCopy(0, -1, one(static_cast<char*>(back), host_gpu), &error),
            HsaCopyStatus::kDone)
      << error;

  EXPECT_EQ(std::memcmp(host.data() + lead, original.data() + lead, big), 0);
  for (size_t i = 0; i < lead; ++i) ASSERT_EQ(host.data()[i], 0) << "before the fragment, " << i;
  for (size_t i = lead + big; i < span; ++i) ASSERT_EQ(host.data()[i], 0) << "after the fragment";
  (void)hipFree(a);
  (void)hipFree(back);
  (void)hipFree(b);
}

// The ROCr mode follows the GPU: back-to-back on gfx9, fan-out on gfx1250.  Ops are 4096
// entries on both.
TEST(HsaBatchCopy, B2bModeFollowsTheGpu) {
  SKIP_UNLESS_READY()
  hipDeviceProp_t properties{};
  ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
  const bool gfx125 = std::string(properties.gcnArchName).find("gfx125") != std::string::npos;
  EXPECT_STREQ(HsaSdmaLinearB2bValue(), gfx125 ? "0" : "1") << properties.gcnArchName;
  EXPECT_EQ(HsaBatchCopyEntriesPerOp(), size_t{4096});
}

TEST(HsaBatchCopy, UnknownDeviceIsNotTaken) {
  SKIP_UNLESS_READY()
  char byte = 0;
  HsaCopyList fragment;
  fragment.Add(&byte, &byte, 1);
  std::string error;
  EXPECT_EQ(HsaBatchCopy(-1, 9999, fragment, &error), HsaCopyStatus::kNotTaken);
  EXPECT_FALSE(error.empty());
}

// Puts UMBP_HBM_COPY_HSA back as it was.
class RestoreEnv {
 public:
  RestoreEnv() {
    const char* value = std::getenv("UMBP_HBM_COPY_HSA");
    had_ = value != nullptr;
    if (had_) saved_ = value;
  }
  ~RestoreEnv() {
    if (had_) {
      ::setenv("UMBP_HBM_COPY_HSA", saved_.c_str(), 1);
    } else {
      ::unsetenv("UMBP_HBM_COPY_HSA");
    }
  }

 private:
  bool had_ = false;
  std::string saved_;
};

// At least two fragments averaging 8 KiB, and no upper bound.
TEST(HsaBatchCopy, SizeRuleIsAFloorOfEightKiBAndNoCap) {
  EXPECT_FALSE(HsaShapeEligible(0, 0));
  EXPECT_FALSE(HsaShapeEligible(1, size_t{1} << 20));  // one fragment is hipMemcpy's case
  EXPECT_FALSE(HsaShapeEligible(6000, 6000 * 2048));   // the kernel is faster
  EXPECT_FALSE(HsaShapeEligible(2, 2 * kHsaMinMeanFragmentBytes - 2));
  EXPECT_TRUE(HsaShapeEligible(2, 2 * kHsaMinMeanFragmentBytes));
  EXPECT_TRUE(HsaShapeEligible(793, 793 * 8448));  // an indexer row of the KV pool
  EXPECT_TRUE(HsaShapeEligible(72, 72 * 786432));  // over the gather kernel's 128 KiB cap
}

// The standalone server decides by this test whether to put
// HSA_SDMA_LINEAR_B2B in the environment, and the engine decides by it whether
// to use the copy: a value that turns the copy off must not leave ROCr in
// back-to-back mode.
TEST(HsaBatchCopy, RequestedIgnoresEmptyZeroOffAndFalse) {
  RestoreEnv restore;
  const auto requested = [](const char* value) {
    if (value == nullptr) {
      ::unsetenv("UMBP_HBM_COPY_HSA");
    } else {
      ::setenv("UMBP_HBM_COPY_HSA", value, 1);
    }
    return HsaBatchCopyRequested();
  };
  if (!requested("1")) GTEST_SKIP() << "no ROCr batch copy in this build";
  EXPECT_TRUE(requested("on"));
  EXPECT_FALSE(requested(nullptr));
  EXPECT_FALSE(requested(""));
  EXPECT_FALSE(requested("0"));
  EXPECT_FALSE(requested("off"));
  EXPECT_FALSE(requested("false"));
}

TransferItem Item(const TransferRef& src, const TransferRef& dst, uint64_t offset, size_t tag,
                  size_t size = kFragment) {
  TransferItem item;
  item.src = src;
  item.src_offset = offset;
  item.dst = dst;
  item.dst_offset = offset;
  item.size = size;
  item.tag = tag;
  return item;
}

std::vector<TransferPlan> PlanFragments(HbmCopyEngine& engine, const TransferRef& src,
                                        const TransferRef& dst, int fragments) {
  std::vector<TransferItem> items;
  for (int i = 0; i < fragments; ++i) items.push_back(Item(src, dst, i * kStride, i));
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  return std::move(planned.plans);
}

void SubmitAll(HbmCopyEngine& engine, std::vector<TransferPlan> plans) {
  std::vector<TransferFailure> failures;
  if (auto handle = engine.Submit(std::move(plans))) handle->Wait(&failures);
  EXPECT_TRUE(failures.empty());
}

TEST(HbmCopyEngineHsa, SubmitTakesRegisteredPlansThroughTheBatchCopy) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * kFragments;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 3);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, kFragments));
  if (HsaBatchCopyCount() == before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  std::memset(host.data(), 0, span);
  before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, gpu_ref, host_ref, kFragments));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  ExpectFragments(host.data(), original.data(), 0, "from the device");
  (void)hipFree(device);
}

// With UMBP_HBM_COPY_HSA_RELAY_H2D (the test_hbm_copy_hsa_relay_h2d run), a host -> GPU
// plan in a registered region goes over the relays when every GPU maps the region at
// one address, and lands in full either way; GPU -> host is never relayed.
TEST(HbmCopyEngineHsa, HostToGpuPlansGoOverH2DRelays) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  if (HsaBatchH2DRelayCandidates(1, span / 2).empty()) {
    GTEST_SKIP() << "no relay for host -> GPU 1 (UMBP_HBM_COPY_HSA_RELAY_H2D)";
  }
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 10);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  int devices = 0;
  ASSERT_EQ(hipGetDeviceCount(&devices), hipSuccess);
  bool same_everywhere = true;
  void* first = nullptr;
  for (int device = 0; device < devices && same_everywhere; ++device) {
    ASSERT_EQ(hipSetDevice(device), hipSuccess);
    void* alias = nullptr;
    same_everywhere = hipHostGetDevicePointer(&alias, host.data(), 0) == hipSuccess &&
                      alias != nullptr && (first == nullptr || alias == first);
    if (first == nullptr) first = alias;
  }
  (void)hipGetLastError();

  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 1);

  uint64_t before = HsaBatchCopyCount();
  uint64_t relayed = HsaBatchRelayCount();
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, kFragments));
  if (HsaBatchCopyCount() == before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchRelayCount(), relayed + (same_everywhere ? 1 : 0))
      << "every GPU maps the host region at one address: " << same_everywhere;
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  std::memset(host.data(), 0, span);
  before = HsaBatchCopyCount();
  relayed = HsaBatchRelayCount();
  SubmitAll(engine, PlanFragments(engine, gpu_ref, host_ref, kFragments));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  EXPECT_EQ(HsaBatchRelayCount(), relayed) << "GPU -> host is not relayed";
  ExpectFragments(host.data(), original.data(), 0, "from the device");
  (void)hipFree(device);
}

TEST(HbmCopyEngineHsa, UnregisteredHostAndSingleFragmentStayOnHipMemcpy) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * 8;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 4);

  HbmCopyEngine engine;  // no region declared: the host side is plain memory
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, 8));
  engine.AddHostGatherRegion(host.data(), span);
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, 1));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "neither plan should have gone through the batch copy";

  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(std::memcmp(on_device.data() + i * kStride, host.data() + i * kStride, kFragment), 0)
        << "fragment " << i;
  }
  (void)hipFree(device);
}

// Fragments under the floor stay with the gather kernel: a copy engine batch of
// them is slower, so the batch copy is not used even when it is on.
TEST(HbmCopyEngineHsa, SmallFragmentsStayWithTheGatherKernel) {
  SKIP_UNLESS_READY()
  constexpr size_t kSmall = 2048;
  constexpr int kCount = 200;
  const size_t span = 2 * kSmall * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 9);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);
  std::vector<TransferItem> items;
  for (int i = 0; i < kCount; ++i) {
    items.push_back(Item(host_ref, gpu_ref, i * 2 * kSmall, i, kSmall));
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "2 KiB fragments are the kernel's";
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kSmall,
                  2 * kSmall);
  (void)hipFree(device);
}

// UMBP_HBM_COPY_HSA_FORCE drops the size rule: the same 2 KiB fragments, and a
// single fragment, take the batch copy; without it they do not.
TEST(HbmCopyEngineHsa, ForceTakesSmallFragmentsAndASingleOne) {
  SKIP_UNLESS_READY()
  constexpr size_t kSmall = 2048;
  constexpr int kCount = 200;
  const size_t span = 2 * kSmall * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 10);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);
  auto small_plans = [&](const TransferRef& src, const TransferRef& dst, int count) {
    std::vector<TransferItem> items;
    for (int i = 0; i < count; ++i) items.push_back(Item(src, dst, i * 2 * kSmall, i, kSmall));
    auto planned = engine.Plan(items);
    EXPECT_TRUE(planned.rejected_tags.empty());
    return std::move(planned.plans);
  };

  EXPECT_FALSE(HsaBatchCopyAnyShape());
  ::setenv("UMBP_HBM_COPY_HSA_FORCE", "1", 1);
  EXPECT_TRUE(HsaBatchCopyAnyShape());
  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(host_ref, gpu_ref, kCount));
  if (HsaBatchCopyCount() == before) {
    ::unsetenv("UMBP_HBM_COPY_HSA_FORCE");
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1) << "2 KiB fragments, forced";
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kSmall,
                  2 * kSmall);

  // A single fragment, back to the host.
  std::memset(host.data(), 0, span);
  before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(gpu_ref, host_ref, 1));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1) << "one fragment, forced";
  EXPECT_EQ(std::memcmp(host.data(), original.data(), kSmall), 0);
  EXPECT_EQ(host.data()[kSmall], 0);

  ::setenv("UMBP_HBM_COPY_HSA_FORCE", "0", 1);
  EXPECT_FALSE(HsaBatchCopyAnyShape());
  ::unsetenv("UMBP_HBM_COPY_HSA_FORCE");
  before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(host_ref, gpu_ref, kCount));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "without the switch they are the kernel's again";
  (void)hipFree(device);
}

// Over the gather kernel's 128 KiB cap the copy engine is the better way, in both
// directions: one batch, where hipMemcpy would be one call each.
TEST(HbmCopyEngineHsa, FragmentsAboveTheGatherCapTakeTheBatchCopy) {
  SKIP_UNLESS_READY()
  constexpr size_t kLarge = size_t{256} << 10;
  constexpr int kCount = 8;
  const size_t span = 2 * kLarge * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 10);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  std::vector<TransferItem> up, down;
  for (int i = 0; i < kCount; ++i) {
    up.push_back(Item(host_ref, gpu_ref, i * 2 * kLarge, i, kLarge));
    down.push_back(Item(gpu_ref, host_ref, i * 2 * kLarge, i, kLarge));
  }
  auto planned = engine.Plan(up);
  EXPECT_TRUE(planned.rejected_tags.empty());
  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  if (HsaBatchCopyCount() == before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kLarge,
                  2 * kLarge);

  std::memset(host.data(), 0, span);
  planned = engine.Plan(down);
  EXPECT_TRUE(planned.rejected_tags.empty());
  before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  ExpectFragments(host.data(), original.data(), 0, "from the device", kCount, kLarge, 2 * kLarge);
  (void)hipFree(device);
}

// A Submit has one plan for each pair of buffers it touches, a load from several
// pool regions for one.  The plans of one (source, destination) pair of devices
// are one batch, so the counter moves once for all of them.  4400 fragments are
// more than the 4096 an op carries.
TEST(HbmCopyEngineHsa, PlansOfOnePairShareOneBatchCopy) {
  SKIP_UNLESS_READY()
  constexpr int kPlans = 4;
  constexpr int kPerPlan = 1100;
  const size_t span = kStride * kPerPlan;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 5);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  void* device[kPlans] = {};
  std::vector<TransferItem> items;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  for (int plan = 0; plan < kPlans; ++plan) {
    ASSERT_EQ(hipMalloc(&device[plan], span), hipSuccess);
    ASSERT_EQ(hipMemset(device[plan], 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
    const auto gpu_ref =
        TransferRef::HostBytes(device[plan], span, mori::io::MemoryLocationType::GPU, 0);
    for (int i = 0; i < kPerPlan; ++i) {
      items.push_back(Item(host_ref, gpu_ref, i * kStride, plan * kPerPlan + i));
    }
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), static_cast<size_t>(kPlans));

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> on_device(span);
  for (int plan = 0; plan < kPlans; ++plan) {
    if (batches != 0) {
      ASSERT_EQ(hipMemcpy(on_device.data(), device[plan], span, hipMemcpyDeviceToHost), hipSuccess);
      ExpectFragments(on_device.data(), original.data(), 0, "to the device", kPerPlan);
    }
    (void)hipFree(device[plan]);
  }
  if (batches == 0) GTEST_SKIP() << "host region not registered on this device";
  EXPECT_EQ(batches, 1u) << "the plans of one pair of devices should go out as one batch";
}

// Plans of different pairs stay apart: host to GPU and GPU to host are two
// batches, each with its own data.
TEST(HbmCopyEngineHsa, PlansOfDifferentPairsAreSeparateBatches) {
  SKIP_UNLESS_READY()
  constexpr int kPerPlan = 300;
  const size_t span = kStride * kPerPlan;
  HostBuffer up(span), down(span);
  ASSERT_NE(up.data(), nullptr);
  ASSERT_NE(down.data(), nullptr);
  FillPattern(up.data(), span, 6);
  const std::vector<char> uploaded(up.data(), up.data() + span);
  std::vector<char> downloaded(span);
  FillPattern(downloaded.data(), span, 7);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(up.data(), span);
  engine.AddHostGatherRegion(down.data(), span);
  void *to_device = nullptr, *from_device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&to_device, span), hipSuccess);
  ASSERT_EQ(hipMemset(to_device, 0, span), hipSuccess);
  ASSERT_EQ(hipMalloc(&from_device, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from_device, downloaded.data(), span, hipMemcpyHostToDevice), hipSuccess);

  const auto up_ref = TransferRef::HostBytes(up.data(), span);
  const auto down_ref = TransferRef::HostBytes(down.data(), span);
  const auto to_ref = TransferRef::HostBytes(to_device, span, mori::io::MemoryLocationType::GPU, 0);
  const auto from_ref =
      TransferRef::HostBytes(from_device, span, mori::io::MemoryLocationType::GPU, 0);
  std::vector<TransferItem> items;
  for (int i = 0; i < kPerPlan; ++i) {
    items.push_back(Item(up_ref, to_ref, i * kStride, i));
    items.push_back(Item(from_ref, down_ref, i * kStride, kPerPlan + i));
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), 2u);

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> on_device(span);
  if (batches != 0) {
    ASSERT_EQ(hipMemcpy(on_device.data(), to_device, span, hipMemcpyDeviceToHost), hipSuccess);
    ExpectFragments(on_device.data(), uploaded.data(), 0, "to the device", kPerPlan);
    ExpectFragments(down.data(), downloaded.data(), 0, "from the device", kPerPlan);
  }
  (void)hipFree(to_device);
  (void)hipFree(from_device);
  if (batches == 0) GTEST_SKIP() << "host regions not registered on this device";
  EXPECT_EQ(batches, 2u) << "host to GPU and GPU to host are two pairs of devices";
}

// The same between two GPUs: two plans, one batch.
TEST(HbmCopyEngineHsa, GpuToGpuPlansShareOneBatchCopy) {
  SKIP_UNLESS_READY(2)
  constexpr int kPlans = 2;
  constexpr int kPerPlan = 300;
  const size_t span = kStride * kPerPlan;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 8);

  void *from[kPlans] = {}, *to[kPlans] = {};
  std::vector<TransferItem> items;
  for (int plan = 0; plan < kPlans; ++plan) {
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ASSERT_EQ(hipMalloc(&from[plan], span), hipSuccess);
    ASSERT_EQ(hipMemcpy(from[plan], pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipSetDevice(1), hipSuccess);
    ASSERT_EQ(hipMalloc(&to[plan], span), hipSuccess);
    ASSERT_EQ(hipMemset(to[plan], 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
    const auto src_ref =
        TransferRef::HostBytes(from[plan], span, mori::io::MemoryLocationType::GPU, 0);
    const auto dst_ref =
        TransferRef::HostBytes(to[plan], span, mori::io::MemoryLocationType::GPU, 1);
    for (int i = 0; i < kPerPlan; ++i) {
      items.push_back(Item(src_ref, dst_ref, i * kStride, plan * kPerPlan + i));
    }
  }
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  HbmCopyEngine engine;
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), static_cast<size_t>(kPlans));
  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> landed(span);
  for (int plan = 0; plan < kPlans; ++plan) {
    if (batches != 0) {
      ASSERT_EQ(hipMemcpy(landed.data(), to[plan], span, hipMemcpyDeviceToHost), hipSuccess);
      ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu", kPerPlan);
    }
    (void)hipFree(from[plan]);
    (void)hipFree(to[plan]);
  }
  if (batches == 0) GTEST_SKIP() << "no peer access between GPU 0 and GPU 1";
  EXPECT_EQ(batches, 1u) << "the plans of one pair of GPUs should go out as one batch";
}

}  // namespace
}  // namespace mori::umbp

int main(int argc, char** argv) {
  ::setenv("UMBP_HBM_COPY_HSA", "1", 1);
  ::setenv("HSA_SDMA_LINEAR_B2B", mori::umbp::HsaSdmaLinearB2bValue(), 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
