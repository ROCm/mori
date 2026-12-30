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

#include <array>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/utils/sim_links.hpp"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/transfer/transfer_engine.h"
#include "umbp/local/host_mem_allocator.h"

namespace mori::umbp {

// Same ownership/freeing contract as HostMemAllocator, without payload pages.
HostBufferHandle AllocateSimMemory(size_t size);

// Address identities only. PROT_NONE makes accidental payload access fail.
class SimPageMemorySource final : public PageMemorySource {
 public:
  SimPageMemorySource(mori::io::MemoryLocationType loc, int device) : loc_(loc), device_(device) {}
  ~SimPageMemorySource() override { Release(); }
  bool Allocate(const std::vector<uint64_t>& sizes, std::vector<Buffer>* out) override;
  void Release() override;
  mori::io::MemoryLocationType LocationType() const override { return loc_; }
  int Device() const override { return device_; }
  const char* Name() const override { return "SimPageMemorySource"; }

 private:
  mori::io::MemoryLocationType loc_;
  int device_;
  std::vector<Buffer> buffers_;
};

// The GPUs that the clients of a simulated standalone server copy with. An ordinal means nothing
// outside the client's process, so each GPU gets a number of its own here.
class SimClientGpus {
 public:
  static constexpr int kFirst = 1 << 16;  // above the ordinals of this process
  static int Add(const std::string& name, uint64_t place);
  static uint64_t PlaceOf(int gpu);  // 0: not placed, or not one of these
};

// Local copies finish in Submit; remote direct copies finish in Wait, like mori-io.
class SimTransferEngine final : public TransferEngine, public PeerDirectory {
 public:
  explicit SimTransferEngine(const std::string& profile_path, std::string node_id = "",
                             uint64_t bounce_bytes = 0);
  const char* Name() const override { return "SimTransferEngine"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override;
  TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) override;
  void Deregister(const TransferRef& ref) override;
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;
  // Virtual SSD payload I/O; metadata work remains in the existing SSD controllers.
  bool SimulateStorage(bool read, uint64_t bytes, size_t operations = 1, bool staged = true);
  void AddHostGatherRegion(void* base, size_t size);
  void ClearHostGatherRegions();

  std::vector<uint8_t> PackedLocalEngineDesc() const override;
  bool EnsureRemoteEngine(const std::string& node_id, const std::string& packed) override;
  bool HasRemoteEngine(const std::string& node_id) const override;
  void ForgetRemote(const std::string& node_id) override;
  void CacheRemoteBuffers(const std::string& node_id,
                          const std::vector<BufferMemoryDescBytes>& descs) override;
  bool HasRemoteBuffers(const std::string& node_id) const override;
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string& node_id,
                                                uint32_t backend_id) const override;

 private:
  using Clock = std::chrono::steady_clock;
  struct Path {
    size_t channel;
    // Scalars in old profiles become one-element curves; index = threads - 1.
    std::vector<double> latency_ns;
    std::vector<double> bandwidth;
    std::vector<double> copy_latency_ns;
    double capacity;
    double registration_latency_ns;
    double log_size_latency_ns;
    double batch_log_size_latency_ns;
    double size_knee_bytes;
    double large_size_ns_per_byte;
    bool serialize_latency;
    bool interleave_copies;
    bool per_gpu = false;  // only copies between host and GPU use the channel: a queue per GPU
  };
  // A copy on links that other processes use too: its end can move until it is over.
  struct Shared {
    uint64_t id;
    Clock::time_point end;
  };
  struct Reservation {
    Clock::time_point finish;
    Clock::time_point local_finish;
    std::vector<Shared> shared;  // of the local part
  };
  std::optional<Reservation> Reserve(const std::vector<TransferPlan>& plans,
                                     Clock::time_point submitted);
  static constexpr size_t kModelCount = 16;
  struct Cost {
    long double bytes = 0;
    size_t copies = 0;
  };
  // By path and, for a copy between host and GPU, the GPU; else -1.
  using Costs = std::map<std::pair<size_t, int>, Cost>;
  std::optional<Reservation> ReserveCosts(const Costs& costs, Clock::time_point submitted,
                                          bool serial_cpu = false);
  using Queue = std::pair<size_t, int>;  // channel; GPU, or -1 when the channel is one queue
  static Queue QueueOf(const Path& path, int gpu) {
    return {path.channel, path.per_gpu ? gpu : -1};
  }
  // A copy between host and `gpu` that has its queue from start to end; adds it to `shared` when
  // the links are shared.
  void Share(size_t path, int gpu, long double bytes, const Clock::time_point& queue,
             Clock::time_point start, Clock::time_point end, std::vector<Shared>* shared);
  // Until the local part is over; what the shared links add moves both times.
  void WaitLocal(Reservation* reservation);
  // Bytes per second that the links leave of `bandwidth` for a copy between host and `gpu`.
  double LinkBandwidth(size_t path, int gpu, double bandwidth);
  void AdvanceGds(Clock::time_point now);  // mutex_ held; work is full-bandwidth nanoseconds.
  bool WaitGds(long double service_ns);
  bool SimulateGds(const std::vector<TransferPlan>& plans, long double bytes, size_t copies,
                   Clock::time_point submitted);
  // Six transfer paths, staging read/write, host-device gather and file paths.
  std::array<std::optional<Path>, kModelCount> paths_;
  std::mutex file_mutex_;
  std::unordered_map<int, size_t> file_refs_;
  std::mutex mutex_;
  std::map<Queue, Clock::time_point> available_;
  std::shared_ptr<SimLinks> links_;  // null without MORI_SIM_LINK_LIB
  std::atomic<bool> warned_miss_{false};
  struct GdsWork {
    long double remaining_ns;
    bool done = false;
  };
  std::vector<GdsWork*> gds_work_;
  Clock::time_point gds_updated_{};
  std::mutex gather_mutex_;
  std::vector<std::pair<uintptr_t, size_t>> gather_regions_;
  std::string engine_key_;
  std::atomic<uint32_t> next_memory_id_{1};
  struct RemoteNode {
    std::string engine_key;
    std::array<std::vector<TransferRef>, kMaxBackendsPerPeer> buffers;
  };
  mutable std::mutex remotes_mutex_;
  std::unordered_map<std::string, RemoteNode> remotes_;
  SimPageMemorySource bounce_memory_{mori::io::MemoryLocationType::CPU, -1};
  TransferRef bounce_ref_;
  std::mutex bounce_mutex_;
};

}  // namespace mori::umbp
