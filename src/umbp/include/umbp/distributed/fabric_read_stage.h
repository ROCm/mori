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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// The reader's side of an owner push for objects the reader scatters into many
// small places (a KV block is 360 pieces of 13.8 KB).
//
// Naming every piece to the owner costs it about 1.25 us a piece, so one owner
// GPU moves 9 GB/s of such blocks and 60 GB/s of whole objects. With a stage
// the owner pushes whole objects into a window of exportable HBM on the
// reader's own GPU, and that GPU scatters them with the copy it already uses
// inside the node. The owner needs no change: to it the request is an owner
// push with one range an object.
//
// One buffer a GPU, cut into equal windows. A window belongs to one push at a
// time: from before the request is sent until the scatter out of it has ended.
// Whoever cannot prove that end never gives the window back (see Lease).
class FabricReadStage {
 public:
  struct Options {
    uint64_t bytes_per_device = 0;
    uint32_t windows = 4;
    // How many of the owner's GPUs push for one GPU of this node; see Lane.
    uint32_t pushers = 1;
  };

  // One GPU's buffer as the pool client allocated and registered it.
  struct DeviceBuffer {
    int device = -1;
    void* base = nullptr;
    TransferRef ref;
  };

  struct Window {
    size_t index = 0;
    char* base = nullptr;
    uint64_t offset = 0;  // of `base` in the device's buffer
    uint64_t bytes = 0;
    // The buffer's descriptor as the owner gets it.
    const std::string* wire_desc = nullptr;
  };

  // A window on loan. The destructor gives it back only when nothing can be
  // writing or reading it: between BeginCopy() and EndCopy() a copy may be in
  // flight, and a lease that ends there, by an exception or otherwise, retires
  // its window for the life of the process.
  class Lease {
   public:
    Lease() = default;
    Lease(Lease&& other) noexcept { *this = std::move(other); }
    Lease& operator=(Lease&& other) noexcept {
      if (this != &other) {
        Finish();
        stage_ = other.stage_;
        device_ = other.device_;
        window_ = other.window_;
        copying_ = other.copying_;
        other.stage_ = nullptr;
      }
      return *this;
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { Finish(); }

    explicit operator bool() const { return stage_ != nullptr; }
    const Window& window() const { return window_; }
    void BeginCopy() { copying_ = true; }
    void EndCopy() { copying_ = false; }

   private:
    friend class FabricReadStage;
    void Finish();
    FabricReadStage* stage_ = nullptr;
    size_t device_ = 0;
    Window window_;
    bool copying_ = false;
  };

  // `buffers`: one entry a GPU, each `bytes_per_device` long and exportable.
  // `gpu_count`: this node's GPUs, for the lanes.
  FabricReadStage(const Options& options, std::vector<DeviceBuffer> buffers, int gpu_count);

  bool Serves(int device) const { return IndexOf(device) < devices_.size(); }
  const TransferRef& Ref(int device) const { return devices_[IndexOf(device)]->buffer.ref; }
  uint64_t WindowBytes() const { return window_bytes_; }

  // A free window of `device`, in the order the callers asked. Blocks while
  // all are out. An empty lease: none is left (retired) or the stage is closed.
  //
  // A caller may hold one window while it waits for the next only if another
  // thread is bringing the held one to its end: then every window out comes
  // back without waiting for another window, and nobody waits in a circle.
  Lease Acquire(int device);

  // No window is handed out any more; whoever waits gets an empty lease.
  void Close();
  // The buffers nothing can still be using, for the caller to free. The others
  // (a window retired or still out) must stay mapped until the process ends.
  std::vector<DeviceBuffer> TakeIdleBuffers();
  // Whether a caller still holds a window.
  bool AnyOut() const;

  struct Stats {
    uint64_t pushes = 0;      // requests sent to an owner
    uint64_t objects = 0;     // objects scattered
    uint64_t pieces = 0;      // places they were scattered to
    uint64_t bytes = 0;       // scattered bytes
    uint64_t wait_us = 0;     // callers' time waiting for a window
    uint64_t push_us = 0;     // from sending a request to its reply
    uint64_t scatter_us = 0;  // from starting a scatter to its end
    uint64_t retired = 0;     // windows lost to a copy whose end is unknown
  };
  Stats GetStats() const;
  void NotePush(std::chrono::steady_clock::duration took);
  void NoteScatter(uint64_t objects, uint64_t pieces, uint64_t bytes,
                   std::chrono::steady_clock::duration took);
  // One line at most every 30 s, from whichever call comes next.
  void LogNowAndThen();

  // The descriptor an owner gets for `ref`: the buffer under an id of its own
  // and with `lane` as its GPU ordinal.
  //
  // The id: an owner keeps its mapping of a reader's buffer under (engine key,
  // memory id). Both start over when this process restarts, and an owner that
  // did not would push into the memory of the process before. A random id a
  // process cannot meet that.
  //
  // The lane: an owner with several GPUs for host memory picks one by the
  // destination's ordinal modulo their number (UMBP_FABRIC_HOST_DEVICES) and
  // uses the ordinal for nothing else. Ordinals past this node's own spread one
  // GPU's windows over more of them.
  static std::string WireDescriptor(const TransferRef& ref, uint32_t id, int lane);

 private:
  enum class State : uint8_t { kIdle, kOut, kRetired };
  struct Device {
    DeviceBuffer buffer;
    std::vector<std::string> lane_descs;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::vector<State> windows;
    std::vector<uint32_t> lane_out;  // windows out, by lane
    size_t live = 0;                 // windows not retired
    uint64_t next_ticket = 0;        // FIFO
    uint64_t serving = 0;
  };

  size_t IndexOf(int device) const;
  void Return(size_t device, size_t window, bool retire);

  Options options_;
  uint64_t window_bytes_ = 0;
  std::vector<std::unique_ptr<Device>> devices_;
  std::atomic<bool> closed_{false};

  std::atomic<uint64_t> pushes_{0}, objects_{0}, pieces_{0}, bytes_{0};
  std::atomic<uint64_t> wait_us_{0}, push_us_{0}, scatter_us_{0}, retired_{0};
  std::mutex log_mutex_;
  std::chrono::steady_clock::time_point last_log_ = std::chrono::steady_clock::now();
  Stats logged_;
};

}  // namespace mori::umbp
