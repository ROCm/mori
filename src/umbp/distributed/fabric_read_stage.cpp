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
#include "umbp/distributed/fabric_read_stage.h"

#include <algorithm>
#include <msgpack.hpp>
#include <random>
#include <utility>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {
namespace {

// Windows start on a page, so every object in one starts aligned too.
constexpr uint64_t kWindowAlignment = 4096;
constexpr auto kLogEvery = std::chrono::seconds(30);

uint64_t Micros(std::chrono::steady_clock::duration took) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(took).count());
}

}  // namespace

std::string FabricReadStage::WireDescriptor(const TransferRef& ref, uint32_t id, int lane) {
  mori::io::MemoryDesc desc = ref.mem;
  desc.id = id;
  desc.deviceId = lane;
  msgpack::sbuffer buffer;
  msgpack::pack(buffer, desc);
  return std::string(buffer.data(), buffer.size());
}

FabricReadStage::FabricReadStage(const Options& options, std::vector<DeviceBuffer> buffers,
                                 int gpu_count)
    : options_(options) {
  options_.windows = std::clamp<uint32_t>(options_.windows, 1, 256);
  options_.pushers = std::clamp<uint32_t>(options_.pushers, 1, options_.windows);
  window_bytes_ =
      options_.bytes_per_device / options_.windows / kWindowAlignment * kWindowAlignment;
  std::random_device random;
  for (DeviceBuffer& buffer : buffers) {
    auto device = std::make_unique<Device>();
    // The upper half: a process's own ids count up from 0.
    const uint32_t id = 0x80000000u | static_cast<uint32_t>(random());
    for (uint32_t lane = 0; lane < options_.pushers; ++lane) {
      device->lane_descs.push_back(WireDescriptor(
          buffer.ref, id, buffer.device + static_cast<int>(lane) * std::max(gpu_count, 1)));
    }
    device->buffer = std::move(buffer);
    device->windows.assign(options_.windows, State::kIdle);
    device->lane_out.assign(options_.pushers, 0);
    device->live = options_.windows;
    devices_.push_back(std::move(device));
  }
}

size_t FabricReadStage::IndexOf(int device) const {
  size_t i = 0;
  while (i < devices_.size() && devices_[i]->buffer.device != device) ++i;
  return i;
}

FabricReadStage::Lease FabricReadStage::Acquire(int device) {
  Lease lease;
  const size_t index = IndexOf(device);
  if (index == devices_.size() || window_bytes_ == 0) return lease;
  Device& d = *devices_[index];
  const auto asked = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(d.mutex);
  const uint64_t ticket = d.next_ticket++;
  size_t found = d.windows.size();
  d.changed.wait(lock, [&] {
    if (d.serving != ticket) return false;
    if (closed_.load(std::memory_order_relaxed) || d.live == 0) return true;
    // The idle window whose lane has the fewest out: the owner's GPUs share.
    for (size_t w = 0; w < d.windows.size(); ++w) {
      if (d.windows[w] != State::kIdle) continue;
      if (found == d.windows.size() ||
          d.lane_out[w % options_.pushers] < d.lane_out[found % options_.pushers])
        found = w;
    }
    return found != d.windows.size();
  });
  ++d.serving;
  if (found != d.windows.size()) {
    d.windows[found] = State::kOut;
    ++d.lane_out[found % options_.pushers];
    lease.stage_ = this;
    lease.device_ = index;
    lease.window_.index = found;
    lease.window_.offset = found * window_bytes_;
    lease.window_.base = static_cast<char*>(d.buffer.base) + lease.window_.offset;
    lease.window_.bytes = window_bytes_;
    lease.window_.wire_desc = &d.lane_descs[found % options_.pushers];
  }
  lock.unlock();
  d.changed.notify_all();
  wait_us_.fetch_add(Micros(std::chrono::steady_clock::now() - asked), std::memory_order_relaxed);
  return lease;
}

void FabricReadStage::Lease::Finish() {
  if (stage_ == nullptr) return;
  stage_->Return(device_, window_.index, copying_);
  stage_ = nullptr;
}

void FabricReadStage::Return(size_t device, size_t window, bool retire) {
  Device& d = *devices_[device];
  size_t live = 0;
  {
    std::lock_guard<std::mutex> lock(d.mutex);
    d.windows[window] = retire ? State::kRetired : State::kIdle;
    --d.lane_out[window % options_.pushers];
    if (retire) --d.live;
    live = d.live;
  }
  d.changed.notify_all();
  if (!retire) return;
  retired_.fetch_add(1, std::memory_order_relaxed);
  MORI_UMBP_ERROR(
      "[FabricReadStage] window {} of GPU {} is never used again: a copy that touches it has no "
      "known end ({} of {} windows left)",
      window, d.buffer.device, live, d.windows.size());
}

void FabricReadStage::Close() {
  closed_.store(true, std::memory_order_relaxed);
  for (auto& device : devices_) {
    // Under the lock, or a caller between its test and its wait misses it.
    {
      std::lock_guard<std::mutex> lock(device->mutex);
    }
    device->changed.notify_all();
  }
}

std::vector<FabricReadStage::DeviceBuffer> FabricReadStage::TakeIdleBuffers() {
  std::vector<DeviceBuffer> idle;
  for (auto& device : devices_) {
    std::lock_guard<std::mutex> lock(device->mutex);
    if (device->buffer.base == nullptr) continue;
    const bool unused = std::all_of(device->windows.begin(), device->windows.end(),
                                    [](State state) { return state == State::kIdle; });
    if (!unused) {
      MORI_UMBP_WARN(
          "[FabricReadStage] GPU {}: the buffer stays until this process ends, a window "
          "is retired or in use",
          device->buffer.device);
      continue;
    }
    idle.push_back(device->buffer);
    device->buffer.base = nullptr;
  }
  return idle;
}

bool FabricReadStage::AnyOut() const {
  for (const auto& device : devices_) {
    std::lock_guard<std::mutex> lock(device->mutex);
    for (State state : device->windows)
      if (state == State::kOut) return true;
  }
  return false;
}

FabricReadStage::Stats FabricReadStage::GetStats() const {
  Stats s;
  s.pushes = pushes_.load(std::memory_order_relaxed);
  s.objects = objects_.load(std::memory_order_relaxed);
  s.pieces = pieces_.load(std::memory_order_relaxed);
  s.bytes = bytes_.load(std::memory_order_relaxed);
  s.wait_us = wait_us_.load(std::memory_order_relaxed);
  s.push_us = push_us_.load(std::memory_order_relaxed);
  s.scatter_us = scatter_us_.load(std::memory_order_relaxed);
  s.retired = retired_.load(std::memory_order_relaxed);
  return s;
}

void FabricReadStage::NotePush(std::chrono::steady_clock::duration took) {
  pushes_.fetch_add(1, std::memory_order_relaxed);
  push_us_.fetch_add(Micros(took), std::memory_order_relaxed);
}

void FabricReadStage::NoteScatter(uint64_t objects, uint64_t pieces, uint64_t bytes,
                                  std::chrono::steady_clock::duration took) {
  objects_.fetch_add(objects, std::memory_order_relaxed);
  pieces_.fetch_add(pieces, std::memory_order_relaxed);
  bytes_.fetch_add(bytes, std::memory_order_relaxed);
  scatter_us_.fetch_add(Micros(took), std::memory_order_relaxed);
}

void FabricReadStage::LogNowAndThen() {
  std::unique_lock<std::mutex> lock(log_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) return;
  const auto now = std::chrono::steady_clock::now();
  if (now - last_log_ < kLogEvery) return;
  const double seconds = std::chrono::duration<double>(now - last_log_).count();
  const Stats s = GetStats();
  const double bytes = static_cast<double>(s.bytes - logged_.bytes);
  MORI_UMBP_INFO(
      "[FabricReadStage] {:.0f}s: {} objects, {:.2f} GiB ({:.2f} GiB/s) in {} pushes; s in calls: "
      "push {:.3f} ({:.1f} GB/s each), scatter {:.3f} ({:.1f} GB/s each), waiting for a window "
      "{:.3f}; windows retired so far {}",
      seconds, s.objects - logged_.objects, bytes / (1ULL << 30), bytes / (1ULL << 30) / seconds,
      s.pushes - logged_.pushes, (s.push_us - logged_.push_us) / 1e6,
      s.push_us > logged_.push_us ? bytes / 1e3 / (s.push_us - logged_.push_us) : 0.0,
      (s.scatter_us - logged_.scatter_us) / 1e6,
      s.scatter_us > logged_.scatter_us ? bytes / 1e3 / (s.scatter_us - logged_.scatter_us) : 0.0,
      (s.wait_us - logged_.wait_us) / 1e6, s.retired);
  last_log_ = now;
  logged_ = s;
}

}  // namespace mori::umbp
