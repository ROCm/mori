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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// The SSD-file-to-GPU implementation of TransferEngine, over AMD hipFile (GDS).
//
// GdsEngine reads file ranges into GPU buffers. PosixEngine handles direct file transfers with
// host memory.
// The fd handle is registered once per fd and shared by every range on that
// segment (a segment file holds many keys): RegisterFile ref-counts, Deregister
// releases at zero.  hipFileHandle_t is kept as an opaque void* so this header
// carries no hipfile dependency; only the .cpp includes <hipfile.h>.
//
// ACKNOWLEDGEMENT.  This engine is built on hipFile, AMD's GPU-direct storage
// library (https://github.com/ROCm/hipFile; MIT License, Copyright (c) Advanced
// Micro Devices, Inc.).  Everything that moves bytes from the drive to the GPU
// is hipFile's: file and buffer registration, the O_DIRECT peer-to-peer DMA
// fastpath and its compat fallback.  This engine only decides which ranges to
// read and where they land.  Our thanks to the hipFile authors and
// contributors (https://github.com/ROCm/hipFile/graphs/contributors).
class GdsEngine final : public TransferEngine {
 public:
  // Check availability before adding this engine because libhipfile loads at runtime.
  static bool Available();

  GdsEngine() = default;
  ~GdsEngine() override;

  const char* Name() const override { return "GdsEngine"; }

  // Not a memory engine: an invalid ref tells the composite's memory fan-out to
  // skip it.
  TransferRef RegisterMemory(void*, size_t, mori::io::MemoryLocationType, int) override {
    return TransferRef{};
  }

  // Register an O_DIRECT fd as a hipFile handle (once per fd, ref-counted) and
  // return a File ref carrying it.  Invalid ref if registration fails.
  TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) override;
  void Deregister(const TransferRef& ref) override;

  // A file source into a device destination — the read path — and nothing else.
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override;

  // One plan per (file range -> device buffer).  Grouping/coalescing is left
  // out deliberately: hipFileRead already moves a contiguous range in one DMA,
  // and a batch's ranges land in disjoint GPU buffers.
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items = 0) const override;

  // Performs the reads inline with hipFileRead; the returned handle is already
  // settled (same contract as the copy engines).
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override;

 private:
  struct HandleEntry {
    void* handle = nullptr;  // hipFileHandle_t
    int refcount = 0;
  };

  mutable std::mutex handles_mutex_;
  std::unordered_map<int, HandleEntry> handles_;
};

}  // namespace mori::umbp
