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

// Whether a GPU kernel can ring an SDMA queue's doorbell. Header-only, so it is
// unit-tested on the host (tests/cpp/application/test_sdma_doorbell.cpp).

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace anvil {

// GC 9.4.3, 9.4.4 and 9.5.0 (gfx942, gfx950) use the aqua_vanjaram doorbell layout,
// where a doorbell written by a kernel rings the engine that owns its 32 B block.
inline bool HasShaderDoorbellBlockRouting(uint64_t gfxTargetVersion) {
  const uint64_t major = gfxTargetVersion / 10000 % 100, minor = gfxTargetVersion / 100 % 100;
  return major == 9 && (minor == 4 || minor == 5);
}

// On that layout engine g's doorbells start at byte 0x800 + 0x50 * g of the doorbell
// page (AMDGPU_DOORBELL_LAYOUT1_sDMA_ENGINE_START, 10 indices per engine), so an odd
// engine starts 16 B into a block of the previous engine. amdkfd places the queues of
// odd engines from the next block on since ee1379e6d7da; older drivers give the first
// four queues (qid 0-3) the shared block, and a kernel's write to them rings the
// previous engine. A host write is not affected.
constexpr uint32_t kSdmaDoorbellFirst = 0x800;
constexpr uint32_t kSdmaDoorbellStride = 0x50;
constexpr uint32_t kSdmaDoorbellEngines = 16;

// The engine whose doorbell range holds this doorbell on that layout, or -1 if the page
// offset is outside every range. The offset is the same on the mirror page (+0x1000).
inline int SdmaDoorbellEngine(uintptr_t doorbell) {
  const uint32_t off = static_cast<uint32_t>(doorbell & 0xfff);
  if (off < kSdmaDoorbellFirst ||
      off >= kSdmaDoorbellFirst + kSdmaDoorbellStride * kSdmaDoorbellEngines) {
    return -1;
  }
  return static_cast<int>((off - kSdmaDoorbellFirst) / kSdmaDoorbellStride);
}

// Whether a kernel can ring this doorbell of a queue on `engineId`. Fails closed: a
// doorbell outside the layout, or in the range of an engine of the other parity (KFD
// offsets partitions by an even number of engines), is not trusted.
inline bool KernelCanRingSdmaDoorbell(uintptr_t doorbell, uint32_t engineId) {
  const int engine = SdmaDoorbellEngine(doorbell);
  if (engine < 0 || static_cast<uint32_t>(engine % 2) != engineId % 2) return false;
  const uint32_t off = static_cast<uint32_t>(doorbell & 0xfff);
  return (off - kSdmaDoorbellFirst) % kSdmaDoorbellStride >= (off & 31);
}

enum class DoorbellVerdict {
  kKernelCanRing,
  kKernelCannotRing,
  kUnknownLayout,  // outside the layout, or an engine of the other parity
};

inline DoorbellVerdict ClassifySdmaDoorbell(uintptr_t doorbell, uint32_t engineId) {
  const int engine = SdmaDoorbellEngine(doorbell);
  if (engine < 0 || static_cast<uint32_t>(engine % 2) != engineId % 2) {
    return DoorbellVerdict::kUnknownLayout;
  }
  return KernelCanRingSdmaDoorbell(doorbell, engineId) ? DoorbellVerdict::kKernelCanRing
                                                       : DoorbellVerdict::kKernelCannotRing;
}

enum class TakeOutcome {
  kTaken,          // a queue a kernel can ring
  kRejected,       // a queue a kernel cannot ring, and `park` is off
  kNoSlot,         // the engine has no slot left
  kUnknownLayout,  // do not trust any queue of this engine
};

// Asks `create` (null when the engine has no slot) for queues on `engineId` until one
// has a doorbell a kernel can ring. With `park` the ones that fail go to `parked`, which
// the caller keeps until the link has all its channels: a destroyed queue hands its slot
// straight back, and the next create would land on it again. Without `park`, or on a
// layout the rule does not know, the first bad queue is destroyed and null returned.
// `Queue` needs doorbellAddress(). Host-testable: no hsakmt here.
template <typename Queue, typename Create>
std::unique_ptr<Queue> TakeKernelRingableQueue(Create&& create, uint32_t engineId, bool park,
                                               std::vector<std::unique_ptr<Queue>>& parked,
                                               TakeOutcome* outcome) {
  for (;;) {
    std::unique_ptr<Queue> q = create();
    if (!q) {
      *outcome = TakeOutcome::kNoSlot;
      return nullptr;
    }
    switch (ClassifySdmaDoorbell(q->doorbellAddress(), engineId)) {
      case DoorbellVerdict::kKernelCanRing:
        *outcome = TakeOutcome::kTaken;
        return q;
      case DoorbellVerdict::kUnknownLayout:
        *outcome = TakeOutcome::kUnknownLayout;
        return nullptr;
      case DoorbellVerdict::kKernelCannotRing:
        if (!park) {
          *outcome = TakeOutcome::kRejected;
          return nullptr;
        }
        parked.push_back(std::move(q));
    }
  }
}

}  // namespace anvil
