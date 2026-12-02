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
#include <gtest/gtest.h>

#include <cstdint>

#include "mori/application/transport/sdma/sdma_doorbell.hpp"

using anvil::HasShaderDoorbellBlockRouting;
using anvil::KernelCanRingSdmaDoorbell;
using anvil::SdmaDoorbellEngine;

namespace {

constexpr uintptr_t kPage = 0x7fffe8202000;  // a doorbell page as hsaKmt maps it
constexpr uintptr_t kMirror = 0x1000;        // KFD_QUEUE_DOORBELL_MIRROR_OFFSET in bytes

// Engine g's first doorbell index in the aqua_vanjaram layout: 0x100 + 10 * g.
uint32_t RangeStart(int g) { return 0x800 + 0x50 * g; }

// Doorbell of queue `qid` on engine g, as amdkfd places it: base + (qid & 1) * mirror
// + (qid >> 1) indices; with ee1379e6d7da the base is aligned up to 4 indices.
uintptr_t Doorbell(int g, int qid, bool fixedDriver) {
  uint32_t base = RangeStart(g);
  if (fixedDriver) base = (base + 31) & ~31u;
  return kPage + (qid & 1) * kMirror + base + 8 * (qid >> 1);
}

}  // namespace

TEST(SdmaDoorbell, GfxTargets) {
  EXPECT_TRUE(HasShaderDoorbellBlockRouting(90402));    // gfx942
  EXPECT_TRUE(HasShaderDoorbellBlockRouting(90500));    // gfx950
  EXPECT_FALSE(HasShaderDoorbellBlockRouting(90010));   // gfx90a
  EXPECT_FALSE(HasShaderDoorbellBlockRouting(120500));  // gfx1250
  EXPECT_FALSE(HasShaderDoorbellBlockRouting(110000));  // gfx1100
}

TEST(SdmaDoorbell, DriverWithoutFix) {
  for (int g = 0; g < 16; ++g) {
    for (int qid = 0; qid < 8; ++qid) {
      // Odd engines lose qid 0-3, whose block starts in the previous engine's range.
      const bool expected = g % 2 == 0 || qid >= 4;
      EXPECT_EQ(KernelCanRingSdmaDoorbell(Doorbell(g, qid, false), g), expected)
          << "engine " << g << " qid " << qid;
    }
  }
}

TEST(SdmaDoorbell, DriverWithFix) {
  for (int g = 0; g < 16; ++g) {
    for (int qid = 0; qid < 8; ++qid) {
      EXPECT_TRUE(KernelCanRingSdmaDoorbell(Doorbell(g, qid, true), g))
          << "engine " << g << " qid " << qid;
    }
  }
}

TEST(SdmaDoorbell, EngineFromAddress) {
  for (int g = 0; g < 16; ++g) {
    for (int qid = 0; qid < 8; ++qid) {
      EXPECT_EQ(SdmaDoorbellEngine(Doorbell(g, qid, false)), g) << "engine " << g << " qid " << qid;
      EXPECT_EQ(SdmaDoorbellEngine(Doorbell(g, qid, true)), g) << "engine " << g << " qid " << qid;
    }
  }
  EXPECT_EQ(SdmaDoorbellEngine(kPage + 0x7f8), -1);
  EXPECT_EQ(SdmaDoorbellEngine(kPage + 0xd00), -1);
}

// A layout the rule does not know is never trusted.
TEST(SdmaDoorbell, FailsClosed) {
  EXPECT_FALSE(KernelCanRingSdmaDoorbell(kPage + 0x000, 0));
  EXPECT_FALSE(KernelCanRingSdmaDoorbell(kPage + 0x7f8, 1));
  EXPECT_FALSE(KernelCanRingSdmaDoorbell(kPage + 0xd00, 2));
  for (int g = 0; g < 15; ++g) {
    for (int qid = 0; qid < 8; ++qid) {
      // Ranges shifted by one engine: every queue lands in a range of the other parity.
      EXPECT_FALSE(KernelCanRingSdmaDoorbell(Doorbell(g + 1, qid, false), g))
          << "engine " << g << " qid " << qid;
      EXPECT_FALSE(KernelCanRingSdmaDoorbell(Doorbell(g + 1, qid, true), g))
          << "engine " << g << " qid " << qid;
    }
  }
}

// Doorbells and outcomes measured on gfx950 with amdgpu 6.16.6 (no ee1379e6d7da).
TEST(SdmaDoorbell, MeasuredGfx950) {
  struct {
    uintptr_t doorbell;
    uint32_t engine;
    bool ran;
  } const measured[] = {
      {0x7fffe8202800, 0u, true},   {0x7fffe8202850, 1u, false}, {0x7fffe8202860, 1u, true},
      {0x7fffe8202cb0, 15u, false}, {0x7fffe8202cc0, 15u, true}, {0x7fffe82028a0, 2u, true},
      {0x7fffe82028a8, 2u, true},   {0x7fffe82028b0, 2u, true},  {0x7fffe82028b8, 2u, true},
      {0x7fffe82038a0, 2u, true},   {0x7fffe82038a8, 2u, true},  {0x7fffe82038b0, 2u, true},
      {0x7fffe82038b8, 2u, true},   {0x7fffe82028f0, 3u, false}, {0x7fffe82028f8, 3u, false},
      {0x7fffe8202900, 3u, true},   {0x7fffe8202908, 3u, true},  {0x7fffe82038f0, 3u, false},
      {0x7fffe82038f8, 3u, false},  {0x7fffe8203900, 3u, true},  {0x7fffe8203908, 3u, true},
      {0x7fffe8202a30, 7u, false},  {0x7fffe8202a40, 7u, true},  {0x7fffe8202ad0, 9u, false},
      {0x7fffe8202ae0, 9u, true},
  };
  for (const auto& m : measured) {
    EXPECT_EQ(SdmaDoorbellEngine(m.doorbell), static_cast<int>(m.engine)) << std::hex << m.doorbell;
    EXPECT_EQ(KernelCanRingSdmaDoorbell(m.doorbell, m.engine), m.ran) << std::hex << m.doorbell;
  }
}
