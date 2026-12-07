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
#include <memory>
#include <vector>

#include "mori/application/transport/sdma/sdma_doorbell.hpp"

using anvil::HasShaderDoorbellBlockRouting;
using anvil::KernelCanRingSdmaDoorbell;
using anvil::SdmaDoorbellEngine;
using anvil::TakeKernelRingableQueue;
using anvil::TakeOutcome;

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

// An SDMA engine with 8 queue slots. KFD hands out the lowest free one, and a destroyed
// queue gives its slot straight back, as on hardware.
struct FakeEngine {
  int g;
  bool fixedDriver;
  bool shiftedLayout = false;  // doorbells of the next engine: the other parity
  bool used[8] = {};

  int Held() const {
    int n = 0;
    for (bool u : used) n += u;
    return n;
  }
};

struct FakeQueue {
  FakeEngine* engine;
  int qid;
  uintptr_t doorbellAddress() const {
    return Doorbell(engine->g + (engine->shiftedLayout ? 1 : 0), qid, engine->fixedDriver);
  }
  ~FakeQueue() { engine->used[qid] = false; }
};

std::unique_ptr<FakeQueue> CreateQueue(FakeEngine& e) {
  for (int qid = 0; qid < 8; ++qid) {
    if (!e.used[qid]) {
      e.used[qid] = true;
      return std::unique_ptr<FakeQueue>(new FakeQueue{&e, qid});
    }
  }
  return nullptr;
}

using Parked = std::vector<std::unique_ptr<FakeQueue>>;

std::unique_ptr<FakeQueue> Take(FakeEngine& e, bool park, Parked& parked, TakeOutcome* outcome) {
  return TakeKernelRingableQueue<FakeQueue>([&] { return CreateQueue(e); },
                                            static_cast<uint32_t>(e.g), park, parked, outcome);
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

// The parking loop connect() runs for an odd engine on a driver without ee1379e6d7da.
// A fake engine stands in for KFD: lowest free slot first, a destroyed queue frees it.

TEST(SdmaDoorbellPark, ParkedSlotsGoBackWhenTheLinkIsUp) {
  FakeEngine e{3, /*fixedDriver=*/false};
  Parked parked;
  TakeOutcome outcome;

  auto ch1 = Take(e, /*park=*/true, parked, &outcome);
  ASSERT_NE(ch1, nullptr);
  EXPECT_EQ(outcome, TakeOutcome::kTaken);
  EXPECT_EQ(ch1->qid, 4);  // qid 0-3 cannot be rung by a kernel
  EXPECT_EQ(parked.size(), 4u);
  EXPECT_EQ(e.Held(), 5);

  // A second channel of the same link, while the first four are still parked, does not
  // land on a bad slot again and parks nothing more.
  auto ch2 = Take(e, true, parked, &outcome);
  ASSERT_NE(ch2, nullptr);
  EXPECT_EQ(ch2->qid, 5);
  EXPECT_EQ(parked.size(), 4u);

  // The link is up: the caller drops `parked`. The channels keep their slots.
  parked.clear();
  EXPECT_EQ(e.Held(), 2);
  EXPECT_TRUE(e.used[4] && e.used[5]);
  for (int qid = 0; qid < 4; ++qid) EXPECT_FALSE(e.used[qid]) << "qid " << qid;
}

TEST(SdmaDoorbellPark, WithoutParkingNothingIsHeld) {
  FakeEngine e{3, false};
  Parked parked;
  TakeOutcome outcome;
  EXPECT_EQ(Take(e, /*park=*/false, parked, &outcome), nullptr);
  EXPECT_EQ(outcome, TakeOutcome::kRejected);
  EXPECT_TRUE(parked.empty());
  EXPECT_EQ(e.Held(), 0);  // the rejected queue went back at once
}

TEST(SdmaDoorbellPark, DriverWithFixTakesTheFirstQueue) {
  FakeEngine e{3, /*fixedDriver=*/true};
  for (bool park : {false, true}) {
    Parked parked;
    TakeOutcome outcome;
    auto q = Take(e, park, parked, &outcome);
    ASSERT_NE(q, nullptr);
    EXPECT_EQ(outcome, TakeOutcome::kTaken);
    EXPECT_EQ(q->qid, 0);
    EXPECT_TRUE(parked.empty());
  }
}

TEST(SdmaDoorbellPark, LowSlotsHeldByAnotherUserNeedNoParking) {
  FakeEngine e{3, false};
  auto other = std::vector<std::unique_ptr<FakeQueue>>();
  for (int i = 0; i < 4; ++i) other.push_back(CreateQueue(e));  // qid 0-3, e.g. CLR
  Parked parked;
  TakeOutcome outcome;
  auto q = Take(e, true, parked, &outcome);
  ASSERT_NE(q, nullptr);
  EXPECT_EQ(q->qid, 4);
  EXPECT_TRUE(parked.empty());
}

TEST(SdmaDoorbellPark, EngineWithoutAUsableSlotFallsBackAndFreesWhatItParked) {
  FakeEngine e{3, false};
  std::vector<std::unique_ptr<FakeQueue>> other;
  for (int i = 0; i < 8; ++i) other.push_back(CreateQueue(e));
  for (int qid = 3; qid >= 0; --qid) other[qid].reset();  // only qid 0-3 are free
  Parked parked;
  TakeOutcome outcome;
  EXPECT_EQ(Take(e, true, parked, &outcome), nullptr);
  EXPECT_EQ(outcome, TakeOutcome::kNoSlot);
  EXPECT_EQ(parked.size(), 4u);  // the caller sees what was parked, to warn and to free
  parked.clear();
  EXPECT_EQ(e.Held(), 4);  // back to what the other user holds
}

TEST(SdmaDoorbellPark, UnknownLayoutIsNotTrustedAndParksNothing) {
  FakeEngine e{3, false};
  e.shiftedLayout = true;  // doorbells of engine 4: the other parity
  Parked parked;
  TakeOutcome outcome;
  EXPECT_EQ(Take(e, /*park=*/true, parked, &outcome), nullptr);
  EXPECT_EQ(outcome, TakeOutcome::kUnknownLayout);
  EXPECT_TRUE(parked.empty());
  EXPECT_EQ(e.Held(), 0);
}

TEST(SdmaDoorbellPark, EvenEngineTakesTheFirstQueue) {
  for (bool fixedDriver : {false, true}) {
    FakeEngine e{2, fixedDriver};
    Parked parked;
    TakeOutcome outcome;
    auto q = Take(e, true, parked, &outcome);
    ASSERT_NE(q, nullptr);
    EXPECT_EQ(q->qid, 0);
    EXPECT_TRUE(parked.empty());
  }
}
