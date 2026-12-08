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
#include "mori/opt/stages.hpp"

namespace mori::opt {

const char* StageName(Stage stage) {
  switch (stage) {
    case Stage::kLayouts:
      return "layouts";
    case Stage::kRegionMap:
      return "region map";
    case Stage::kLogicalPlan:
      return "logical plan";
    case Stage::kRoutedPlan:
      return "routed plan";
    case Stage::kSchedule:
      return "schedule";
    case Stage::kPrepared:
      return "prepared executable";
    case Stage::kBinding:
      return "binding";
    case Stage::kExecution:
      return "execution";
  }
  return "unknown stage";
}

namespace {

// FNV-1a over each value's eight little-endian bytes, so the tag depends on the
// values alone, not on struct padding or the host's byte order.
constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001B3ull;

void Mix(uint64_t* h, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    *h ^= (v >> (8 * i)) & 0xFF;
    *h *= kFnvPrime;
  }
}

}  // namespace

uint64_t ContextTag(const PlanContext& c) {
  uint64_t h = kFnvOffset;
  for (const char* p = "mori-opt-plan-context-v1"; *p; ++p) {
    h ^= static_cast<unsigned char>(*p);
    h *= kFnvPrime;
  }
  Mix(&h, static_cast<uint64_t>(static_cast<int64_t>(c.commSize)));
  Mix(&h, c.commEpoch);
  Mix(&h, c.topologyFingerprint);
  Mix(&h, c.profileVersion);
  Mix(&h, c.policyVersion);
  Mix(&h, c.plannerVersion);
  return h;
}

}  // namespace mori::opt
