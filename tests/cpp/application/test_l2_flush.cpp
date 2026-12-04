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
#include <hip/hip_runtime.h>

#include <cstdlib>
#include <string>

#include "mori/application/memory/l2_flush.hpp"

namespace {

constexpr int kUncached = 0x40000000;  // hipMemAllocationTypeUncached

hipMemGenericAllocationHandle_t Create(int type) {
  hipMemAllocationProp prop = {};
  prop.type = static_cast<hipMemAllocationType>(type);
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = 0;
  size_t gran = 0;
  EXPECT_EQ(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended),
            hipSuccess);
  hipMemGenericAllocationHandle_t h = nullptr;
  EXPECT_EQ(hipMemCreate(&h, gran, &prop, 0), hipSuccess);
  return h;
}

// gfx942/gfx950 are the archs the flush applies to.
bool NeedsFlush() {
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return false;
  std::string arch = prop.gcnArchName;
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx942" || arch == "gfx950";
}

}  // namespace

TEST(L2Flush, OnlyUncachedAndOnlyWhenEnabled) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) GTEST_SKIP() << "no GPU";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  hipMemGenericAllocationHandle_t uncached = Create(kUncached);
  hipMemGenericAllocationHandle_t pinned = Create(hipMemAllocationTypePinned);

  unsetenv("MORI_FLUSH_L2_ON_UNCACHED_FREE");
  EXPECT_FALSE(mori::application::FlushL2BeforeRelease(uncached));
  EXPECT_FALSE(mori::application::FlushL2BeforeFree(0));

  setenv("MORI_FLUSH_L2_ON_UNCACHED_FREE", "1", 1);
  EXPECT_FALSE(mori::application::FlushL2BeforeRelease(pinned));
  EXPECT_EQ(mori::application::FlushL2BeforeRelease(uncached), NeedsFlush());
  EXPECT_EQ(mori::application::FlushL2BeforeRelease({uncached, pinned, uncached}), NeedsFlush());
  EXPECT_EQ(mori::application::FlushL2BeforeFree(0), NeedsFlush());
  unsetenv("MORI_FLUSH_L2_ON_UNCACHED_FREE");

  EXPECT_EQ(hipMemRelease(uncached), hipSuccess);
  EXPECT_EQ(hipMemRelease(pinned), hipSuccess);
}
