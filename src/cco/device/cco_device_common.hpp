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
// What the cco device wrappers share: the handle casts and CCO_DEV. Included by
// cco_device_wrapper.cpp and by cco_fusion_hooks.hpp, which a candidate build of
// the fusion hooks compiles without the wrapper.
#pragma once

#include <type_traits>

#include "mori/cco/cco_scale_out.hpp"

namespace {
using namespace mori::cco;
using Gda = ccoGda<CCO_GDA_BUILD_PROVIDER>;
template <ccoGdaDoorbellMode M>
using GdaMode = ccoGda<CCO_GDA_BUILD_PROVIDER, M>;
#if BUILD_CCO_SDMA
using Sdma = ccoSdma;
#endif

inline __device__ const ccoDevComm* AsDevComm(uint64_t h) {
  return reinterpret_cast<const ccoDevComm*>(h);
}
inline __device__ ccoWindow_t AsWindow(uint64_t h) { return reinterpret_cast<ccoWindow_t>(h); }
inline __device__ ccoGdaSignal_t AsSig(int id) { return static_cast<ccoGdaSignal_t>(id); }

// A template argument chosen from `flags` by GdaWithTeam / SdmaWithFlags
// (cco_device_wrapper.cpp).
template <typename T, T v>
using Const = std::integral_constant<T, v>;
}  // namespace

// Inlined into the kernel after link (thin forwarder, like a header-only call).
#define CCO_DEV extern "C" __device__ __attribute__((always_inline, visibility("default")))

// The pointer is explicitly address_space(1). `AsWindow` casts a uint64 to a
// *generic* pointer, and a generic access must be a flat_load: the compiler
// cannot prove the target is not LDS, so it counts against lgkmcnt as well as
// vmcnt. Naming the address space lets it emit global_load, which is vmcnt-only
// -- one fewer counter for any following s_waitcnt to wait on.
typedef const ccoWindowDevice __attribute__((address_space(1))) * ccoWindowGlobalPtr;

__device__ __attribute__((always_inline)) inline ccoWindowGlobalPtr AsWindowGlobal(uint64_t h) {
  return reinterpret_cast<ccoWindowGlobalPtr>(h);
}
