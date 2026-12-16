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
// What the cco device wrappers share: the handle casts, the GDA provider switch
// and CCO_DEV. Included by cco_device_wrapper.cpp and by cco_fusion_hooks.hpp,
// which a candidate build of the fusion hooks compiles without the wrapper.
#pragma once

#define MORI_IONIC_CCQE_AT_LINK  // ionic CCQE: constant set at kernel link, not -DIONIC_CCQE

#include <type_traits>

#include "mori/cco/cco_scale_out.hpp"

// NIC provider (a core::ProviderType value), set at kernel link like the CCQE constant.
extern "C" __device__ const int __mori_cco_gda_provider;

namespace {
using namespace mori::cco;
using mori::core::ProviderType;
// __mori_cco_gda_provider holds these numbers; mori.cco.device.bitcode writes them.
static_assert(ProviderType::MLX5 == 1 && ProviderType::BNXT == 2 && ProviderType::PSD == 3,
              "update _NIC_PARAMS in python/mori/cco/device/bitcode.py");
#if BUILD_CCO_SDMA
using Sdma = ccoSdma;
#endif

inline __device__ const ccoDevComm* AsDevComm(uint64_t h) {
  return reinterpret_cast<const ccoDevComm*>(h);
}
inline __device__ ccoWindow_t AsWindow(uint64_t h) { return reinterpret_cast<ccoWindow_t>(h); }
inline __device__ ccoGdaSignal_t AsSig(int id) { return static_cast<ccoGdaSignal_t>(id); }
inline __device__ ccoGdaCounter_t AsCounter(int id) { return static_cast<ccoGdaCounter_t>(id); }

// A template argument chosen from `flags` by GdaWithTeam / SdmaWithFlags
// (cco_device_wrapper.cpp).
template <typename T, T v>
using Const = std::integral_constant<T, v>;

// Calls fn(gda) with the handle of the provider named by __mori_cco_gda_provider.
template <ccoGdaDoorbellMode M, typename Fn>
inline __device__ __attribute__((always_inline)) void WithGda(uint64_t dc, int ctx, Fn&& fn) {
  switch (__mori_cco_gda_provider) {
    case ProviderType::MLX5: {
      ccoGda<ProviderType::MLX5, M> gda{*AsDevComm(dc), ctx};
      fn(gda);
      break;
    }
    case ProviderType::BNXT: {
      ccoGda<ProviderType::BNXT, M> gda{*AsDevComm(dc), ctx};
      fn(gda);
      break;
    }
    case ProviderType::PSD: {
      ccoGda<ProviderType::PSD, M> gda{*AsDevComm(dc), ctx};
      fn(gda);
      break;
    }
    default:
      __builtin_trap();  // not a provider the wrappers are built for
  }
}
}  // namespace

// Inlined into the kernel after link (thin forwarder, like a header-only call).
#define CCO_DEV extern "C" __device__ __attribute__((always_inline, visibility("default")))
// A lambda handed to WithGda: inlined with it, so the provider switch folds in the caller.
#define CCO_GDA_FN(gda) [&](auto& gda) __attribute__((always_inline))

// The pointer is explicitly address_space(1). `AsWindow` casts a uint64 to a
// *generic* pointer, and a generic access must be a flat_load: the compiler
// cannot prove the target is not LDS, so it counts against lgkmcnt as well as
// vmcnt. Naming the address space lets it emit global_load, which is vmcnt-only
// -- one fewer counter for any following s_waitcnt to wait on.
typedef const ccoWindowDevice __attribute__((address_space(1))) * ccoWindowGlobalPtr;

__device__ __attribute__((always_inline)) inline ccoWindowGlobalPtr AsWindowGlobal(uint64_t h) {
  return reinterpret_cast<ccoWindowGlobalPtr>(h);
}
