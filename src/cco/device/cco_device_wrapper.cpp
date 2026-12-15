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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License

// C-style device wrappers over the cco GDA device API, compiled to
// libmori_cco_device.bc and linked into DSL (FlyDSL/...) kernels.
//
// Design (device-IR binding layer adapted to a scalar-only DSL FFI):
//   * Device objects cross the boundary as scalar handles (uint64 = intptr):
//     ccoDevComm*, ccoWindow_t — reinterpreted back here.
//   * Template axes (Coop / ThreadMode / RemoteAction / doorbell mode) are
//     MONOMORPHIZED: one extern "C" symbol per valid combination, name-mangled
//     with a tag suffix (see the tables below). The Python bindings pick the
//     symbol by name from the compile-time arguments the kernel author passes,
//     so the kernel emits one direct llvm.call. The remaining axes (team; SDMA
//     flags) ride in a `flags` word that folds to one instantiation once the
//     wrapper is inlined with a constant.
//   * NIC provider and ionic CCQE are NOT fixed when this file is compiled: they
//     are two external constants (__mori_cco_gda_provider, __mori_ionic_ccqe)
//     defined by the module the kernel links after this bitcode. Every provider
//     is built; the choice folds to one once the wrapper is inlined. So one
//     bitcode per GPU arch serves every NIC (see mori.cco.device.bitcode).
//
// Symbol tags (registered in python/mori/cco/device/ops.py):
//   GDA data path (put/put_value/get) — (ThreadMode,Coop) tag, since aggregate is
//   only valid with thread coop (static_assert in cco_scale_out.hpp):
//     it = independent+thread   iw = independent+warp
//     ib = independent+block    at = aggregate+thread
//   signal/wait_signal/wait_counter/flush_async/wait — coop-only tag: thread /
//   warp / block; flush/flush_peer/counter — warp / block.
//   put/put_value/signal also carry a remote-action tag: none / inc / add / wadd
//   (signal has no none).
//   The handle's doorbell mode is a name suffix too: put/put_value/get take ""
//   (Immediate) / __deferred / __caller_ordered; flush/flush_peer/flush_async/
//   counter "" / __caller_ordered. GDA put/put_value/get/signal/flush_peer/
//   flush_async/world_peer take a trailing `flags` word: the team (GdaWithTeam)
//   and, for put_value, the value's width (GdaValueBytes).
//   SDMA put/get on resolved addresses — coop tag only; their other axes ride
//   in a `flags` argument (SdmaWithFlags). Either `flags` constant-folds once
//   the wrapper is inlined.
//   Side-effect-only wrappers return int status 0 rather than void. Triton's
//   extern_elementwise requires a concrete return element type; FlyDSL ignores
//   the status.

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

// A template argument chosen from `flags` by GdaWithTeam / SdmaWithFlags below.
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

// Remote-action constructors, keyed by the signal-op tag, and the signal
// parameters that tag puts in a wrapper signature (CCO_SIGP_<tag>): a slot id
// and a value, or for wadd a window, a window-relative offset and a value.
#define CCO_RA_none \
  ccoGda_NoSignal {}
#define CCO_RA_inc \
  ccoGda_SignalInc { AsSig(sid) }
#define CCO_RA_add \
  ccoGda_SignalAdd { AsSig(sid), sv }
#define CCO_RA_wadd \
  ccoGda_WindowSignalAdd { AsWindow(gW), gO, sv }
#define CCO_SIGP_none int sid, uint64_t sv
#define CCO_SIGP_inc int sid, uint64_t sv
#define CCO_SIGP_add int sid, uint64_t sv
#define CCO_SIGP_wadd uint64_t gW, uint64_t gO, uint64_t sv

// Valid (tag, ThreadMode, Coop) combos for the data path.
#define CCO_TC_LIST(X)                          \
  X(it, ccoGdaThreadIndependent, ccoCoopThread) \
  X(iw, ccoGdaThreadIndependent, ccoCoopWarp)   \
  X(ib, ccoGdaThreadIndependent, ccoCoopBlock)  \
  X(at, ccoGdaThreadAggregate, ccoCoopThread)

// Coop-only tags (signal / wait).
#define CCO_COOP_LIST(X)   \
  X(thread, ccoCoopThread) \
  X(warp, ccoCoopWarp)     \
  X(block, ccoCoopBlock)

// ── LSA: expose only the peer's load/store-accessible VA. The copy/reduce is
//    done directly on this pointer in the DSL kernel (examples 04/05) — cco does
//    NOT move data for LSA. GDA below is opaque RDMA, so it IS exposed as ops.
//    peer_va = winBase + peerLsaRank*(stride4G<<32) + offset
CCO_DEV uint64_t cco_lsa_ptr(uint64_t window, int peer, uint64_t offset) {
  ccoWindowDevice* w = AsWindow(window);
  uint64_t stride = static_cast<uint64_t>(w->stride4G) << 32;
  return reinterpret_cast<uint64_t>(w->winBase) + static_cast<uint64_t>(peer) * stride + offset;
}

// Our own VA inside the window (ccoGetLocalPtr): cco_lsa_ptr at our LSA rank.
CCO_DEV uint64_t cco_local_ptr(uint64_t window, uint64_t offset) {
  return reinterpret_cast<uint64_t>(ccoGetLocalPtr(AsWindow(window), offset));
}

// ── LSA window geometry ───────────────────────────────────────────────────────
// `cco_lsa_ptr` above loads winBase and stride4G on *every* call. A kernel that
// needs many addresses from one window can take the geometry once with these two
// and compute `base + peer*stride + offset` itself.
//
// The pointer is explicitly address_space(1). `AsWindow` casts a uint64 to a
// *generic* pointer, and a generic access must be a flat_load: the compiler
// cannot prove the target is not LDS, so it counts against lgkmcnt as well as
// vmcnt. Naming the address space lets it emit global_load, which is vmcnt-only
// -- one fewer counter for any following s_waitcnt to wait on.
typedef const ccoWindowDevice __attribute__((address_space(1))) * ccoWindowGlobalPtr;

__device__ __attribute__((always_inline)) inline ccoWindowGlobalPtr AsWindowGlobal(uint64_t h) {
  return reinterpret_cast<ccoWindowGlobalPtr>(h);
}

CCO_DEV uint64_t cco_lsa_win_base(uint64_t window) {
  return reinterpret_cast<uint64_t>(AsWindowGlobal(window)->winBase);
}

// Returns the *byte* stride between peers, i.e. stride4G already shifted.
CCO_DEV uint64_t cco_lsa_stride(uint64_t window) {
  return static_cast<uint64_t>(AsWindowGlobal(window)->stride4G) << 32;
}

// System-scope publication fence used by direct LSA benchmark/store paths.
// Latency kernels fence from block lane 0; bandwidth kernels fence every lane.
// This primitive is NOT a barrier: callers must synchronize participating
// threads before entering it. leaderOnly orders only thread 0's operations
// under the HIP memory model; it must not be used as a general replacement for
// a release fence issued by every producer lane. It exists for the matched C++
// and Triton benchmark protocol, which brackets it with block barriers.
CCO_DEV int cco_system_fence(int leaderOnly) {
  if (!leaderOnly || threadIdx.x == 0) __threadfence_system();
  return 0;
}

// Expose SDMA C API. Symbol tags kept in sync with _bindings.py:
//   put/get carry a coop tag (thread/warp/block); a "_ns" suffix selects the
//   no-signal (fire-and-forget) variant.
// optFlags is a template parameter on the device API but stays a runtime `flags`
// argument here, so the C ABI and the Python binding are unchanged: the wrapper
// picks the instantiation. The branch is on a value uniform across the group.
// The bitcode is always built with BUILD_CCO_SDMA=1 (mori.cco.device.bitcode): the
// class changes no struct, and a host lib built without SDMA reports no queues.
#if BUILD_CCO_SDMA
#define CCO_DEF_SDMA_XFER(OP, TAG, COOP, SIG)                                                      \
  CCO_DEV int cco_sdma_##OP##__##TAG(uint64_t dc, int peer, uint64_t dW, uint64_t dO, uint64_t sW, \
                                     uint64_t sO, uint64_t n, int qid, int flags) {                \
    Sdma sdma{*AsDevComm(dc)};                                                                     \
    if (static_cast<uint32_t>(flags) & ccoSdmaOptFlagsAggregate) {                                 \
      sdma.OP<COOP, SIG, false, ccoSdmaOptFlagsAggregate>(peer, AsWindow(dW), dO, AsWindow(sW),    \
                                                          sO, n, qid);                             \
    } else {                                                                                       \
      sdma.OP<COOP, SIG, false, ccoSdmaOptFlagsDefault>(peer, AsWindow(dW), dO, AsWindow(sW), sO,  \
                                                        n, qid);                                   \
    }                                                                                              \
    return 0;                                                                                      \
  }

CCO_DEF_SDMA_XFER(put, thread, ccoCoopThread, true)
CCO_DEF_SDMA_XFER(put, warp, ccoCoopWarp, true)
CCO_DEF_SDMA_XFER(put, block, ccoCoopBlock, true)
CCO_DEF_SDMA_XFER(put, thread_ns, ccoCoopThread, false)
CCO_DEF_SDMA_XFER(put, warp_ns, ccoCoopWarp, false)
CCO_DEF_SDMA_XFER(put, block_ns, ccoCoopBlock, false)
CCO_DEF_SDMA_XFER(get, thread, ccoCoopThread, true)
CCO_DEF_SDMA_XFER(get, warp, ccoCoopWarp, true)
CCO_DEF_SDMA_XFER(get, block, ccoCoopBlock, true)
CCO_DEF_SDMA_XFER(get, thread_ns, ccoCoopThread, false)
CCO_DEF_SDMA_XFER(get, warp_ns, ccoCoopWarp, false)
CCO_DEF_SDMA_XFER(get, block_ns, ccoCoopBlock, false)

#undef CCO_DEF_SDMA_XFER

// 2D put/get: same tags; dP/sP are row pitches in bytes, w (bytes) x h (rows)
// the rect. They cross the FFI as int32 (the scalar types the bindings declare).
#define CCO_DEF_SDMA_XFER2D(OP, TAG, COOP, SIG)                                                 \
  CCO_DEV int cco_sdma_##OP##2d__##TAG(uint64_t dc, int peer, uint64_t dW, uint64_t dO, int dP, \
                                       uint64_t sW, uint64_t sO, int sP, int w, int h, int qid, \
                                       int flags) {                                             \
    Sdma sdma{*AsDevComm(dc)};                                                                  \
    const uint32_t dPitch = static_cast<uint32_t>(dP), sPitch = static_cast<uint32_t>(sP);      \
    const uint32_t width = static_cast<uint32_t>(w), height = static_cast<uint32_t>(h);         \
    if (static_cast<uint32_t>(flags) & ccoSdmaOptFlagsAggregate) {                              \
      sdma.OP##2d < COOP, SIG, false,                                                           \
          ccoSdmaOptFlagsAggregate >                                                            \
              (peer, AsWindow(dW), dO, dPitch, AsWindow(sW), sO, sPitch, width, height, qid);   \
    } else {                                                                                    \
      sdma.OP##2d < COOP, SIG, false,                                                           \
          ccoSdmaOptFlagsDefault >                                                              \
              (peer, AsWindow(dW), dO, dPitch, AsWindow(sW), sO, sPitch, width, height, qid);   \
    }                                                                                           \
    return 0;                                                                                   \
  }

CCO_DEF_SDMA_XFER2D(put, thread, ccoCoopThread, true)
CCO_DEF_SDMA_XFER2D(put, warp, ccoCoopWarp, true)
CCO_DEF_SDMA_XFER2D(put, block, ccoCoopBlock, true)
CCO_DEF_SDMA_XFER2D(put, thread_ns, ccoCoopThread, false)
CCO_DEF_SDMA_XFER2D(put, warp_ns, ccoCoopWarp, false)
CCO_DEF_SDMA_XFER2D(put, block_ns, ccoCoopBlock, false)
CCO_DEF_SDMA_XFER2D(get, thread, ccoCoopThread, true)
CCO_DEF_SDMA_XFER2D(get, warp, ccoCoopWarp, true)
CCO_DEF_SDMA_XFER2D(get, block, ccoCoopBlock, true)
CCO_DEF_SDMA_XFER2D(get, thread_ns, ccoCoopThread, false)
CCO_DEF_SDMA_XFER2D(get, warp_ns, ccoCoopWarp, false)
CCO_DEF_SDMA_XFER2D(get, block_ns, ccoCoopBlock, false)

#undef CCO_DEF_SDMA_XFER2D

// ── SDMA quiet: cco_sdma_quiet__<coop> (wait for outstanding ops to peer) ──
#define CCO_DEF_SDMA_QUIET(TAG, COOP)                        \
  CCO_DEV int cco_sdma_quiet__##TAG(uint64_t dc, int peer) { \
    Sdma sdma{*AsDevComm(dc)};                               \
    sdma.quiet<COOP>(peer);                                  \
    return 0;                                                \
  }
CCO_DEF_SDMA_QUIET(thread, ccoCoopThread)
CCO_DEF_SDMA_QUIET(warp, ccoCoopWarp)
CCO_DEF_SDMA_QUIET(block, ccoCoopBlock)
#undef CCO_DEF_SDMA_QUIET

// quiet a single (peer, queueId) queue only.
CCO_DEV int cco_sdma_quiet_queue(uint64_t dc, int peer, int qid) {
  Sdma sdma{*AsDevComm(dc)};
  sdma.quietQueue(peer, qid);
  return 0;
}

// ── SDMA commit: ring the doorbell for packets posted with the Aggregate flag ──
#define CCO_DEF_SDMA_COMMIT(TAG, COOP)                                 \
  CCO_DEV int cco_sdma_commit__##TAG(uint64_t dc, int peer, int qid) { \
    Sdma sdma{*AsDevComm(dc)};                                         \
    sdma.commit<COOP>(peer, qid);                                      \
    return 0;                                                          \
  }
CCO_DEF_SDMA_COMMIT(thread, ccoCoopThread)
CCO_DEF_SDMA_COMMIT(warp, ccoCoopWarp)
CCO_DEF_SDMA_COMMIT(block, ccoCoopBlock)
#undef CCO_DEF_SDMA_COMMIT

// ── SDMA put/get on resolved addresses: cco_sdma_{put,get}_ptr__<coop> ──
// ccoSdma::putPtr / getPtr with every remaining template axis carried in
// `flags` (below). The wrappers are inlined into the caller's kernel, so a
// compile-time constant `flags` folds the dispatch down to the one
// instantiation; only a runtime `flags` pays for the branches. Unknown bits, and
// SAME_QUEUE off thread scope, trap. Mirrored by SdmaFlags in ops.py.
namespace {
// Bits 0-1 are ccoSdmaOptFlags itself.
constexpr int kSdmaFlagOptMask = ccoSdmaOptFlagsAggregate | ccoSdmaOptFlagsSignalPerCopy;
constexpr int kSdmaFlagLocalSignal = 1 << 2;
constexpr int kSdmaFlagRemoteSignal = 1 << 3;
constexpr int kSdmaFlagSameQueue = 1 << 4;
constexpr int kSdmaFlagAll =
    kSdmaFlagOptMask | kSdmaFlagLocalSignal | kSdmaFlagRemoteSignal | kSdmaFlagSameQueue;

// Calls fn(localSignal, remoteSignal, optFlags, threadMode), each a
// std::integral_constant, for the instantiation `flags` names.
template <typename Coop, typename Fn>
inline __device__ void SdmaWithFlags(int flags, Fn&& fn) {
  if (flags & ~kSdmaFlagAll) __builtin_trap();  // unknown SdmaFlags bit
  auto withMode = [&](auto local, auto remote, auto opt) {
    if (flags & kSdmaFlagSameQueue) {
      if constexpr (std::is_same_v<Coop, ccoCoopThread>) {
        fn(local, remote, opt, Const<ccoSdmaThreadMode, ccoSdmaThreadSameQueue>{});
      } else {
        __builtin_trap();  // SAME_QUEUE needs thread scope
      }
    } else {
      fn(local, remote, opt, Const<ccoSdmaThreadMode, ccoSdmaThreadIndependent>{});
    }
  };
  auto withOpt = [&](auto local, auto remote) {
    switch (flags & kSdmaFlagOptMask) {
      case 0:
        withMode(local, remote, Const<uint32_t, 0>{});
        break;
      case 1:
        withMode(local, remote, Const<uint32_t, 1>{});
        break;
      case 2:
        withMode(local, remote, Const<uint32_t, 2>{});
        break;
      default:
        withMode(local, remote, Const<uint32_t, 3>{});
        break;
    }
  };
  auto withRemote = [&](auto local) {
    if (flags & kSdmaFlagRemoteSignal) {
      withOpt(local, std::true_type{});
    } else {
      withOpt(local, std::false_type{});
    }
  };
  if (flags & kSdmaFlagLocalSignal) {
    withRemote(std::true_type{});
  } else {
    withRemote(std::false_type{});
  }
}
}  // namespace

#define CCO_DEF_SDMA_PTR(OP, CPP_OP, TAG, COOP)                                                \
  CCO_DEV int cco_sdma_##OP##_ptr__##TAG(uint64_t dc, int peer, uint64_t dst, uint64_t src,    \
                                         uint64_t n, int qid, int flags) {                     \
    Sdma sdma{*AsDevComm(dc)};                                                                 \
    void* d = reinterpret_cast<void*>(dst);                                                    \
    void* s = reinterpret_cast<void*>(src);                                                    \
    SdmaWithFlags<COOP>(flags, [&](auto local, auto remote, auto opt, auto mode) {             \
      sdma.CPP_OP<COOP, decltype(local)::value, decltype(remote)::value, decltype(opt)::value, \
                  decltype(mode)::value>(peer, d, s, n, qid);                                  \
    });                                                                                        \
    return 0;                                                                                  \
  }
CCO_DEF_SDMA_PTR(put, putPtr, thread, ccoCoopThread)
CCO_DEF_SDMA_PTR(put, putPtr, warp, ccoCoopWarp)
CCO_DEF_SDMA_PTR(put, putPtr, block, ccoCoopBlock)
CCO_DEF_SDMA_PTR(get, getPtr, thread, ccoCoopThread)
CCO_DEF_SDMA_PTR(get, getPtr, warp, ccoCoopWarp)
CCO_DEF_SDMA_PTR(get, getPtr, block, ccoCoopBlock)
#undef CCO_DEF_SDMA_PTR

// ── SDMA 2D put/get on resolved addresses: cco_sdma_{put,get}2d_ptr__<coop> ──
// ccoSdma::put2dPtr / get2dPtr, `flags` as for cco_sdma_{put,get}_ptr__<coop>.
// The 2D post takes only the AGGREGATE opt bit; SIGNAL_PER_COPY and SAME_QUEUE
// trap. dP/sP are row pitches in bytes, w (bytes) x h (rows) the rect. Unlike
// cco_sdma_{put,get}2d__<tag>, which hard-code remoteSignal off, these take
// REMOTE_SIGNAL, so a 2D push can tell the receiver its rect has landed.
#define CCO_DEF_SDMA_2D_PTR(OP, CPP_OP, TAG, COOP)                                                \
  CCO_DEV int cco_sdma_##OP##2d_ptr__##TAG(uint64_t dc, int peer, uint64_t dst, int dP,           \
                                           uint64_t src, int sP, int w, int h, int qid,           \
                                           int flags) {                                           \
    if (flags & (ccoSdmaOptFlagsSignalPerCopy | kSdmaFlagSameQueue)) __builtin_trap();            \
    Sdma sdma{*AsDevComm(dc)};                                                                    \
    void* d = reinterpret_cast<void*>(dst);                                                       \
    void* s = reinterpret_cast<void*>(src);                                                       \
    SdmaWithFlags<COOP>(flags, [&](auto local, auto remote, auto opt, auto) {                     \
      if constexpr ((decltype(opt)::value & ccoSdmaOptFlagsSignalPerCopy) == 0) {                 \
        sdma.CPP_OP<COOP, decltype(local)::value, decltype(remote)::value, decltype(opt)::value>( \
            peer, d, static_cast<uint32_t>(dP), s, static_cast<uint32_t>(sP),                     \
            static_cast<uint32_t>(w), static_cast<uint32_t>(h), qid);                             \
      }                                                                                           \
    });                                                                                           \
    return 0;                                                                                     \
  }
CCO_DEF_SDMA_2D_PTR(put, put2dPtr, thread, ccoCoopThread)
CCO_DEF_SDMA_2D_PTR(put, put2dPtr, warp, ccoCoopWarp)
CCO_DEF_SDMA_2D_PTR(put, put2dPtr, block, ccoCoopBlock)
CCO_DEF_SDMA_2D_PTR(get, get2dPtr, thread, ccoCoopThread)
CCO_DEF_SDMA_2D_PTR(get, get2dPtr, warp, ccoCoopWarp)
CCO_DEF_SDMA_2D_PTR(get, get2dPtr, block, ccoCoopBlock)
#undef CCO_DEF_SDMA_2D_PTR

// Poll our signal counter for (src lsa rank, qid) until it reaches `expected`
// (ccoSdma::waitSignal; returns at once for an out-of-range qid).
CCO_DEV int cco_sdma_wait_signal(uint64_t dc, int src, int qid, uint64_t expected) {
  Sdma sdma{*AsDevComm(dc)};
  sdma.waitSignal(src, qid, expected);
  return 0;
}

// ── SDMA put on raw addresses, signalling the peer only ──
// Kept for existing callers; cco_sdma_put_ptr__thread with REMOTE_SIGNAL is the
// same instantiation.
// `dst` is the peer's address as mapped here (cco_lsa_ptr), `src` a local one;
// neither is checked. The trailing ATOMIC bumps the peer's
// cco_sdma_signal_slot(dc, <my lsa rank>, qid), not ours.
CCO_DEV int cco_sdma_put_ptr_rsig__thread(uint64_t dc, int peer, uint64_t dst, uint64_t src,
                                          uint64_t n, int qid) {
  Sdma sdma{*AsDevComm(dc)};
  sdma.putPtr<ccoCoopThread, false, true>(peer, reinterpret_cast<void*>(dst),
                                          reinterpret_cast<void*>(src), n, qid);
  return 0;
}

// Address of our signal counter for (src lsa rank, qid); 0 when out of range.
CCO_DEV uint64_t cco_sdma_signal_slot(uint64_t dc, int src, int qid) {
  Sdma sdma{*AsDevComm(dc)};
  return reinterpret_cast<uint64_t>(sdma.signalSlot(src, qid));
}

// ── SDMA engine-side wait and broadcast ──
// cco_sdma_{post_wait_mem,post_wait_signal,put_broadcast}__<coop>:
// ccoSdma::postWaitMem / postWaitSignal / putBroadcast. They take only the
// Aggregate opt flag (the broadcast also the two signals), so `flags` is the
// SdmaFlags subset below; any other bit traps. A compile-time constant `flags`
// folds to one instantiation once inlined, as for cco_sdma_put_ptr__<coop>.
namespace {
template <typename Fn>
inline __device__ void SdmaWaitWithFlags(int flags, Fn&& fn) {
  if (flags & ~static_cast<int>(ccoSdmaOptFlagsAggregate)) __builtin_trap();  // unknown flag
  if (flags & ccoSdmaOptFlagsAggregate) {
    fn(Const<uint32_t, ccoSdmaOptFlagsAggregate>{});
  } else {
    fn(Const<uint32_t, ccoSdmaOptFlagsDefault>{});
  }
}

// Calls fn(localSignal, remoteSignal, optFlags) for the instantiation `flags` names.
template <typename Fn>
inline __device__ void SdmaBroadcastWithFlags(int flags, Fn&& fn) {
  constexpr int kAll = ccoSdmaOptFlagsAggregate | kSdmaFlagLocalSignal | kSdmaFlagRemoteSignal;
  if (flags & ~kAll) __builtin_trap();  // unknown flag, or one putBroadcast has no template for
  auto withOpt = [&](auto local, auto remote) {
    if (flags & ccoSdmaOptFlagsAggregate) {
      fn(local, remote, Const<uint32_t, ccoSdmaOptFlagsAggregate>{});
    } else {
      fn(local, remote, Const<uint32_t, ccoSdmaOptFlagsDefault>{});
    }
  };
  auto withRemote = [&](auto local) {
    if (flags & kSdmaFlagRemoteSignal) {
      withOpt(local, std::true_type{});
    } else {
      withOpt(local, std::false_type{});
    }
  };
  if (flags & kSdmaFlagLocalSignal) {
    withRemote(std::true_type{});
  } else {
    withRemote(std::false_type{});
  }
}
}  // namespace

// Park queue (peer, qid) until (*(win + off) & mask) <cmp> value. `win`/`off`
// address memory on THIS GPU; value and mask are the low 32 bits of the
// arguments. `cmp` is ccoSdmaCmp (0 Always .. 6 Gt); anything else traps.
#define CCO_DEF_SDMA_POST_WAIT_MEM(TAG, COOP)                                                     \
  CCO_DEV int cco_sdma_post_wait_mem__##TAG(uint64_t dc, int peer, int qid, uint64_t win,         \
                                            uint64_t off, uint64_t value, int cmp, uint64_t mask, \
                                            int flags) {                                          \
    Sdma sdma{*AsDevComm(dc)};                                                                    \
    if (static_cast<uint32_t>(cmp) > static_cast<uint32_t>(ccoSdmaCmpGt)) __builtin_trap();       \
    SdmaWaitWithFlags(flags, [&](auto opt) {                                                      \
      sdma.postWaitMem<COOP, decltype(opt)::value>(                                               \
          peer, qid, AsWindow(win), off, static_cast<uint32_t>(value),                            \
          static_cast<ccoSdmaCmp>(cmp), static_cast<uint32_t>(mask));                             \
    });                                                                                           \
    return 0;                                                                                     \
  }
CCO_DEF_SDMA_POST_WAIT_MEM(thread, ccoCoopThread)
CCO_DEF_SDMA_POST_WAIT_MEM(warp, ccoCoopWarp)
CCO_DEF_SDMA_POST_WAIT_MEM(block, ccoCoopBlock)
#undef CCO_DEF_SDMA_POST_WAIT_MEM

// Park queue (peer, qid) until our signal slot (src lsa rank, sig_qid) holds
// `expected` or more. The engine compares 32 bits: `expected` must stay below 2^32.
#define CCO_DEF_SDMA_POST_WAIT_SIGNAL(TAG, COOP)                                           \
  CCO_DEV int cco_sdma_post_wait_signal__##TAG(uint64_t dc, int peer, int qid, int src,    \
                                               int sigQid, uint64_t expected, int flags) { \
    Sdma sdma{*AsDevComm(dc)};                                                             \
    SdmaWaitWithFlags(flags, [&](auto opt) {                                               \
      sdma.postWaitSignal<COOP, decltype(opt)::value>(peer, qid, src, sigQid, expected);   \
    });                                                                                    \
    return 0;                                                                              \
  }
CCO_DEF_SDMA_POST_WAIT_SIGNAL(thread, ccoCoopThread)
CCO_DEF_SDMA_POST_WAIT_SIGNAL(warp, ccoCoopWarp)
CCO_DEF_SDMA_POST_WAIT_SIGNAL(block, ccoCoopBlock)
#undef CCO_DEF_SDMA_POST_WAIT_SIGNAL

// One local src -> two destinations in one COPY packet. (peer, dW, dO) is the
// first destination and selects the queue; (peer2, dW2, dO2) the second.
#define CCO_DEF_SDMA_PUT_BROADCAST(TAG, COOP)                                                    \
  CCO_DEV int cco_sdma_put_broadcast__##TAG(uint64_t dc, int peer, uint64_t dW, uint64_t dO,     \
                                            int peer2, uint64_t dW2, uint64_t dO2, uint64_t sW,  \
                                            uint64_t sO, uint64_t n, int qid, int flags) {       \
    Sdma sdma{*AsDevComm(dc)};                                                                   \
    SdmaBroadcastWithFlags(flags, [&](auto local, auto remote, auto opt) {                       \
      sdma.putBroadcast<COOP, decltype(local)::value, decltype(remote)::value,                   \
                        decltype(opt)::value>(peer, AsWindow(dW), dO, peer2, AsWindow(dW2), dO2, \
                                              AsWindow(sW), sO, n, qid);                         \
    });                                                                                          \
    return 0;                                                                                    \
  }
CCO_DEF_SDMA_PUT_BROADCAST(thread, ccoCoopThread)
CCO_DEF_SDMA_PUT_BROADCAST(warp, ccoCoopWarp)
CCO_DEF_SDMA_PUT_BROADCAST(block, ccoCoopBlock)
#undef CCO_DEF_SDMA_PUT_BROADCAST

// Fused wait + put: ccoSdma::postWaitMemPutPtr (POLL_REGMEM, COPY and its
// signals in one reservation, one doorbell). Thread scope only. `flags`:
// LOCAL_SIGNAL / REMOTE_SIGNAL / AGGREGATE; other bits trap, as does a bad cmp.
CCO_DEV int cco_sdma_post_wait_mem_put_ptr__thread(uint64_t dc, int peer, int qid, uint64_t win,
                                                   uint64_t off, uint64_t value, int cmp,
                                                   uint64_t mask, uint64_t dst, uint64_t src,
                                                   uint64_t n, int flags) {
  Sdma sdma{*AsDevComm(dc)};
  if (static_cast<uint32_t>(cmp) > static_cast<uint32_t>(ccoSdmaCmpGt)) __builtin_trap();
  const auto w = AsWindow(win);
  void* d = reinterpret_cast<void*>(dst);
  void* s = reinterpret_cast<void*>(src);
  const auto c = static_cast<ccoSdmaCmp>(cmp);
  const auto v = static_cast<uint32_t>(value), m = static_cast<uint32_t>(mask);
  SdmaBroadcastWithFlags(flags, [&](auto local, auto remote, auto opt) {
    sdma.postWaitMemPutPtr<decltype(local)::value, decltype(remote)::value, decltype(opt)::value>(
        peer, qid, w, off, v, c, m, d, s, n);
  });
  return 0;
}

// ── Compute-communication fusion hooks: GEMM + all-reduce scatter ──
// What kernels_fused*.py copy into every fused GEMM -- the tile order and the
// epilogue tail -- written once. A kernel in any language that links this
// bitcode (FlyDSL, Triton, Gluon, HIP) attaches by calling:
//
//   cco_fusion_ar_tile_m / _tile_n
//       The destination-rotated, chunk-major walk: linear block id ->
//       (block_m, block_n). Every link starts streaming in the first
//       1/(chunks * world) of the GEMM. Pure; any thread may call.
//   cco_fusion_ar_tile_done (below, after the payload segments)
//       Block-cooperative: every thread of the workgroup calls it, with the
//       same arguments, after issuing its stores of the tile's C into this
//       rank's input region. It retires the stores (s_waitcnt vmcnt(0) +
//       s_barrier); thread 0 counts the tile on its (dest, chunk) counter; the
//       block that completes a chunk puts it into dest's recv slot, behind the
//       per-destination submit lock when a destination has several chunks.
//       A closing barrier keeps the block together, as the FlyDSL tail does.
//
// Layout, counters and locks are kernels_fused_bf16.py's (ArConfig). The
// scalars come in as arguments, so a caller with compile-time values gets them
// folded after inlining. Counters are never reset: "last tile of this chunk,
// this epoch" is a modulo test, which keeps graph replay correct.
CCO_DEV int cco_fusion_ar_tile_m(int linear, int nBlocks, int ws, int rank, int mTilesPerPeer) {
  const int rest = linear / nBlocks;
  const int tileI = rest / ws;
  const int destI = (rest % ws + rank) % ws;
  return destI * mTilesPerPeer + tileI;
}

CCO_DEV int cco_fusion_ar_tile_n(int linear, int nBlocks) { return linear % nBlocks; }

// ── Fusion hooks: the other fused ops ──
// The same contract as the all-reduce's, for the other four fused GEMM +
// collective ops. Each hook is the protocol body a kernel used to carry inline;
// the kernel keeps the call site.
//   block-cooperative  every thread of the workgroup calls it, same arguments
//   wave-level         the threads that call it each run it; no barrier inside
// Memory semantics follow the FlyDSL helpers they replace (signals.py):
// signal stores relaxed at system scope, signal loads relaxed at agent scope,
// rank-local slots volatile.
namespace {
// A window's base and the byte stride between peers. They do not change while
// the window exists. Every hook but the gates reads them once, at its entry, and
// computes its addresses from the registers. That puts the read before the
// tails' FusionRetire and system fence, whose acquire half would otherwise turn
// it into a miss on each block's critical path. The kernels these hooks replaced
// read them before their main loop (cco.CachedWindow). The loads go through
// AsWindowGlobal, so they are global loads (vmcnt only), not flat loads (vmcnt
// and lgkmcnt).
struct FusionWin {
  uint64_t base;
  uint64_t stride;
};
__device__ __attribute__((always_inline)) inline FusionWin FusionLoadWin(uint64_t win) {
  const ccoWindowGlobalPtr w = AsWindowGlobal(win);
  return {reinterpret_cast<uint64_t>(w->winBase), static_cast<uint64_t>(w->stride4G) << 32};
}
__device__ __attribute__((always_inline)) inline uint64_t FusionAddr(const FusionWin& w, int peer,
                                                                     uint64_t off) {
  return w.base + static_cast<uint64_t>(peer) * w.stride + off;
}
// The gates (agg_wait_tile, a2ag_wait_band, a2ag_wait_tile) read the window
// through a generic pointer (flat loads) where they use it. They run on the
// consumer GEMM's A-load path, and there FusionWin measured slower: with it,
// a2a_gemm at P=8, M=8192, 8 chunks, wait="segment" (a2ag_wait_band) took about
// 0.8% longer than with this read, in two A/B runs on 8x MI355X. The cause was
// not established.
__device__ __attribute__((always_inline)) inline uint64_t FusionAddrGeneric(uint64_t win, int peer,
                                                                            uint64_t off) {
  ccoWindowDevice* w = AsWindow(win);
  return reinterpret_cast<uint64_t>(w->winBase) +
         static_cast<uint64_t>(peer) * (static_cast<uint64_t>(w->stride4G) << 32) + off;
}
__device__ __attribute__((always_inline)) inline uint32_t FusionLocalLoad(uint64_t addr) {
  return *reinterpret_cast<volatile uint32_t*>(addr);
}
__device__ __attribute__((always_inline)) inline uint32_t FusionSignalLoad(uint64_t addr) {
  return __hip_atomic_load(reinterpret_cast<uint32_t*>(addr), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __attribute__((always_inline)) inline void FusionSignalStore(uint64_t addr, uint32_t v) {
  __hip_atomic_store(reinterpret_cast<uint32_t*>(addr), v, __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
}
// gemm_ag / gemm_a2a credit and gemm_ar's _spin_until: unsigned, so a wrapped
// counter still terminates.
__device__ __attribute__((always_inline)) inline void FusionSpinUntil(uint64_t addr,
                                                                      uint32_t target) {
  while (FusionSignalLoad(addr) < target) {
  }
}
// ag_gemm / a2a_gemm _spin_reach: (int32)(cur - target) < 0, across the wrap.
__device__ __attribute__((always_inline)) inline void FusionSpinReach(uint64_t addr,
                                                                      uint32_t target) {
  while (static_cast<int32_t>(FusionSignalLoad(addr) - target) < 0) {
  }
}
__device__ __attribute__((always_inline)) inline void FusionRetire() {
  asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
}
// A tile counter's increment at the ordering the kernel asks for (gemm_ar's
// atomic_order, gemm_a2a's ctr_order): 0 relaxed, 1 acquire, 2 release,
// 3 acq_rel; agent scope. Returns the value before the add.
__device__ __attribute__((always_inline)) inline uint32_t FusionCount(uint32_t* ctr, int order) {
  switch (order) {
    case 0:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    case 1:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    case 2:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    default:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  }
}
// A timeline stamp: the 100 MHz s_memrealtime clock, stored (volatile) at u64
// slot `slot` of the stamp region at `base` (gemm_a2a's timeline.stamp).
__device__ __attribute__((always_inline)) inline void FusionStamp(uint64_t base, int slot) {
  *reinterpret_cast<volatile uint64_t*>(base + static_cast<uint64_t>(slot) * 8) =
      __builtin_amdgcn_s_memrealtime();
}
}  // namespace

// ── Fusion payload segments ──
// What a fused op's put moves, as data the hooks do not interpret: up to two
// segments per transfer, the data and (optionally) its scales. A segment of
// chunk c to peer p moves `width` bytes x `height` rows, row pitch `pitch`,
// from src + p*srcPeer + c*chunk to dst + c*chunk (window offsets). One row
// (height <= 1) is a plain put; more rows a 2D put, for a payload strided in
// memory -- K-block-major blockscale / mxfp8 scales, where a row band's scales
// are one run per K block. width 0 means "no segment". So the same hook moves
// bf16 C, fp8 C plus its scales, ptpc rows plus their per-row scales, or a
// blockscale band, and a new format is a new description, not a new hook.
// Across the FFI each segment is seven uint64: src, srcPeer, dst, chunk,
// width, height, pitch.
#define CCO_FUSION_SEG_PARAMS(n)                                                        \
  uint64_t s##n##Src, uint64_t s##n##SrcPeer, uint64_t s##n##Dst, uint64_t s##n##Chunk, \
      uint64_t s##n##Width, uint64_t s##n##Height, uint64_t s##n##Pitch
#define CCO_FUSION_SEG(n)                                                                    \
  FusionSeg {                                                                                \
    s##n##Src, s##n##SrcPeer, s##n##Dst, s##n##Chunk, s##n##Width, s##n##Height, s##n##Pitch \
  }
namespace {
struct FusionSeg {
  uint64_t src, srcPeer, dst, chunk, width, height, pitch;
};
// Put segment `s` of chunk `c` to `peer` on queue `q`, thread scope, with a
// trailing remote signal when `remote` (template args: coop, local signal,
// remote signal, flags).
template <bool Remote>
__device__ __attribute__((always_inline)) inline void FusionPutSeg(Sdma& sdma, uint64_t win,
                                                                   int peer, const FusionSeg& s,
                                                                   int c, int q) {
  const uint64_t src =
      s.src + static_cast<uint64_t>(peer) * s.srcPeer + static_cast<uint64_t>(c) * s.chunk;
  const uint64_t dst = s.dst + static_cast<uint64_t>(c) * s.chunk;
  if (s.height <= 1) {
    sdma.put<ccoCoopThread, false, Remote, ccoSdmaOptFlagsDefault>(peer, AsWindow(win), dst,
                                                                   AsWindow(win), src, s.width, q);
  } else {
    const uint32_t pitch = static_cast<uint32_t>(s.pitch);
    sdma.put2d<ccoCoopThread, false, Remote, ccoSdmaOptFlagsDefault>(
        peer, AsWindow(win), dst, pitch, AsWindow(win), src, pitch, static_cast<uint32_t>(s.width),
        static_cast<uint32_t>(s.height), q);
  }
}
// Both segments of chunk c to peer; only the last one carries the remote signal,
// so the receiver counts one signal per chunk and seeing it means all landed.
template <bool Remote>
__device__ __attribute__((always_inline)) inline void FusionPutChunk(Sdma& sdma, uint64_t win,
                                                                     int peer, const FusionSeg& a,
                                                                     const FusionSeg& b, int c,
                                                                     int q) {
  if (b.width == 0) {
    FusionPutSeg<Remote>(sdma, win, peer, a, c, q);
  } else {
    if (a.width != 0) FusionPutSeg<false>(sdma, win, peer, a, c, q);
    FusionPutSeg<Remote>(sdma, win, peer, b, c, q);
  }
}
}  // namespace

namespace {
// Post chunk `chunk` of destination `dest` (`rows` of its chunkRows rows) for
// cco_fusion_ar_tile_done: the pipe's turn, the submit lock, the segments
// (moved down a slot in the compact layout, shrunk with a short chunk), the
// pipe group's signal and count. Thread 0 of the completing block.
__device__ __attribute__((always_inline)) inline void FusionArPost(
    uint64_t dc, uint64_t win, uint64_t mine, int rank, int dest, int chunk, int chunks, int rows,
    int chunkRows, uint64_t lockOff, int queues, int pipeGroupChunks, uint64_t postedOff,
    uint64_t compactSkip, FusionSeg a, FusionSeg b) {
  uint32_t* lock = reinterpret_cast<uint32_t*>(mine + lockOff) + dest;
  uint32_t* posted = reinterpret_cast<uint32_t*>(mine + postedOff) + dest;
  if (pipeGroupChunks > 0) {
    // This chunk's turn: relaxed polls, one acquire after. The block elected
    // for an earlier chunk is already running, since the walk dispatches chunk
    // c's tiles before c+1's, and the wait comes before the submit lock.
    uint32_t cur = __hip_atomic_fetch_add(posted, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (cur % static_cast<uint32_t>(chunks) != static_cast<uint32_t>(chunk)) {
      __builtin_amdgcn_s_sleep(1);
      cur = __hip_atomic_fetch_add(posted, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __hip_atomic_fetch_add(posted, 0u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (chunks > 1) {
    // Test-and-set on the destination's submit lock: the elected blocks of one
    // destination's chunks must not reach its queue at once.
    while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u)
      __builtin_amdgcn_s_sleep(1);
  }
  if (compactSkip != 0 && rank > dest) {
    a.dst -= compactSkip;
    b.dst -= compactSkip;
  }
  if (rows != chunkRows) {
    // Both segments are per-row payloads, so they shrink in proportion.
    a.width = a.width / static_cast<uint64_t>(chunkRows) * static_cast<uint64_t>(rows);
    b.width = b.width / static_cast<uint64_t>(chunkRows) * static_cast<uint64_t>(rows);
  }
  Sdma sdma{*AsDevComm(dc)};
  if (pipeGroupChunks > 0 && (chunk + 1) % pipeGroupChunks == 0) {
    FusionPutChunk<true>(sdma, win, dest, a, b, chunk, dest % queues);
  } else {
    FusionPutChunk<false>(sdma, win, dest, a, b, chunk, dest % queues);
  }
  if (pipeGroupChunks > 0)
    __hip_atomic_fetch_add(posted, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace

// GEMM + all-reduce / reduce-scatter tail (gemm_ar, fp8 or bf16 C).
// Block-cooperative: every thread of the workgroup calls it, with the same
// arguments, after issuing its stores of row tile blockM's C into this rank's
// input region.
//
// Destination d owns rows [d * sliceRows, (d + 1) * sliceRows) of C, cut into
// chunks of chunkRows = mTilesPerChunk * blockRows rows, the last one possibly
// short (gemm_ar's chunk_bands). The tile counts on the (d, c) counter of
// every chunk its rows touch, and a chunk expects every row tile touching it,
// times the nBlocks column tiles. When a slice is whole row tiles
// (sliceRows % blockRows == 0, every layout but gemm_ar's relaxed_rows) a tile
// touches exactly one chunk, and with constant arguments both loops fold to it.
// The hook is keyed by the tile, so the walk is the caller's choice.
//
// The block whose arrival completes a chunk puts it into d's recv slot:
// segment 0 (C) and optionally segment 1 (the fp8 wire's scales), on queue
// d % queues, behind d's submit lock when d has several chunks. Counters are
// never reset: "last tile of this chunk, this epoch" is a modulo test, which
// keeps graph replay correct.
//
//   ctrOrder         the counter's ordering (FusionCount; gemm_ar's
//                    atomic_order, 3 = acq_rel by default, whose release half
//                    publishes the C stores to the copy engine).
//   pipeGroupChunks  > 0 is gemm_ar's pipe_groups: d's chunks are posted in
//                    chunk order (the elected block waits until d's posted
//                    count, at postedOff, is at its chunk mod chunks), the last
//                    chunk of every group of pipeGroupChunks carries a remote
//                    signal, which the pipelined reduce waits on, and each post
//                    counts itself (release). The queue is FIFO, so the signal
//                    also means every earlier chunk of d has landed. It needs a
//                    chunk-major walk, so whole-tile slices.
//   compactSkip      the compact recv layout's slot stride: a peer keeps no
//                    slot for itself, so for d below this rank the segments
//                    land one slot lower.
CCO_DEV int cco_fusion_ar_tile_done(uint64_t dc, uint64_t win, int blockM, int rank, int m,
                                    int sliceRows, int blockRows, int nBlocks, int mTilesPerChunk,
                                    int chunks, uint64_t counterOff, uint64_t lockOff, int queues,
                                    int emitPut, int ctrOrder, int pipeGroupChunks,
                                    uint64_t postedOff, uint64_t compactSkip,
                                    CCO_FUSION_SEG_PARAMS(0), CCO_FUSION_SEG_PARAMS(1)) {
  const FusionWin fw = FusionLoadWin(win);
  // Retire this wave's stores, then agree block-wide that every wave has. The
  // memory clobber keeps a caller's compiler from sinking a C store past it.
  FusionRetire();
  if (threadIdx.x == 0) {
    const uint64_t mine = FusionAddr(fw, rank, 0);
    const bool whole = sliceRows % blockRows == 0;
    const int chunkRows = mTilesPerChunk * blockRows;
    const int rowLo = blockM * blockRows;
    const int rowEnd = rowLo + blockRows;
    const int rowHi = rowEnd < m ? rowEnd : m;
    const int destLo = rowLo / sliceRows;
    const int destHi = whole ? destLo : (rowHi - 1) / sliceRows;
    for (int dest = destLo; dest <= destHi; ++dest) {
      const int lo = rowLo - dest * sliceRows;
      const int hi = rowHi - dest * sliceRows;
      const int localLo = lo > 0 ? lo : 0;
      const int localHi = hi < sliceRows ? hi : sliceRows;
      const int chunkLo = localLo / chunkRows;
      const int chunkHi = whole ? chunkLo : (localHi - 1) / chunkRows;
      for (int chunk = chunkLo; chunk <= chunkHi; ++chunk) {
        // The chunk's rows of d's slice, and the row tiles of C touching them.
        const int segLo = chunk * chunkRows;
        const int segEnd = segLo + chunkRows;
        const int segHi = segEnd < sliceRows ? segEnd : sliceRows;
        const int tileLo = (dest * sliceRows + segLo) / blockRows;
        const int tileHi = (dest * sliceRows + segHi + blockRows - 1) / blockRows;
        const uint32_t expected = static_cast<uint32_t>((tileHi - tileLo) * nBlocks);
        uint32_t* ctr = reinterpret_cast<uint32_t*>(mine + counterOff) + (dest * chunks + chunk);
        const uint32_t seq = FusionCount(ctr, ctrOrder) + 1u;
        if (seq % expected == 0u && emitPut && dest != rank) {
          FusionArPost(dc, win, mine, rank, dest, chunk, chunks, segHi - segLo, chunkRows, lockOff,
                       queues, pipeGroupChunks, postedOff, compactSkip, CCO_FUSION_SEG(0),
                       CCO_FUSION_SEG(1));
        }
      }
    }
  }
  __syncthreads();
  return 0;
}

// Row-major tile walk (gemm_ag: a tile belongs to every peer, so the plain order
// is already chunk-major).
CCO_DEV int cco_fusion_rowmajor_tile_m(int linear, int nBlocks) { return linear / nBlocks; }
CCO_DEV int cco_fusion_rowmajor_tile_n(int linear, int nBlocks) { return linear % nBlocks; }

// Recv-reuse credit (gemm_ag, gemm_a2a _credit.py). Block-cooperative, at kernel
// entry: returns this call's epoch (finished-call count + 1); block 0's lanes
// 0..ws-1 but rank post it into every peer's credit slot for this rank.
CCO_DEV int cco_fusion_credit_begin(uint64_t win, int rank, int ws, uint64_t creditOff,
                                    uint64_t flagOff) {
  const FusionWin fw = FusionLoadWin(win);
  const uint32_t e = FusionLocalLoad(FusionAddr(fw, rank, flagOff)) + 1u;
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank)
    FusionSignalStore(FusionAddr(fw, tid, creditOff + static_cast<uint64_t>(rank) * 4), e);
  return static_cast<int>(e);
}

// GEMM + all-gather tail (gemm_ag, post="lanes"). Block-cooperative, after the
// tile's C stores into this rank's own recv slot. The stores are published by
// the producer fence (fence: 0 none, 1 leader -- thread 0's system fence, one
// writeback for the block -- 2 all, every lane's, 3 release, thread 0's
// system-scope release). Then a broadcast: lane j of every block counts the
// tile for destination rank+1+j on counter (chunk, j); the lane whose arrival
// completes the chunk resets the counter, waits for the destination's credit,
// and pushes the chunk on queue chunk % queues (no submit lock: the lanes
// retire in lockstep). The tail is keyed by the tile, so the walk is the
// caller's.
//
// serial != 0 is post="serial": thread 0 alone counts on (chunk, 0) and the
// block completing the chunk waits for every peer's credit, takes the one
// submit lock at lockOff (chunks > 1) and pushes the chunk to the peers back to
// back, peer d on queue d % queues.
CCO_DEV int cco_fusion_ag_tile_done(uint64_t dc, uint64_t win, int blockM, int rank, int ws,
                                    int mTilesPerChunk, int tilesPerChunk, uint64_t chunkBytes,
                                    uint64_t recvOff, uint64_t counterOff, uint64_t creditOff,
                                    int queues, int epoch, int credit, int emitPut, int fence,
                                    int serial, int chunks, uint64_t lockOff) {
  const FusionWin fw = FusionLoadWin(win);
  FusionRetire();
  if (fence == 2) {
    __threadfence_system();
  } else if (threadIdx.x == 0) {
    if (fence == 1) __threadfence_system();
    if (fence == 3) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
  }
  const int chunk = blockM / mTilesPerChunk;
  const uint64_t off = static_cast<uint64_t>(chunk) * chunkBytes;
  const int j = threadIdx.x;
  if (serial) {
    if (j == 0) {
      uint32_t* ctr = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + chunk * ws;
      const uint32_t seq =
          __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (seq == static_cast<uint32_t>(tilesPerChunk)) {
        __hip_atomic_fetch_add(ctr, 0u - static_cast<uint32_t>(tilesPerChunk), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        if (emitPut) {
          if (credit) {
            for (int jj = 0; jj < ws - 1; ++jj)
              FusionSpinUntil(
                  FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>((rank + 1 + jj) % ws) * 4,
                  static_cast<uint32_t>(epoch));
          }
          uint32_t* lock = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, lockOff));
          if (chunks > 1) {
            while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) !=
                   0u)
              __builtin_amdgcn_s_sleep(1);
          }
          Sdma sdma{*AsDevComm(dc)};
          for (int jj = 0; jj < ws - 1; ++jj) {
            const int d = (rank + 1 + jj) % ws;
            sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
                d, AsWindow(win), recvOff + off, AsWindow(win), recvOff + off, chunkBytes,
                d % queues);
          }
          if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  } else if (j < ws - 1) {
    uint32_t* ctr =
        reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + (chunk * ws + j);
    const uint32_t seq =
        __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (seq == static_cast<uint32_t>(tilesPerChunk)) {
      __hip_atomic_fetch_add(ctr, 0u - static_cast<uint32_t>(tilesPerChunk), __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      if (emitPut) {
        const int d = (rank + 1 + j) % ws;
        if (credit)
          FusionSpinUntil(FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>(d) * 4,
                          static_cast<uint32_t>(epoch));
        Sdma sdma{*AsDevComm(dc)};
        sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
            d, AsWindow(win), recvOff + off, AsWindow(win), recvOff + off, chunkBytes,
            chunk % queues);
      }
    }
  }
  __syncthreads();
  return 0;
}
// GEMM + all-to-all tile walk (gemm_a2a, rotated): stripe tiles of a
// destination's shard, then the destination (rotated by rank), then the rest of
// the shard, then the row tile. A stripe of at least the shard is the unstriped
// (m, dest, n-in-shard) walk.
CCO_DEV int cco_fusion_a2a_tile_m(int linear, int nbp, int ws, int rank, int stripe) {
  const int s = stripe < nbp ? stripe : nbp;
  return linear / s / ws / (nbp / s);
}
CCO_DEV int cco_fusion_a2a_tile_n(int linear, int nbp, int ws, int rank, int stripe) {
  const int s = stripe < nbp ? stripe : nbp;
  const int rest = linear / s;
  const int nGrp = (rest / ws) % (nbp / s);
  return ((rest % ws + rank) % ws) * nbp + nGrp * s + linear % s;
}

// A host-built tile order (gemm_a2a's layout.boundary_schedule): slot `linear`
// of the u32 table at schedOff in this rank's window, coded block_m * n_blocks +
// block_n. Made wave-uniform, so the caller's tile indices stay scalar. Any
// thread may call it; the table is written before the launch.
CCO_DEV int cco_fusion_sched_code(uint64_t win, int rank, uint64_t schedOff, int linear) {
  const FusionWin fw = FusionLoadWin(win);
  const uint32_t v =
      FusionLocalLoad(FusionAddr(fw, rank, schedOff) + static_cast<uint64_t>(linear) * 4);
  return __builtin_amdgcn_readfirstlane(static_cast<int>(v));
}

namespace {
// A chunk plan: up to 16 chunks, each a run of row tiles; chunk i's size is the
// u16 at bits 16*(i%4) of word i/4 (mori.cco.device.fusion.chunk_plan_args).
__device__ __attribute__((always_inline)) inline int FusionPlanSize(uint64_t p0, uint64_t p1,
                                                                    uint64_t p2, uint64_t p3,
                                                                    int i) {
  const uint64_t w = i < 4 ? p0 : i < 8 ? p1 : i < 12 ? p2 : p3;
  return static_cast<int>((w >> (16 * (i & 3))) & 0xFFFFu);
}
}  // namespace

// GEMM + all-to-all tail over a chunk plan (gemm_a2a: even or uneven chunks --
// the GEMM's waves, or the order's). Block-cooperative, after the tile's C
// stores into destination dest's staging slab: thread 0 fences and counts the
// tile on (dest, chunk), relaxed or acq_rel (ctrAcqRel); the fence before it is
// the release either way, and the counting thread never reads the tiles. The
// block completing the chunk resets the counter, waits for dest's credit, and
// pushes the chunk's rows behind dest's submit lock. With constant arguments
// the plan lookup folds to a compare and select per boundary.
CCO_DEV int cco_fusion_a2a_tile_done(uint64_t dc, uint64_t win, int blockM, int blockN, int rank,
                                     int nbp, int chunks, uint64_t plan0, uint64_t plan1,
                                     uint64_t plan2, uint64_t plan3, uint64_t rowTileBytes,
                                     uint64_t recvOff, uint64_t stagingOff, uint64_t capSlabBytes,
                                     uint64_t counterOff, uint64_t lockOff, uint64_t creditOff,
                                     uint64_t flagOff, int queues, int credit, int emitPut,
                                     int ctrAcqRel, uint64_t stampOff, int stampGrid,
                                     int stampChunk0) {
  const FusionWin fw = FusionLoadWin(win);
  FusionRetire();
  if (threadIdx.x == 0) {
    __threadfence_system();
    // The timeline (stampOff != 0, gemm_a2a's stamp_off): the tail's entry at
    // slot block + stampGrid, and a posting chunk's three moments -- before the
    // credit, holding the lock, put issued -- from slot stampChunk0 + 3 *
    // (dest * chunks + chunk).
    const uint64_t stamps = stampOff ? FusionAddr(fw, rank, stampOff) : 0;
    if (stampOff) FusionStamp(stamps, static_cast<int>(blockIdx.x) + stampGrid);
    const int dest = blockN / nbp;
    int chunk = 0, cRows = FusionPlanSize(plan0, plan1, plan2, plan3, 0), cStart = 0;
    int next = cRows;
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      if (i >= chunks) break;
      const int size = FusionPlanSize(plan0, plan1, plan2, plan3, i);
      if (blockM >= next) {
        chunk = i;
        cRows = size;
        cStart = next;
      }
      next += size;
    }
    const uint32_t cTiles = static_cast<uint32_t>(cRows * nbp);
    uint32_t* ctr =
        reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + (dest * chunks + chunk);
    const uint32_t seq =
        (ctrAcqRel ? __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                   : __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) +
        1u;
    if (seq == cTiles) {
      __hip_atomic_fetch_add(ctr, 0u - cTiles, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (emitPut && dest != rank) {
        const uint64_t off = static_cast<uint64_t>(cStart) * rowTileBytes;
        const uint64_t bytes = static_cast<uint64_t>(cRows) * rowTileBytes;
        uint32_t* lock = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, lockOff)) + dest;
        const int ts = stampChunk0 + (dest * chunks + chunk) * 3;
        if (stampOff) FusionStamp(stamps, ts);
        if (credit) {
          const uint32_t e = FusionLocalLoad(FusionAddr(fw, rank, flagOff)) + 1u;
          FusionSpinUntil(FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>(dest) * 4, e);
        }
        if (chunks > 1) {
          while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u)
            __builtin_amdgcn_s_sleep(1);
        }
        if (stampOff) FusionStamp(stamps, ts + 1);
        Sdma sdma{*AsDevComm(dc)};
        sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
            dest, AsWindow(win), recvOff + off, AsWindow(win),
            stagingOff + static_cast<uint64_t>(dest) * capSlabBytes + off, bytes, dest % queues);
        if (stampOff) FusionStamp(stamps, ts + 2);
        if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
  __syncthreads();
  return 0;
}

// All-gather + GEMM (ag_gemm), the consumer side.
// This call's epoch: the local counter + 1. Any thread.
CCO_DEV int cco_fusion_agg_epoch(uint64_t win, int rank, uint64_t epochOff) {
  const FusionWin fw = FusionLoadWin(win);
  return static_cast<int>(FusionLocalLoad(FusionAddr(fw, rank, epochOff)) + 1u);
}
// The poster. Block-cooperative (only block 0's lanes 0..ws-1 but rank act):
// lane p pushes this rank's payload to peer p band by band -- the band's
// segments (rows, then scales), quiet, fence, then the band's arrival flag
// into p, system scope.
CCO_DEV int cco_fusion_agg_post(uint64_t dc, uint64_t win, int rank, int ws, int epoch, int chunks,
                                uint64_t flagOff, int maxChunks, int queues,
                                CCO_FUSION_SEG_PARAMS(0), CCO_FUSION_SEG_PARAMS(1)) {
  const FusionWin fw = FusionLoadWin(win);
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    __threadfence_system();  // the caller wrote the rows with an ordinary kernel
    Sdma sdma{*AsDevComm(dc)};
    const int q = tid % queues;
    const uint64_t flags = FusionAddr(fw, tid, flagOff);
    for (int c = 0; c < chunks; ++c) {
      FusionPutChunk<false>(sdma, win, tid, CCO_FUSION_SEG(0), CCO_FUSION_SEG(1), c, q);
      sdma.quietQueue(tid, q);
      __threadfence_system();
      FusionSignalStore(flags + static_cast<uint64_t>(rank * maxChunks + c) * 4,
                        static_cast<uint32_t>(epoch));
    }
  }
  return 0;
}
// Tile walk: this rank's own rows first (they never wait), then (chunk, source,
// row tile, column tile) with the source rotated by rank.
CCO_DEV int cco_fusion_agg_tile_m(int t, int localTiles, int nb, int mtpc, int ws, int rank,
                                  int mtLocal) {
  if (t < localTiles) return rank * mtLocal + t / nb;
  const int rest = (t - localTiles) / nb;
  const int k = rest / mtpc;
  const int src = (rank + 1 + k % (ws - 1)) % ws;
  return src * mtLocal + (k / (ws - 1)) * mtpc + rest % mtpc;
}
CCO_DEV int cco_fusion_agg_tile_n(int t, int localTiles, int nb) {
  return (t < localTiles ? t : t - localTiles) % nb;
}
// The gate. Block-cooperative, before the tile's first A load: row tile blockM
// belongs to source blockM / mtLocal; a tile of another rank has thread 0 spin
// until its band's flag reaches the epoch, then acquire; the block meets at a
// barrier either way. Keyed by the tile, so it serves any walk -- the hook's
// (own rows first) or a GEMM's own order.
CCO_DEV int cco_fusion_agg_wait_tile(uint64_t win, int rank, int epoch, int blockM, int mtLocal,
                                     int mtpc, uint64_t flagOff, int maxChunks) {
  const int src = blockM / mtLocal;
  if (src != rank && threadIdx.x == 0) {
    const int chunk = (blockM % mtLocal) / mtpc;
    FusionSpinReach(
        FusionAddrGeneric(win, rank, flagOff) + static_cast<uint64_t>(src * maxChunks + chunk) * 4,
        static_cast<uint32_t>(epoch));
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  __syncthreads();
  return 0;
}

// All-to-all + GEMM (a2a_gemm), the consumer side.
// The poster. Block-cooperative (block 0's lanes 0..ws-1 but rank): lane p
// pushes send[p] into p's recv[rank], one put per band, each with a trailing
// remote signal on the same queue (template args: coop, local signal,
// remote signal, flags); no quiet here (cco_fusion_a2ag_drain).
CCO_DEV int cco_fusion_a2ag_post(uint64_t dc, uint64_t win, int rank, int ws, int chunks,
                                 int queues, CCO_FUSION_SEG_PARAMS(0), CCO_FUSION_SEG_PARAMS(1)) {
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    __threadfence_system();  // the caller wrote send with an ordinary kernel
    Sdma sdma{*AsDevComm(dc)};
    const int q = tid % queues;
    for (int c = 0; c < chunks; ++c)
      FusionPutChunk<true>(sdma, win, tid, CCO_FUSION_SEG(0), CCO_FUSION_SEG(1), c, q);
  }
  return 0;
}
// Tile walk: row-major, rotated by one so block 0 takes the last tile (which
// waits for the last band anyway, so posting costs it nothing).
CCO_DEV int cco_fusion_a2ag_tile_m(int t, int tiles, int nb) {
  return ((t + tiles - 1) % tiles) / nb;
}
CCO_DEV int cco_fusion_a2ag_tile_n(int t, int tiles, int nb) {
  return ((t + tiles - 1) % tiles) % nb;
}
// The gate. Wave-level: every wave calls it before its first A load of a remote
// source's K segment. Spins until src's signal counter on queue qid reaches the
// snapshot + chunk + 1, then (acquire != 0) acquires.
CCO_DEV int cco_fusion_a2ag_wait_band(uint64_t dc, uint64_t win, int rank, int src, int chunk,
                                      int qid, uint64_t sigBaseOff, int acquire) {
  Sdma sdma{*AsDevComm(dc)};
  const uint32_t target =
      FusionLocalLoad(FusionAddrGeneric(win, rank, sigBaseOff + static_cast<uint64_t>(src) * 4)) +
      static_cast<uint32_t>(chunk) + 1u;
  FusionSpinReach(reinterpret_cast<uint64_t>(sdma.signalSlot(src, qid)), target);
  if (acquire) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return 0;
}
// The gate per tile (a2a_gemm's wait="tile"). Block-cooperative, before the
// tile's first A load: thread 0 waits for the tile's band from every peer, in
// the order rank+1 .. rank+ws-1, then (acquire != 0) acquires once; the block
// meets at a barrier.
CCO_DEV int cco_fusion_a2ag_wait_tile(uint64_t dc, uint64_t win, int rank, int ws, int chunk,
                                      int qid, uint64_t sigBaseOff, int acquire) {
  if (threadIdx.x == 0) {
    Sdma sdma{*AsDevComm(dc)};
    for (int j = 1; j < ws; ++j) {
      const int src = (rank + j) % ws;
      const uint32_t target = FusionLocalLoad(FusionAddrGeneric(
                                  win, rank, sigBaseOff + static_cast<uint64_t>(src) * 4)) +
                              static_cast<uint32_t>(chunk) + 1u;
      FusionSpinReach(reinterpret_cast<uint64_t>(sdma.signalSlot(src, qid)), target);
    }
    if (acquire) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  __syncthreads();
  return 0;
}
// The poster's deferred quiet, after block 0's own tile. Block-cooperative.
CCO_DEV int cco_fusion_a2ag_drain(uint64_t dc, int rank, int ws, int queues) {
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    Sdma sdma{*AsDevComm(dc)};
    sdma.quietQueue(tid, tid % queues);
  }
  return 0;
}
#endif  // BUILD_CCO_SDMA

// ── ccoDevComm field accessors ──
CCO_DEV int cco_devcomm_rank(uint64_t dc) { return AsDevComm(dc)->rank; }
CCO_DEV int cco_devcomm_world_size(uint64_t dc) { return AsDevComm(dc)->worldSize; }
CCO_DEV int cco_devcomm_lsa_rank(uint64_t dc) { return AsDevComm(dc)->lsaRank; }
CCO_DEV int cco_devcomm_lsa_size(uint64_t dc) { return AsDevComm(dc)->lsaSize; }

// ── GDA `flags` ──
// The GDA data path, signal and per-peer completion take a trailing `flags` word
// carrying the team `peer` is numbered in and, for put_value, the value's width;
// the doorbell mode is in the symbol name. Mirrored by GdaFlags in ops.py. The
// wrappers are inlined into the caller's kernel, so a compile-time constant
// `flags` folds the dispatch to one instantiation. Any other bit traps.
namespace {
// Bit 8 selects CCO_TEAM_GDA (peer is an index in the GDA team -- the node index
// on a RAIL connection) over CCO_TEAM_WORLD.
constexpr int kGdaFlagTeamGda = 1 << 8;
// Bits 12-15, put_value only: how many low bytes of the value to write, 1 to 8
// (C++'s putValue<T>); 0 is 8.
constexpr int kGdaFlagValueBytesShift = 12;
constexpr int kGdaFlagValueBytesMask = 0xF << kGdaFlagValueBytesShift;

// Calls fn(team), a std::integral_constant, for the team `flags` names.
template <typename Fn>
inline __device__ void GdaWithTeam(int flags, Fn&& fn) {
  if (flags & ~kGdaFlagTeamGda) __builtin_trap();  // unknown flag
  if (flags & kGdaFlagTeamGda) {
    fn(Const<ccoTeamMode, CCO_TEAM_GDA>{});
  } else {
    fn(Const<ccoTeamMode, CCO_TEAM_WORLD>{});
  }
}

// put_value's width in bytes, from `flags`; 0 is 8.
inline __device__ size_t GdaValueBytes(int flags) {
  const int bytes = (flags & kGdaFlagValueBytesMask) >> kGdaFlagValueBytesShift;
  return bytes ? bytes : 8;
}

// A flushAsync request in one scalar: qpIdx in the high half, postIdx (a 32-bit
// serial) in the low half.
inline __device__ uint64_t PackRequest(const ccoGdaRequest_t& req) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(req.qpIdx)) << 32) |
         static_cast<uint32_t>(req.postIdx);
}
inline __device__ ccoGdaRequest_t UnpackRequest(uint64_t packed) {
  ccoGdaRequest_t req{};
  req.qpIdx = static_cast<int>(packed >> 32);
  req.postIdx = static_cast<uint32_t>(packed);
  return req;
}
}  // namespace

// Doorbell modes as (symbol suffix, mode): the data path takes all three, the
// flushes the two that flush differently. X gets the caller's args first.
#define CCO_DOORBELL_LIST(X, ...)                    \
  X(__VA_ARGS__, , ccoGdaDoorbellImmediate)          \
  X(__VA_ARGS__, __deferred, ccoGdaDoorbellDeferred) \
  X(__VA_ARGS__, __caller_ordered, ccoGdaDoorbellCallerOrdered)
#define CCO_FLUSH_DOORBELL_LIST(X, ...)     \
  X(__VA_ARGS__, , ccoGdaDoorbellImmediate) \
  X(__VA_ARGS__, __caller_ordered, ccoGdaDoorbellCallerOrdered)

// ── GDA put: cco_gda_put__<tc>__<sig><doorbell> ──
#define CCO_DEF_PUT(TAG, TM, COOP, SIG, DB, MODE)                                                \
  CCO_DEV int cco_gda_put__##TAG##__##SIG##DB(uint64_t dc, int ctx, int peer, uint64_t dW,       \
                                              uint64_t dO, uint64_t sW, uint64_t sO, uint64_t n, \
                                              CCO_SIGP_##SIG, int flags) {                       \
    WithGda<MODE>(                                                                               \
        dc, ctx, CCO_GDA_FN(gda) {                                                               \
          GdaWithTeam(flags, [&](auto team) {                                                    \
            gda.template put<decltype(team)::value, TM, decltype(CCO_RA_##SIG), COOP>(           \
                peer, AsWindow(dW), dO, AsWindow(sW), sO, n, CCO_RA_##SIG, COOP{});              \
          });                                                                                    \
        });                                                                                      \
    return 0;                                                                                    \
  }
#define CCO_DEF_PUT_SIGS(TAG, TM, COOP)               \
  CCO_DOORBELL_LIST(CCO_DEF_PUT, TAG, TM, COOP, none) \
  CCO_DOORBELL_LIST(CCO_DEF_PUT, TAG, TM, COOP, inc)  \
  CCO_DOORBELL_LIST(CCO_DEF_PUT, TAG, TM, COOP, add)  \
  CCO_DOORBELL_LIST(CCO_DEF_PUT, TAG, TM, COOP, wadd)
CCO_TC_LIST(CCO_DEF_PUT_SIGS)
#undef CCO_DEF_PUT_SIGS
#undef CCO_DEF_PUT

// ── GDA put_value: cco_gda_put_value__<tc>__<sig><doorbell> ──
#define CCO_DEF_PUTV(TAG, TM, COOP, SIG, DB, MODE)                                               \
  CCO_DEV int cco_gda_put_value__##TAG##__##SIG##DB(uint64_t dc, int ctx, int peer, uint64_t dW, \
                                                    uint64_t dO, uint64_t value, CCO_SIGP_##SIG, \
                                                    int flags) {                                 \
    WithGda<MODE>(                                                                               \
        dc, ctx, CCO_GDA_FN(gda) {                                                               \
          GdaWithTeam(flags & ~kGdaFlagValueBytesMask, [&](auto team) {                          \
            gda.template putValue<decltype(team)::value, TM, uint64_t, decltype(CCO_RA_##SIG),   \
                                  COOP>(peer, AsWindow(dW), dO, value, CCO_RA_##SIG, COOP{},     \
                                        GdaValueBytes(flags));                                   \
          });                                                                                    \
        });                                                                                      \
    return 0;                                                                                    \
  }
#define CCO_DEF_PUTV_SIGS(TAG, TM, COOP)               \
  CCO_DOORBELL_LIST(CCO_DEF_PUTV, TAG, TM, COOP, none) \
  CCO_DOORBELL_LIST(CCO_DEF_PUTV, TAG, TM, COOP, inc)  \
  CCO_DOORBELL_LIST(CCO_DEF_PUTV, TAG, TM, COOP, add)  \
  CCO_DOORBELL_LIST(CCO_DEF_PUTV, TAG, TM, COOP, wadd)
CCO_TC_LIST(CCO_DEF_PUTV_SIGS)
#undef CCO_DEF_PUTV_SIGS
#undef CCO_DEF_PUTV

// ── GDA get (no remote action): cco_gda_get__<tc><doorbell> ──
#define CCO_DEF_GET(TAG, TM, COOP, DB, MODE)                                                   \
  CCO_DEV int cco_gda_get__##TAG##DB(uint64_t dc, int ctx, int peer, uint64_t rW, uint64_t rO, \
                                     uint64_t lW, uint64_t lO, uint64_t n, int flags) {        \
    WithGda<MODE>(                                                                             \
        dc, ctx, CCO_GDA_FN(gda) {                                                             \
          GdaWithTeam(flags, [&](auto team) {                                                  \
            gda.template get<decltype(team)::value, TM, COOP>(peer, AsWindow(rW), rO,          \
                                                              AsWindow(lW), lO, n, COOP{});    \
          });                                                                                  \
        });                                                                                    \
    return 0;                                                                                  \
  }
#define CCO_DEF_GET_MODES(TAG, TM, COOP) CCO_DOORBELL_LIST(CCO_DEF_GET, TAG, TM, COOP)
CCO_TC_LIST(CCO_DEF_GET_MODES)
#undef CCO_DEF_GET_MODES
#undef CCO_DEF_GET

// ── GDA signal (inc/add/wadd): cco_gda_signal__<coop>__<sig> ──
// A signal always rings, so it has no doorbell suffix (Immediate handle).
#define CCO_DEF_SIGNAL(TAG, COOP, SIG)                                                       \
  CCO_DEV int cco_gda_signal__##TAG##__##SIG(uint64_t dc, int ctx, int peer, CCO_SIGP_##SIG, \
                                             int flags) {                                    \
    WithGda<ccoGdaDoorbellImmediate>(                                                        \
        dc, ctx, CCO_GDA_FN(gda) {                                                           \
          GdaWithTeam(flags, [&](auto team) {                                                \
            gda.template signal<decltype(team)::value>(peer, CCO_RA_##SIG, COOP{});          \
          });                                                                                \
        });                                                                                  \
    return 0;                                                                                \
  }
#define CCO_DEF_SIGNAL_SIGS(TAG, COOP) \
  CCO_DEF_SIGNAL(TAG, COOP, inc)       \
  CCO_DEF_SIGNAL(TAG, COOP, add)       \
  CCO_DEF_SIGNAL(TAG, COOP, wadd)
CCO_COOP_LIST(CCO_DEF_SIGNAL_SIGS)
#undef CCO_DEF_SIGNAL_SIGS
#undef CCO_DEF_SIGNAL

// ── signal slot local ops (no template axis) ──
CCO_DEV uint64_t cco_gda_read_signal(uint64_t dc, int ctx, int sigId, int bits) {
  uint64_t value = 0;
  WithGda<ccoGdaDoorbellImmediate>(
      dc, ctx, CCO_GDA_FN(gda) { value = gda.readSignal(AsSig(sigId), bits); });
  return value;
}

CCO_DEV int cco_gda_reset_signal(uint64_t dc, int ctx, int sigId) {
  WithGda<ccoGdaDoorbellImmediate>(dc, ctx, CCO_GDA_FN(gda) { gda.resetSignal(AsSig(sigId)); });
  return 0;
}

// ── GDA wait_signal: cco_gda_wait_signal__<coop> ──
#define CCO_DEF_WAIT(TAG, COOP)                                                         \
  CCO_DEV int cco_gda_wait_signal__##TAG(uint64_t dc, int ctx, int sid, uint64_t least, \
                                         int bits) {                                    \
    WithGda<ccoGdaDoorbellImmediate>(                                                   \
        dc, ctx, CCO_GDA_FN(gda) { gda.waitSignal(AsSig(sid), least, COOP{}, bits); }); \
    return 0;                                                                           \
  }
CCO_COOP_LIST(CCO_DEF_WAIT)
#undef CCO_DEF_WAIT

// ── counter slot local ops (no template axis) ──
CCO_DEV uint64_t cco_gda_read_counter(uint64_t dc, int ctx, int cid, int bits) {
  uint64_t value = 0;
  WithGda<ccoGdaDoorbellImmediate>(
      dc, ctx, CCO_GDA_FN(gda) { value = gda.readCounter(AsCounter(cid), bits); });
  return value;
}

CCO_DEV int cco_gda_reset_counter(uint64_t dc, int ctx, int cid) {
  WithGda<ccoGdaDoorbellImmediate>(dc, ctx, CCO_GDA_FN(gda) { gda.resetCounter(AsCounter(cid)); });
  return 0;
}

// ── GDA wait_counter: cco_gda_wait_counter__<coop> ──
#define CCO_DEF_WAIT_COUNTER(TAG, COOP)                                                      \
  CCO_DEV int cco_gda_wait_counter__##TAG(uint64_t dc, int ctx, int cid, uint64_t least,     \
                                          int bits) {                                        \
    WithGda<ccoGdaDoorbellImmediate>(                                                        \
        dc, ctx, CCO_GDA_FN(gda) { gda.waitCounter(AsCounter(cid), least, COOP{}, bits); }); \
    return 0;                                                                                \
  }
CCO_COOP_LIST(CCO_DEF_WAIT_COUNTER)
#undef CCO_DEF_WAIT_COUNTER

// ── GDA team queries: ccoGda::rank / nRanks / resolveWorldPeer ──
CCO_DEV int cco_gda_rank(uint64_t dc) {
  int rank = 0;
  WithGda<ccoGdaDoorbellImmediate>(dc, 0, CCO_GDA_FN(gda) { rank = gda.rank; });
  return rank;
}

CCO_DEV int cco_gda_n_ranks(uint64_t dc) {
  int nRanks = 0;
  WithGda<ccoGdaDoorbellImmediate>(dc, 0, CCO_GDA_FN(gda) { nRanks = gda.nRanks; });
  return nRanks;
}

// `peer` as a world rank; `flags` names the team it is numbered in.
CCO_DEV int cco_gda_world_peer(uint64_t dc, int peer, int flags) {
  int world = -1;
  WithGda<ccoGdaDoorbellImmediate>(
      dc, 0, CCO_GDA_FN(gda) {
        GdaWithTeam(flags, [&](auto team) {
          world = gda.template resolveWorldPeer<decltype(team)::value>(peer);
        });
      });
  return world;
}

// ── GDA completion (>= warp): cco_gda_flush__<coop><doorbell> /
//    cco_gda_flush_peer__<coop><doorbell> ──
// The __caller_ordered flushes release CallerOrdered posts; the plain ones serve
// Immediate and Deferred posts. flush_peer's `flags` carries only the team.
#define CCO_DEF_FLUSH(TAG, COOP, DB, MODE)                                               \
  CCO_DEV int cco_gda_flush__##TAG##DB(uint64_t dc, int ctx) {                           \
    WithGda<MODE>(dc, ctx, CCO_GDA_FN(gda) { gda.flush(COOP{}); });                      \
    return 0;                                                                            \
  }                                                                                      \
  CCO_DEV int cco_gda_flush_peer__##TAG##DB(uint64_t dc, int ctx, int peer, int flags) { \
    WithGda<MODE>(                                                                       \
        dc, ctx, CCO_GDA_FN(gda) {                                                       \
          GdaWithTeam(flags, [&](auto team) {                                            \
            gda.template flush<decltype(team)::value, COOP>(peer, COOP{});               \
          });                                                                            \
        });                                                                              \
    return 0;                                                                            \
  }
CCO_FLUSH_DOORBELL_LIST(CCO_DEF_FLUSH, warp, ccoCoopWarp)
CCO_FLUSH_DOORBELL_LIST(CCO_DEF_FLUSH, block, ccoCoopBlock)
#undef CCO_DEF_FLUSH

// ── GDA counter (>= warp): cco_gda_counter__<coop><doorbell>, doorbell suffix as for flush ──
#define CCO_DEF_COUNTER(TAG, COOP, DB, MODE)                                                   \
  CCO_DEV int cco_gda_counter__##TAG##DB(uint64_t dc, int ctx, int cid) {                      \
    WithGda<MODE>(                                                                             \
        dc, ctx, CCO_GDA_FN(gda) { gda.counter(ccoGda_CounterInc{AsCounter(cid)}, COOP{}); }); \
    return 0;                                                                                  \
  }
CCO_FLUSH_DOORBELL_LIST(CCO_DEF_COUNTER, warp, ccoCoopWarp)
CCO_FLUSH_DOORBELL_LIST(CCO_DEF_COUNTER, block, ccoCoopBlock)
#undef CCO_DEF_COUNTER

// ── GDA split completion: cco_gda_flush_async__<coop><doorbell> / cco_gda_wait__<coop> ──
// flush_async rings `peer`'s QP up to its current reservation (deferred posts
// included) and returns a request; wait polls the CQ until that request has
// completed. Work can go between them. The request is one uint64 (PackRequest)
// and is only meaningful to wait() with the same dev_comm. Wait with the same
// coop: every lane holds the request for thread and warp scope, only thread 0
// for block scope, and a thread-scope request is one per lane.
#define CCO_DEF_FLUSH_ASYNC(TAG, COOP, DB, MODE)                                               \
  CCO_DEV uint64_t cco_gda_flush_async__##TAG##DB(uint64_t dc, int ctx, int peer, int flags) { \
    ccoGdaRequest_t req{};                                                                     \
    WithGda<MODE>(                                                                             \
        dc, ctx, CCO_GDA_FN(gda) {                                                             \
          GdaWithTeam(flags, [&](auto team) {                                                  \
            gda.template flushAsync<decltype(team)::value, COOP>(peer, &req, COOP{});          \
          });                                                                                  \
        });                                                                                    \
    uint64_t packed = PackRequest(req);                                                        \
    if constexpr (std::is_same_v<COOP, ccoCoopWarp>) packed = __shfl(packed, 0);               \
    return packed;                                                                             \
  }
#define CCO_DEF_FLUSH_ASYNC_MODES(TAG, COOP) CCO_FLUSH_DOORBELL_LIST(CCO_DEF_FLUSH_ASYNC, TAG, COOP)
CCO_COOP_LIST(CCO_DEF_FLUSH_ASYNC_MODES)
#undef CCO_DEF_FLUSH_ASYNC_MODES
#undef CCO_DEF_FLUSH_ASYNC

#define CCO_DEF_WAIT_REQUEST(TAG, COOP)                                                    \
  CCO_DEV int cco_gda_wait__##TAG(uint64_t dc, int ctx, uint64_t request) {                \
    ccoGdaRequest_t req = UnpackRequest(request);                                          \
    WithGda<ccoGdaDoorbellImmediate>(dc, ctx, CCO_GDA_FN(gda) { gda.wait(req, COOP{}); }); \
    return 0;                                                                              \
  }
CCO_COOP_LIST(CCO_DEF_WAIT_REQUEST)
#undef CCO_DEF_WAIT_REQUEST

#undef CCO_FLUSH_DOORBELL_LIST
#undef CCO_DOORBELL_LIST
#undef CCO_GDA_FN
