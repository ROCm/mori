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

// ---------------------------------------------------------------------------
//  One record per dispatch or combine: what the EP metrics and an expert balancer read.
//
//  No block waits for another, and no address is shared by all blocks at the end. That, not the
//  bytes written, is what in-kernel statistics cost (128 blocks adding to one word: 1-2 us).
//    - The kernel stores the per-peer counts it has anyway, with plain stores (EpCallSent,
//      EpCallRecv), and when each peer's signal came (EpCallAt).
//    - Whoever ends last leaves the clock: the warps known to (EpCallOver, EpCallEndNow), or a
//      sample of the blocks, each in its own slot (EpCallEnd).
//    - One warp of the NEXT call, while it has nothing else to do, puts it together (EpCall):
//      the end is the latest slot, the counts go into the cumulative totals, and the finished
//      record to host memory.
//  So a call shows on the host once the next one has started; the host completes the last one
//  itself, from the device block (EpTrafficStats).
//
//  Device block, 8-byte words, `n` = world size. Rows are padded to 64 words, so that a lane has
//  an index in every row:
//    header[64]
//    back[2n]                 what the last combine returns
//    total[op][2n]            cumulative, op 0 dispatch, 1 combine
//    wait[op][n]              cumulative: how long this rank, done with its own part, waited for
//                             each peer
//    open[handle][2n]         what the dispatch of a routing handle exchanged
//    end[op][128]             clocks of blocks that are done
//    at[op][n + 1]            4-byte words: when each peer's signal was seen and, last, when this
//                             rank's own part was out; 0 in a kernel that does not note it
//  The counts are sent[n], then recv[n].
//
//  A call may not store over what the call before it left before that is reported:
//    - a dispatch and a combine write different rows, and a combine is counted from what its
//      dispatch left in `open`;
//    - dispatches of different handles write different counts and ends, but the same `at`;
//    - a kernel that allows a dispatch right after a dispatch stores its counts, `at` and end
//      behind a barrier that the report is before.
//
//  Host mirror: the header's seq, calls and ticks, the totals and waits, at the same offsets, and
//  in place of the start the number of the last report begun.
//  Host ring: ringMask + 1 records of recWords 4-byte words:
//    0 seq + 1, 1 op, 2 tokens, 3 tag, 4-5 start, 6-7 end, 8.. sent[n], recv[n], at[n + 1]
//    (0: not noted), then the expert ids of a few tokens of a dispatch, 2 bytes each
//  Times are ticks of the device's wall clock; `at` its low 32 bits.
//
//  The FlyDSL kernels write the same (python/mori/ops/dispatch_combine_v2/_call_record_fx.py).
// ---------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>

namespace mori {
namespace moe {

enum EpCallHeader : int {
  kCallSeq = 0,  // calls begun
  kCallStart = 1,
  kCallOp = 2,      // of the last call: 0 dispatch, 1 combine
  kCallCalls = 3,   // [2]
  kCallTicks = 5,   // [2]
  kCallMirror = 7,  // host-set, to kCallGap
  kCallRing = 8,
  kCallRingMask = 9,
  kCallRecWords = 10,
  kCallGap = 11,    // a call this soon after the last end is timed from that end
  kCallOpen = 12,   // the routing handle of the last call; MegaMoE: the address of its counts
  kCallBegan = 13,  // when an earlier launch of this call started, 0 if none did
  kCallOver = 14,   // when every count of the last dispatch was in
  kCallHeaderWords = 15,
};
inline constexpr int kCallHandles = 128;
inline constexpr int kCallEndSlots = 128;     // of an op
inline constexpr int kCallRecCounts = 8;      // first count in a ring record
inline constexpr uint64_t kCallEarly = 1000;  // ticks

constexpr size_t EpCallRow(int n) { return (static_cast<size_t>(2) * n + 63) / 64 * 64; }
constexpr size_t EpCallBack(int) { return 64; }
constexpr size_t EpCallTotal(int op, int n) { return 64 + (1 + op) * EpCallRow(n); }
constexpr size_t EpCallWaited(int op, int n) { return 64 + 3 * EpCallRow(n) + op * n; }
constexpr size_t EpCallOpen(int handle, int n) { return 64 + (4 + handle) * EpCallRow(n); }
constexpr size_t EpCallEndAt(int op, int n) {
  return EpCallOpen(kCallHandles, n) + op * kCallEndSlots;
}
constexpr size_t EpCallSeenAt(int op, int n) {  // in 4-byte words
  return 2 * EpCallEndAt(2, n) + op * EpCallRow(n);
}
constexpr size_t EpCallWords(int n) { return EpCallSeenAt(2, n) / 2; }
constexpr size_t EpCallMirrorWords(int n) { return EpCallOpen(0, n); }
// 4-byte words of a ring record that has the ids of `samples` tokens; whole cache lines.
constexpr size_t EpCallRecordWords(int n, int topk, int samples) {
  return (static_cast<size_t>(kCallRecCounts) + 3 * n + 1 + (samples * topk + 1) / 2 + 15) / 16 *
         16;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define MORI_CALL_FN __device__ __forceinline__

#ifdef MORI_ENABLE_METRICS
extern "C" __attribute__((device)) unsigned long long __ockl_steadyctr_u64();
MORI_CALL_FN uint64_t EpCallClock() { return __ockl_steadyctr_u64(); }
#else
MORI_CALL_FN uint64_t EpCallClock() { return 0; }
#endif

template <typename T>
MORI_CALL_FN T EpCallLoad(const T* p) {  // issued here, waited for where it is used
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <typename T>
MORI_CALL_FN void EpCallStore(T* p, T v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Waits, in the lanes of one warp each with its own address, until `ready(*addr)`; `at`: when
// each saw it.
template <typename T, typename Pred>
MORI_CALL_FN T EpCallWait(const T* addr, Pred ready, uint32_t& at) {
  T got{};
  bool seen = false;
  do {
    if (!seen) {
      got = __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      seen = ready(got);
      if (seen) at = static_cast<uint32_t>(EpCallClock());
    }
  } while (__ballot(!seen) != 0);
  return got;
}
// The block that reports: the last, which has no token when there are fewer than blocks.
MORI_CALL_FN bool EpCallReporter() { return blockIdx.x == gridDim.x - 1; }

#ifdef MORI_ENABLE_METRICS
MORI_CALL_FN uint64_t EpCallLane(uint64_t v, int lane) {
  const uint32_t lo = __builtin_amdgcn_readlane(static_cast<uint32_t>(v), lane);
  const uint32_t hi = __builtin_amdgcn_readlane(static_cast<uint32_t>(v >> 32), lane);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// Dispatch: what this rank sent to `pe`, and got from it. Any one thread per pe.
MORI_CALL_FN void EpCallSent(uint64_t* b, int n, int handle, int pe, uint64_t tokens) {
  if (b != nullptr) EpCallStore(b + EpCallOpen(handle, n) + pe, tokens);
}
MORI_CALL_FN void EpCallRecv(uint64_t* b, int n, int handle, int pe, uint64_t tokens) {
  EpCallSent(b, n, handle, n + pe, tokens);
}
// The same for a count that comes in pieces, from many threads; on the row Report(true) zeroed.
// `now`: added when this returns, for a count that this launch reads.
MORI_CALL_FN void EpCallAdd(uint64_t* b, int n, int handle, int pe, uint64_t tokens,
                            bool now = false) {
  if (b == nullptr || tokens == 0) return;
  uint64_t* const slot = b + EpCallOpen(handle, n) + pe;
  if (!now) {
    (void)__hip_atomic_fetch_add(slot, tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return;
  }
  const uint32_t before = static_cast<uint32_t>(
      __hip_atomic_fetch_add(slot, tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
  asm volatile("" ::"v"(before) : "memory");
}
// When the signal of `pe` was seen; pe = n: when this rank's own went out.
MORI_CALL_FN void EpCallAt(uint64_t* b, int n, int op, int pe, uint32_t clock) {
  if (b == nullptr) return;
  EpCallStore(reinterpret_cast<uint32_t*>(b) + EpCallSeenAt(op, n) + pe, clock);
}
// The first launch of a call that a later one reports; one thread.
MORI_CALL_FN void EpCallBegin(uint64_t* b) {
  if (b != nullptr) EpCallStore(b + kCallBegan, EpCallClock());
}
// By the warps that may end last, one thread each with a slot of its own.
MORI_CALL_FN void EpCallEndNow(uint64_t* b, int n, int op, uint64_t clock, unsigned slot) {
  if (b != nullptr) EpCallStore(b + EpCallEndAt(op, n) + (slot & (kCallEndSlots - 1)), clock);
}
// A dispatch, by one thread once it has stored, or seen stored, every count. Also an end.
MORI_CALL_FN void EpCallOver(uint64_t* b, int n, int handle, uint64_t clock) {
  if (b == nullptr) return;
  EpCallEndNow(b, n, 0, clock, handle);
  EpCallStore(b + kCallOver, clock);
}

// First thing in the kernel body, in every thread; `reports`: one warp of the grid. Then
// Report() where that warp has nothing to do but wait; a second call does nothing. Load() as far
// ahead of it as there is work to overlap: behind the payload one round trip takes 5 us and more.
template <int kWave, int kTopk = 1, int kSamples = 0>
struct EpCall {
  static constexpr int kIds = kSamples * kTopk;
  static constexpr int kIdRows = (kIds + kWave - 1) / kWave;
  static constexpr int kEndRows = kCallEndSlots / kWave;  // of an op
  uint64_t* b;
  const int n, op, lane, tokens, tag, handle;
  const int* const tokenIndices;
  uint64_t t0;

  // What the arrays hold at `i`: this dispatch or the one a combine returns, the same swapped,
  // the last combine, the totals; and of the last call either way, when each peer was seen.
  struct Row {
    uint64_t open, swapped, back, total0, total1, waited0, waited1;
    uint32_t at0, at1;
  };
  bool loaded = false;
  uint64_t h, end[2 * kEndRows];
  Row row;
  uint32_t own[2];  // when this rank's own part of the last call was out
  uint32_t ids[kIdRows > 0 ? kIdRows : 1];

  MORI_CALL_FN EpCall(uint64_t* block, int worldSize, int theOp, int theTag, int theHandle,
                      int numTokens, const int* ids, bool reports, int laneId)
      : b(reports ? block : nullptr),
        n(worldSize),
        op(theOp),
        lane(laneId),
        tokens(numTokens),
        tag(theTag),
        handle(theHandle),
        tokenIndices(ids) {
    if (b != nullptr) t0 = EpCallClock();
  }

  MORI_CALL_FN Row LoadRow(int i) const {
    const uint64_t* const dispatch = b + EpCallOpen(handle, n);
    const uint32_t* const words = reinterpret_cast<const uint32_t*>(b);
    const int across = i < n ? i + n : (i < 2 * n ? i - n : 0);
    return {EpCallLoad(dispatch + i),
            op == 0 ? 0 : EpCallLoad(dispatch + across),
            EpCallLoad(b + EpCallBack(n) + i),
            EpCallLoad(b + EpCallTotal(0, n) + i),
            EpCallLoad(b + EpCallTotal(1, n) + i),
            EpCallLoad(b + EpCallWaited(0, n) + i),
            EpCallLoad(b + EpCallWaited(1, n) + i),
            EpCallLoad(words + EpCallSeenAt(0, n) + i),
            EpCallLoad(words + EpCallSeenAt(1, n) + i)};
  }

  // In a launch behind the first of its call: reports unless an earlier one did.
  MORI_CALL_FN void ReportOnce() {
    if (b == nullptr) return;
    if (EpCallLane(loaded ? h : EpCallLoad(b + lane), kCallBegan) == 0)
      b = nullptr;
    else
      Report();
  }

  // Issues every load of Report(), none waiting for another. A dispatch whose blocks may store
  // its counts before Report() calls Settle() before they can.
  MORI_CALL_FN void Load() {
    if (b == nullptr) return;
    loaded = true;
    h = EpCallLoad(b + lane);
#pragma unroll
    for (int r = 0; r < 2 * kEndRows; ++r)
      end[r] = EpCallLoad(b + EpCallEndAt(0, n) + r * kWave + lane);
    row = LoadRow(lane);
    for (int o = 0; o < 2; ++o)
      own[o] = EpCallLoad(reinterpret_cast<uint32_t*>(b) + EpCallSeenAt(o, n) + n);
    // Every (tokens / kSamples)-th token from a start that moves with the clock.
    if constexpr (kSamples > 0) {
      const unsigned count = static_cast<unsigned>(tokens);
      const unsigned step = count / kSamples > 0 ? count / kSamples : 1;
      const unsigned first = count == 0 ? 0 : (static_cast<unsigned>(t0) * 2654435761u) % step;
#pragma unroll
      for (int r = 0; r < kIdRows; ++r) {
        const int i = r * kWave + lane;
        const unsigned tok = first + static_cast<unsigned>(i / kTopk) * step;
        ids[r] = 0xffff;
        if (i < kIds && tok < count && tokenIndices != nullptr)
          ids[r] = static_cast<uint32_t>(
              EpCallLoad(tokenIndices + static_cast<size_t>(tok) * kTopk + i % kTopk));
      }
    }
  }

  // Waits for what Load() issued; with more peers than fit one row, reports.
  MORI_CALL_FN void Settle() {
    if (b == nullptr) return;
    if (2 * n > kWave) return Report();
    asm volatile("" ::"v"(row.open), "v"(row.at0), "v"(own[0]), "v"(end[0]) : "memory");
  }

  // `clears`: leave the row of this dispatch zeroed, for the EpCallAdd of its later launches.
  MORI_CALL_FN void Report(bool clears = false) {
    if (b == nullptr) return;
    if (!loaded) Load();
    const uint64_t seq = EpCallLane(h, kCallSeq), start = EpCallLane(h, kCallStart);
    const uint64_t began = EpCallLane(h, kCallBegan), gap = EpCallLane(h, kCallGap);
    const int was = static_cast<int>(EpCallLane(h, kCallOp)) & 1;
    const int prev = static_cast<int>(EpCallLane(h, kCallOpen));
    if (began != 0) t0 = began;
    // The latest end before this call: a block of this one may be done already.
    uint64_t last = 0;
#pragma unroll
    for (int r = 0; r < kEndRows; ++r) {
      const uint64_t x = was != 0 ? end[kEndRows + r] : end[r];
      if (x > last && x < t0) last = x;
    }
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
      const uint64_t x = __shfl_down(last, o);
      if (x > last) last = x;
    }
    last = EpCallLane(last, 0);
    const uint64_t took = last > start ? last - start : 0;
    // How long before the end `at` was, and whether that is in the call: noted, and not by this one
    // already. A block may see a signal a moment before the reporting one starts.
    const auto before = [&](uint32_t at) { return static_cast<uint32_t>(last) - at; };
    const auto within = [&](uint32_t at) {
      return at != 0 && took != 0 && before(at) <= took + kCallEarly;
    };
    uint64_t* const mirror = reinterpret_cast<uint64_t*>(EpCallLane(h, kCallMirror));
    uint32_t* const ring = reinterpret_cast<uint32_t*>(EpCallLane(h, kCallRing));
    const uint64_t mask = EpCallLane(h, kCallRingMask), words = EpCallLane(h, kCallRecWords);
    uint32_t* rec = ring + ((seq + mask) & mask) * words;  // of the last call
    const uint32_t ready = was != 0 ? own[1] : own[0];
    const int count = 2 * n;
    // The host trusts the mirror where this is what kCallSeq says: no report is under way.
    if (lane == 0) EpCallStore(mirror + kCallStart, seq + 1);
    for (int i = lane; i < count; i += kWave) {
      if (i != lane) row = LoadRow(i);
      uint64_t got = was != 0 ? row.back : row.open;
      if (was == 0 && prev != handle) got = EpCallLoad(b + EpCallOpen(prev, n) + i);
      if (seq != 0) {
        const uint64_t total = (was != 0 ? row.total1 : row.total0) + got;
        EpCallStore(b + EpCallTotal(was, n) + i, total);
        EpCallStore(mirror + EpCallTotal(was, n) + i, total);
        EpCallStore(rec + kCallRecCounts + i, static_cast<uint32_t>(got));
      }
      const uint32_t at = was != 0 ? row.at1 : row.at0;
      const bool noted = within(at);
      if (seq != 0 && i <= n) EpCallStore(rec + kCallRecCounts + count + i, noted ? at : 0u);
      if (seq != 0 && i < n && noted && within(ready) && before(ready) > before(at)) {
        const uint64_t waited = (was != 0 ? row.waited1 : row.waited0) + (at - ready);
        EpCallStore(b + EpCallWaited(was, n) + i, waited);
        EpCallStore(mirror + EpCallWaited(was, n) + i, waited);
      }
      // A combine returns what its dispatch exchanged, swapped.
      if (op != 0) EpCallStore(b + EpCallBack(n) + i, row.swapped);
      if (clears) EpCallStore(b + EpCallOpen(handle, n) + i, uint64_t{0});
    }
    if (seq != 0) {
      if (lane == kCallCalls + was) h += 1;
      if (lane == kCallTicks + was) h += took;
      if (lane >= kCallCalls && lane < kCallTicks + 2) {
        EpCallStore(b + lane, h);
        EpCallStore(mirror + lane, h);
      }
      if (lane < 2) EpCallStore(rec + 6 + lane, static_cast<uint32_t>(last >> (32 * lane)));
    }
    if (began != 0 && lane == kCallBegan) EpCallStore(b + lane, uint64_t{0});
    if (last != 0 && t0 - last < gap) t0 = last;
    rec = ring + (seq & mask) * words;
    if (lane < 6) {
      const uint32_t v = lane == 0   ? static_cast<uint32_t>(seq + 1)
                         : lane == 1 ? static_cast<uint32_t>(op)
                         : lane == 2 ? static_cast<uint32_t>(tokens)
                         : lane == 3 ? static_cast<uint32_t>(tag)
                         : lane == 4 ? static_cast<uint32_t>(t0)
                                     : static_cast<uint32_t>(t0 >> 32);
      EpCallStore(rec + lane, v);
    }
    if (lane < 3 || lane == kCallOpen) {
      EpCallStore(b + lane, lane == 0   ? seq + 1
                            : lane == 1 ? t0
                            : lane == 2 ? static_cast<uint64_t>(op)
                                        : static_cast<uint64_t>(handle));
    }
    if (lane == 0) EpCallStore(mirror + kCallSeq, seq + 1);
    if constexpr (kSamples > 0) {
      uint16_t* out = reinterpret_cast<uint16_t*>(rec + kCallRecCounts + count + n + 1);
#pragma unroll
      for (int r = 0; r < kIdRows; ++r) {
        const int i = r * kWave + lane;
        if (i < kIds) EpCallStore(out + i, static_cast<uint16_t>(ids[r]));
      }
    }
    b = nullptr;
  }
};

// In every thread, for the whole kernel body: on the way out one block in kEvery leaves the
// clock, and the last one, which reports and may have waits of its own. For kernels
// whose blocks end each on its own. Every thread of a block has to leave
// the body by the same return.
template <int kEvery = 8>
struct EpCallEnd {
  uint64_t* const b;
  const int n, op;
  MORI_CALL_FN EpCallEnd(uint64_t* block, int worldSize, int theOp)
      : b(block), n(worldSize), op(theOp) {}
  MORI_CALL_FN ~EpCallEnd() {  // everything here: nothing may stay in a register for the body
    const unsigned block = blockIdx.x;
    const bool lastOne = block == gridDim.x - 1;
    if (b == nullptr || !(block % kEvery == 0 || lastOne)) return;
    __builtin_amdgcn_s_barrier();
    const unsigned at = lastOne ? kCallEndSlots - 1 : block / kEvery & (kCallEndSlots - 1);
    if (threadIdx.x == 0) EpCallStore(b + EpCallEndAt(op, n) + at, EpCallClock());
  }
  EpCallEnd(const EpCallEnd&) = delete;
  EpCallEnd& operator=(const EpCallEnd&) = delete;
};
#else   // built without the metrics: what the kernels call, empty
MORI_CALL_FN void EpCallSent(uint64_t*, int, int, int, uint64_t) {}
MORI_CALL_FN void EpCallRecv(uint64_t*, int, int, int, uint64_t) {}
MORI_CALL_FN void EpCallAdd(uint64_t*, int, int, int, uint64_t, bool = false) {}
MORI_CALL_FN void EpCallAt(uint64_t*, int, int, int, uint32_t) {}
MORI_CALL_FN void EpCallBegin(uint64_t*) {}
MORI_CALL_FN void EpCallEndNow(uint64_t*, int, int, uint64_t, unsigned) {}
MORI_CALL_FN void EpCallOver(uint64_t*, int, int, uint64_t) {}
template <int kWave, int kTopk = 1, int kSamples = 0>
struct EpCall {
  MORI_CALL_FN EpCall(uint64_t*, int, int, int, int, int, const int*, bool, int) {}
  MORI_CALL_FN void ReportOnce() {}
  MORI_CALL_FN void Load() {}
  MORI_CALL_FN void Settle() {}
  MORI_CALL_FN void Report(bool = false) {}
};
template <int kEvery = 8>
struct EpCallEnd {
  MORI_CALL_FN EpCallEnd(uint64_t*, int, int) {}
};
#endif  // MORI_ENABLE_METRICS
#endif  // __HIPCC__ || __CUDACC__

}  // namespace moe
}  // namespace mori
