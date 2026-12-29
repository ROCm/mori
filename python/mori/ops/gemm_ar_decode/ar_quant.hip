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
// All-reduce of a BF16 [M, N] GEMM output + MXFP8 1x32 quant of the sum, for
// GemmAllReduceDecodeOp (op.py) on gfx950. One kernel per call, picked by M on the host:
//
//   arq_oneshot_n11  (M <= 6)     Lamport one-shot on an 11-bit wire
//   arq_twoshot_n11  (M <= 102)   Lamport two-shot on an 11-bit wire
//   arq_2stage_w     (M >= 103)   two-stage pull with a 12-bit all-gather wire
//
// The Lamport kernels follow aiter's lamportAllReduceWaveSplit and
// lamportAllReduceTwoShotWaveSplit (aiter 5405ee00, csrc/include/custom_all_reduce.cuh):
// push-only, the data is its own arrival flag, per-block rank-local round counters mod 3,
// triple-buffered inboxes, the buffer of round c+2 re-armed in round c. The two-stage pull
// follows aiter's cross_device_reduce_2stage with its start_sync / end_sync.
//
// The wires are narrower than BF16 (see enc11 and enc12), so y is not aiter's bits: it is
// within aiter's own tolerance gates. Every rank decodes the same bytes, so every rank's y
// is the same bytes. Sums run in fp32 in rank order.
//
// The quant is the image's aiter dynamic_mxfp8_quant (the Triton kernel), bit for bit:
//   scale byte = clamp(floor(log2(bits(amax) + 0x200000 & 0xff800000)) - 8, -127, 127) + 127
//   fp8 = x * v_exp_f32(-u), then v_cvt_scalef32_pk_fp8_f32 at scale 1.0.
// A 32-group is 4 consecutive 16-byte packs, i.e. 4 adjacent lanes of one wave.
//
// Host side: a plain C ABI for ctypes (no torch headers); streams are passed as integers.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

// Ranks: op.py passes -DNG=<world size>. It accepts 4 only (the measured configuration);
// the kernels themselves are written for any NG of 4 or 8.
#ifndef NG
#define NG 4
#endif
static_assert(NG == 4 || NG == 8, "ar_quant: 4 or 8 ranks");
constexpr int WS = 64;  // positions per block of the one-shot, one per lane of a wave64
constexpr int NBUF = 3;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef short v2s __attribute__((ext_vector_type(2)));

struct __attribute__((aligned(16))) Peers {
  void* p[NG];
};

__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  __bf16 b = (__bf16)f;
  return (uint32_t)__builtin_bit_cast(unsigned short, b);
}

// fp32 sum in rank order of NG packs, one rounding per element (W: the row width of s).
template <int W>
__device__ __forceinline__ u32x4 sum8(const u32x4 (*s)[W], int lane) {
  float acc[8];
  u32x4 v = s[0][lane];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[2 * j] = lo(v[j]);
    acc[2 * j + 1] = hi(v[j]);
  }
#pragma unroll
  for (int i = 1; i < NG; ++i) {
    v = s[i][lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[2 * j] = acc[2 * j] + lo(v[j]);
      acc[2 * j + 1] = acc[2 * j + 1] + hi(v[j]);
    }
  }
  u32x4 r;
#pragma unroll
  for (int j = 0; j < 4; ++j) r[j] = f2bf(acc[2 * j]) | (f2bf(acc[2 * j + 1]) << 16);
  return r;
}

// Quantise one pack per lane (wave-uniform call, every lane takes part in the shuffles).
// Writes 8 fp8 bytes at q8 (if active) and the group's scale byte at sc (lane % 4 == 0).
__device__ __forceinline__ void quant_pack(u32x4 v, bool active, uint2* q8, uint8_t* sc) {
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    amax = fmaxf(amax, fabsf(lo(v[j])));
    amax = fmaxf(amax, fabsf(hi(v[j])));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 1, WS));
  amax = fmaxf(amax, __shfl_xor(amax, 2, WS));
  const uint32_t ab = (__float_as_uint(amax) + 0x200000u) & 0xff800000u;
  float u = floorf(log2f(__uint_as_float(ab))) - 8.0f;
  u = fmaxf(-127.0f, fminf(u, 127.0f));
  const int byte = (int)u + 127;
  uint32_t w[2];
  // aiter's Triton _dynamic_mxfp8_quant_kernel as compiled in the image: qx = x * exp2(-u)
  // (v_exp_f32), then v_cvt_scalef32_pk_fp8_f32 with scale 1.0.
  const float inv = __builtin_amdgcn_exp2f(-u);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    v2s acc = {0, 0};
    acc = __builtin_amdgcn_cvt_scalef32_pk_fp8_f32(acc, lo(v[2 * h]) * inv, hi(v[2 * h]) * inv,
                                                   1.0f, false);
    acc = __builtin_amdgcn_cvt_scalef32_pk_fp8_f32(acc, lo(v[2 * h + 1]) * inv,
                                                   hi(v[2 * h + 1]) * inv, 1.0f, true);
    w[h] = __builtin_bit_cast(uint32_t, acc);
  }
  if (active) {
    *q8 = make_uint2(w[0], w[1]);
    if ((threadIdx.x & 3) == 0) *sc = (uint8_t)byte;
  }
}

// ---------------------------------------------------------------------------------------
// The 11-bit wire of the Lamport kernels. A pack's 8 values travel as one 12-byte unit:
// 8 fields of 11 bits, f = m + 1024 with m = rint(x * 2^(9 - fl)) clamped to [-1022, 1022], where
// fl is the biased exponent of the pack's amax minus 127 (so amax * 2^(9 - fl) is in [512, 1024)),
// then that biased exponent byte (0..254). Data stays its own flag: the inbox is armed with
// 0xFFFFFFFF dwords, and no unit dword can be all ones (dword 0 holds all of f0, dword 1 all of f3,
// dword 2 the exponent byte; f <= 2046 and the byte
// <= 254). Decoded values (11 significant bits) are summed in fp32 in rank order. Every rank
// decodes the same units, so every rank's y is the same bytes: the one-shot quantises its own term
// too; the two-shot's owner sums its own term exactly and decodes its own all-gather unit.
__device__ __forceinline__ void enc11(const float* x, uint32_t* w) {
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(x[k]));
  uint32_t eb = (__float_as_uint(amax) >> 23) & 0xffu;
  if (eb == 255u) eb = 254u;
  const int sh = 9 - ((int)eb - 127);
  uint32_t f[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float m = rintf(__builtin_amdgcn_ldexpf(x[k], sh));
    m = fmaxf(-1022.0f, fminf(m, 1022.0f));
    f[k] = (uint32_t)((int)m + 1024);
  }
  w[0] = f[0] | (f[1] << 11) | (f[2] << 22);
  w[1] = (f[2] >> 10) | (f[3] << 1) | (f[4] << 12) | (f[5] << 23);
  w[2] = (f[5] >> 9) | (f[6] << 2) | (f[7] << 13) | (eb << 24);
}

__device__ __forceinline__ void dec11(const uint32_t* w, float* x) {
  const int sh = (int)(w[2] >> 24) - 127 - 9;
  uint32_t f[8];
  f[0] = w[0] & 0x7ffu;
  f[1] = (w[0] >> 11) & 0x7ffu;
  f[2] = (w[0] >> 22) | ((w[1] & 1u) << 10);
  f[3] = (w[1] >> 1) & 0x7ffu;
  f[4] = (w[1] >> 12) & 0x7ffu;
  f[5] = (w[1] >> 23) | ((w[2] & 3u) << 9);
  f[6] = (w[2] >> 2) & 0x7ffu;
  f[7] = (w[2] >> 13) & 0x7ffu;
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] = __builtin_amdgcn_ldexpf((float)((int)f[k] - 1024), sh);
}

__device__ __forceinline__ void unpack8(u32x4 v, float* x) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[2 * j] = lo(v[j]);
    x[2 * j + 1] = hi(v[j]);
  }
}

__device__ __forceinline__ u32x4 pack8(const float* x) {
  u32x4 r;
#pragma unroll
  for (int j = 0; j < 4; ++j) r[j] = f2bf(x[2 * j]) | (f2bf(x[2 * j + 1]) << 16);
  return r;
}

__device__ __forceinline__ void store3(uint32_t* p, const uint32_t* w) {
  __builtin_nontemporal_store(w[0], p);
  __builtin_nontemporal_store(w[1], p + 1);
  __builtin_nontemporal_store(w[2], p + 2);
}

__device__ __forceinline__ void poll3(const uint32_t* p, uint32_t* w) {
  do {
    asm volatile("" ::: "memory");
    w[0] = __builtin_nontemporal_load(p);
    w[1] = __builtin_nontemporal_load(p + 1);
    w[2] = __builtin_nontemporal_load(p + 2);
  } while (w[0] == 0xffffffffu || w[1] == 0xffffffffu || w[2] == 0xffffffffu);
}

__device__ __forceinline__ void rearm3(uint32_t* p) {
  __builtin_nontemporal_store(0xffffffffu, p);
  __builtin_nontemporal_store(0xffffffffu, p + 1);
  __builtin_nontemporal_store(0xffffffffu, p + 2);
}

// One-shot. Inbox: [NBUF][NG src][max_packs] units of 12 bytes. Every wave reads its block's round
// counter itself, with no block barrier before the input load, so the counter's and the input's
// load latencies overlap (the counter is written once, by thread 0 at the end, after the block
// barrier every wave has passed).
__global__ void __launch_bounds__(NG* WS, 1)
    arq_oneshot_n11(const u32x4* __restrict__ input, u32x4* __restrict__ result,
                    uint2* __restrict__ q, uint8_t* __restrict__ qs, Peers peers,
                    uint32_t* __restrict__ rc, int rank, int num_packs, int64_t max_packs,
                    int per) {
  __shared__ uint32_t s_w[NG][WS][3];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / WS);
  const int lane = threadIdx.x % WS;
  const int pack = blockIdx.x * per + lane;
  const bool active = lane < per && pack < num_packs;
  u32x4 vin = {0u, 0u, 0u, 0u};
  const uint32_t round = __builtin_amdgcn_readfirstlane(rc[blockIdx.x]);
  if (active) vin = input[pack];
  const uint32_t rearm = (round + 2) % NBUF;
  const int64_t buffer_units = (int64_t)NG * max_packs;
  const int peer = (rank + wave) % NG;
  uint32_t* self_inbox = reinterpret_cast<uint32_t*>(peers.p[rank]);
  uint32_t* peer_inbox = reinterpret_cast<uint32_t*>(peers.p[peer]);
  if (active) {
    float x[8];
    uint32_t w[3];
    unpack8(vin, x);
    enc11(x, w);
    if (wave != 0) {
      store3(peer_inbox + 3 * (round * buffer_units + rank * max_packs + pack), w);
      poll3(self_inbox + 3 * (round * buffer_units + peer * max_packs + pack), w);
    }
    s_w[peer][lane][0] = w[0];
    s_w[peer][lane][1] = w[1];
    s_w[peer][lane][2] = w[2];
  }
  __syncthreads();
  if (wave != 0) {
    if (lane < per && pack < max_packs)
      rearm3(self_inbox + 3 * (rearm * buffer_units + peer * max_packs + pack));
  } else {
    u32x4 r = {0u, 0u, 0u, 0u};
    if (active) {
      float acc[8], x[8];
      dec11(s_w[0][lane], acc);
#pragma unroll
      for (int i = 1; i < NG; ++i) {
        dec11(s_w[i][lane], x);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = acc[k] + x[k];
      }
      r = pack8(acc);
      result[pack] = r;
    }
    quant_pack(r, active, q + pack, qs + (pack >> 2));
  }
  if (threadIdx.x == 0) rc[blockIdx.x] = (round + 1) % NBUF;
}

// Two-shot: one wave per peer, ppb positions per block. peers.p[i] is rank i's reduce-scatter inbox
// [NBUF][NG][max_part] of 12-byte units; its all-gather inbox follows at NBUF * NG * max_part
// units. The round counter is read as in the one-shot.
__global__ void __launch_bounds__(NG* WS, 1)
    arq_twoshot_n11(const u32x4* __restrict__ input, u32x4* __restrict__ result,
                    uint2* __restrict__ q, uint8_t* __restrict__ qs, Peers peers,
                    uint32_t* __restrict__ rc, int rank, int part, int64_t max_part, int ppb) {
  __shared__ float s_x[NG][8][WS];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / WS);
  const int lane = threadIdx.x % WS;
  const int peer = (rank + wave) % NG;
  const int pos = blockIdx.x * ppb + lane;
  const bool active = lane < ppb && pos < part;
  const int64_t idx = (int64_t)peer * part + pos;
  u32x4 vin = {0u, 0u, 0u, 0u};
  const uint32_t round = __builtin_amdgcn_readfirstlane(rc[blockIdx.x]);
  if (active) vin = input[idx];
  const uint32_t rearm = (round + 2) % NBUF;
  const int64_t buffer_units = (int64_t)NG * max_part;
  const int64_t inbox_units = NBUF * buffer_units;
  uint32_t* self_inbox = reinterpret_cast<uint32_t*>(peers.p[rank]);
  uint32_t* peer_inbox = reinterpret_cast<uint32_t*>(peers.p[peer]);
  const int64_t send_off = round * buffer_units + rank * max_part + pos;
  const int64_t recv_off = round * buffer_units + peer * max_part + pos;

  // reduce-scatter: own term exact, the peers' terms through the wire
  if (active) {
    float x[8];
    unpack8(vin, x);
    if (wave != 0) {
      uint32_t w[3];
      enc11(x, w);
      store3(peer_inbox + 3 * send_off, w);
      poll3(self_inbox + 3 * recv_off, w);
      dec11(w, x);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) s_x[peer][k][lane] = x[k];
  }
  __syncthreads();

  // all-gather: every wave sums in rank order and encodes (same units); wave 0 decodes its own,
  // wave w sends its unit to peer and decodes peer's.
  u32x4 y = {0u, 0u, 0u, 0u};
  if (active) {
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = s_x[0][k][lane];
#pragma unroll
    for (int i = 1; i < NG; ++i)
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = acc[k] + s_x[i][k][lane];
    uint32_t w[3];
    enc11(acc, w);
    if (wave != 0) {
      store3(peer_inbox + 3 * (inbox_units + send_off), w);
      poll3(self_inbox + 3 * (inbox_units + recv_off), w);
    }
    dec11(w, acc);
    y = pack8(acc);
    result[idx] = y;
  }
  quant_pack(y, active, q + idx, qs + (idx >> 2));

  // Re-arm the block's positions, active or not, but only inside the slot: when max_part is not a
  // multiple of ppb, the last block's top lanes lie past it, and for peer NG - 1 that is source 0's
  // units in a buffer this round uses.
  if (wave != 0 && lane < ppb && pos < max_part) {
    const int64_t rearm_off = rearm * buffer_units + peer * max_part + pos;
    rearm3(self_inbox + 3 * rearm_off);
    rearm3(self_inbox + 3 * (inbox_units + rearm_off));
  }
  if (threadIdx.x == 0) rc[blockIdx.x] = (round + 1) % NBUF;
}

// ---------------------------------------------------------------------------------------
// Two-stage pull, aiter's cross_device_reduce_2stage with start_sync / end_sync. Every rank reads
// its peers' GEMM output (IPC-mapped, same address on every call), reduces its part in rank
// order into its tmp buffer, then gathers the parts from the peers' tmp buffers. Flags: aiter's
// monotonic per-block counters, compared wrap-safely here.
constexpr int MAXB = 80;
struct __attribute__((aligned(128))) Sig {
  alignas(128) uint32_t start[MAXB][8];
  alignas(128) uint32_t end[MAXB][8];
  alignas(128) uint32_t flag[MAXB];
};

__device__ __forceinline__ bool before(uint32_t a, uint32_t b) { return (int32_t)(a - b) < 0; }

__device__ __forceinline__ void start_sync(Sig* const* sg, Sig* self, int rank) {
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < NG) {
    __scoped_atomic_store_n(&sg[threadIdx.x]->start[blockIdx.x][rank], flag, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
    while (before(__scoped_atomic_load_n(&self->start[blockIdx.x][threadIdx.x], __ATOMIC_RELAXED,
                                         __MEMORY_SCOPE_DEVICE),
                  flag));
  }
  __syncthreads();
  if (threadIdx.x == 0) self->flag[blockIdx.x] = flag;
}

__device__ __forceinline__ void end_sync(Sig* const* sg, Sig* self, int rank) {
  __syncthreads();
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < NG) {
    __scoped_atomic_store_n(&sg[threadIdx.x]->end[blockIdx.x][rank], flag, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    while (before(__scoped_atomic_load_n(&self->end[blockIdx.x][threadIdx.x], __ATOMIC_ACQUIRE,
                                         __MEMORY_SCOPE_DEVICE),
                  flag));
  }
  __syncthreads();
  if (threadIdx.x == 0) self->flag[blockIdx.x] = flag;
}

struct SigPeers {
  Sig* s[NG];
};

// The 12-bit all-gather wire. Stage 1 pulls every rank's input and sums it in rank order (fp32, one
// bf16 rounding); the owner then encodes its reduced part per 32-group (4 adjacent lanes, one pack
// each):
//   e = the group's MX scale exponent (aiter's: floor(log2((bits(amax) + 0x200000) & 0xff800000)) -
//   8, clamped
//       to [-127, 127]), so amax < 448 * 2^e;
//   m = rint(x * 2^(2 - e)), |m| < 1792, as a 12-bit two's complement field;
// 8 fields (96 bits) per lane at byte 12 * i of the part's mantissa block, and e + 127 at byte i /
// 4 of its exponent block (after the 12 * part mantissa bytes, 16-byte aligned). Stage 2 pulls the
// encoding (49 of the 64 bytes per group), decodes x' = bf16(m * 2^(e - 2)) and writes it and its
// quant, on every rank the owner included, so every rank outputs the same y.
__device__ __forceinline__ int wexp(float amax) {
  const uint32_t ab = (__float_as_uint(amax) + 0x200000u) & 0xff800000u;
  float u = floorf(log2f(__uint_as_float(ab))) - 8.0f;
  u = fmaxf(-127.0f, fminf(u, 127.0f));
  return (int)u;
}

__device__ __forceinline__ uint32_t wq(float x, int sh) {
  float m = rintf(__builtin_amdgcn_ldexpf(x, sh));
  m = fmaxf(-2047.0f, fminf(m, 2047.0f));
  return (uint32_t)(int)m & 0xfffu;
}

// Encode one pack per lane (wave-uniform call: every lane takes part in the shuffles).
__device__ __forceinline__ void enc12(u32x4 v, bool active, uint32_t* mant3, uint8_t* ex) {
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    amax = fmaxf(amax, fabsf(lo(v[j])));
    amax = fmaxf(amax, fabsf(hi(v[j])));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 1, WS));
  amax = fmaxf(amax, __shfl_xor(amax, 2, WS));
  const int e = wexp(amax);
  const int sh = 2 - e;
  uint32_t m[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    m[2 * j] = wq(lo(v[j]), sh);
    m[2 * j + 1] = wq(hi(v[j]), sh);
  }
  if (active) {
    mant3[0] = m[0] | (m[1] << 12) | (m[2] << 24);
    mant3[1] = (m[2] >> 8) | (m[3] << 4) | (m[4] << 16) | (m[5] << 28);
    mant3[2] = (m[5] >> 4) | (m[6] << 8) | (m[7] << 20);
    if ((threadIdx.x & 3) == 0) *ex = (uint8_t)(e + 127);
  }
}

__device__ __forceinline__ float wd(uint32_t f, int sh) {
  const int s = (int)(f << 20) >> 20;  // sign-extend 12 bits
  return __builtin_amdgcn_ldexpf((float)s, sh);
}

__device__ __forceinline__ u32x4 dec12(const uint32_t* mant3, const uint8_t* ex) {
  const uint32_t w0 = mant3[0], w1 = mant3[1], w2 = mant3[2];
  const int sh = (int)*ex - 127 - 2;
  float x[8];
  x[0] = wd(w0, sh);
  x[1] = wd(w0 >> 12, sh);
  x[2] = wd((w0 >> 24) | (w1 << 8), sh);
  x[3] = wd(w1 >> 4, sh);
  x[4] = wd(w1 >> 16, sh);
  x[5] = wd((w1 >> 28) | (w2 << 4), sh);
  x[6] = wd(w2 >> 8, sh);
  x[7] = wd(w2 >> 20, sh);
  u32x4 r;
#pragma unroll
  for (int j = 0; j < 4; ++j) r[j] = f2bf(x[2 * j]) | (f2bf(x[2 * j + 1]) << 16);
  return r;
}

// U packs per thread per step: a warp per source rank loads, warp u sums sub-step u.
template <int U>
__global__ void __launch_bounds__(512, 1)
    arq_2stage_w(Peers inputs, SigPeers sg, u32x4* __restrict__ result, uint2* __restrict__ q,
                 uint8_t* __restrict__ qs, int rank, int size) {
  constexpr int TG = 512 / NG;
  const int warp = threadIdx.x / TG;
  const int lane = threadIdx.x % TG;
  const int part = size / NG;
  const int start = rank * part;
  const int end = start + part;
  const int64_t ex_off = ((int64_t)12 * part + 15) / 16 * 16;
  __shared__ u32x4 smem[U][NG][TG];
  const u32x4* src = reinterpret_cast<const u32x4*>(inputs.p[warp]);
  const uint8_t* tmpw = reinterpret_cast<const uint8_t*>(sg.s[(rank + warp) % NG] + 1);
  Sig* self = sg.s[rank];
  uint8_t* tmp_out = reinterpret_cast<uint8_t*>(self + 1);
  start_sync(sg.s, self, rank);
  for (int base = start + blockIdx.x * TG * U; base < end; base += gridDim.x * TG * U) {
    u32x4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = base + u * TG + lane;
      const u32x4 z = {0u, 0u, 0u, 0u};
      v[u] = i < end ? src[i] : z;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) smem[u][warp][lane] = v[u];
    __syncthreads();
    if (warp <
        U) {  // warp u sums sub-step u in rank order, then encodes it (wave-uniform: part % 4 == 0)
      const int i = base + warp * TG + lane;
      const u32x4 z = {0u, 0u, 0u, 0u};
      const bool act = i < end;
      const u32x4 s = act ? sum8(smem[warp], lane) : z;
      const int r = i - start;
      enc12(s, act, reinterpret_cast<uint32_t*>(tmp_out + (int64_t)12 * r),
            tmp_out + ex_off + (r >> 2));
    }
    __syncthreads();
  }
  end_sync(sg.s, self, rank);
  for (int base = blockIdx.x * TG * U; base < part; base += gridDim.x * TG * U) {
    u32x4 y[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = base + u * TG + lane;
      const u32x4 z = {0u, 0u, 0u, 0u};
      y[u] = i < part ? dec12(reinterpret_cast<const uint32_t*>(tmpw + (int64_t)12 * i),
                              tmpw + ex_off + (i >> 2))
                      : z;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = base + u * TG + lane;
      const bool active = i < part;
      const int64_t dst = (int64_t)((warp + rank) % NG) * part + i;
      if (active) result[dst] = y[u];
      quant_pack(y[u], active, q + dst, qs + (dst >> 2));
    }
  }
}

// The quant alone on a bf16 buffer (packs of 8), for the tests.
__global__ void arq_quant_only(const u32x4* x, uint2* q, uint8_t* qs, int packs) {
  const int p = blockIdx.x * WS + threadIdx.x;
  u32x4 v = {0u, 0u, 0u, 0u};
  const bool a = p < packs;
  if (a) v = x[p];
  quant_pack(v, a, q + p, qs + (p >> 2));
}

}  // namespace

extern "C" {

int arq_world() { return NG; }
size_t arq_sig_bytes() { return sizeof(Sig); }
int arq_max_blocks() { return MAXB; }

int arq_malloc_uncached(void** p, size_t bytes) {
  return (int)hipExtMallocWithFlags(p, bytes, hipDeviceMallocUncached);
}
int arq_malloc(void** p, size_t bytes) { return (int)hipMalloc(p, bytes); }
int arq_free(void* p) { return (int)hipFree(p); }
int arq_memset_sync(void* p, int value, size_t bytes) {
  hipError_t e = hipMemset(p, value, bytes);
  if (e != hipSuccess) return (int)e;
  return (int)hipDeviceSynchronize();
}
int arq_memset32_sync(void* p, uint32_t value, size_t count) {
  hipError_t e = hipMemsetD32(p, (int)value, count);
  if (e != hipSuccess) return (int)e;
  return (int)hipDeviceSynchronize();
}
int arq_ipc_handle(void* p, void* out64) {
  return (int)hipIpcGetMemHandle(reinterpret_cast<hipIpcMemHandle_t*>(out64), p);
}
int arq_ipc_open(const void* h64, void** p) {
  hipIpcMemHandle_t h;
  __builtin_memcpy(&h, h64, sizeof(h));
  return (int)hipIpcOpenMemHandle(p, h, hipIpcMemLazyEnablePeerAccess);
}
int arq_ipc_close(void* p) { return (int)hipIpcCloseMemHandle(p); }

// The Lamport kernels. one_shot: count = packs of the message, cap = the one-shot inbox's packs per
// source; else count = packs per rank's part, cap = the two-shot inbox's units per source. ppb:
// positions per block (a multiple of 4, at most 64).
int arq_launch_lamport(int one_shot, const void* input, void* result, void* q, void* qs,
                       void* const* peers_in, uint32_t* rc, int rank, int count, int64_t cap,
                       int ppb, uint64_t stream) {
  if (count <= 0) return 0;
  if (ppb <= 0 || ppb > WS || ppb % 4) return (int)hipErrorInvalidValue;
  Peers peers;
  for (int i = 0; i < NG; ++i) peers.p[i] = peers_in[i];
  const dim3 grid((count + ppb - 1) / ppb), block(NG * WS);
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  auto in = reinterpret_cast<const u32x4*>(input);
  auto out = reinterpret_cast<u32x4*>(result);
  auto q8 = reinterpret_cast<uint2*>(q);
  auto sc = reinterpret_cast<uint8_t*>(qs);
  // hipGetLastError reports the last error of any earlier call on this thread, torch's,
  // aiter's or Triton's included: clear it, so the check after the launch sees the launch.
  (void)hipGetLastError();
  if (one_shot)
    hipLaunchKernelGGL(arq_oneshot_n11, grid, block, 0, s, in, out, q8, sc, peers, rc, rank, count,
                       cap, ppb);
  else
    hipLaunchKernelGGL(arq_twoshot_n11, grid, block, 0, s, in, out, q8, sc, peers, rc, rank, count,
                       cap, ppb);
  return (int)hipGetLastError();
}

// Resident blocks of the two-shot kernel per CU (a Lamport grid must be resident at once).
int arq_twoshot_occupancy(int* blocks_per_cu) {
  return (int)hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_cu, arq_twoshot_n11, NG * WS,
                                                           0);
}

// The two-stage pull. size = packs of the message; blocks: the grid's upper bound; u: packs per
// thread per step (1 or 2).
int arq_launch_two_stage(void* const* inputs_in, void* const* sigs_in, void* result, void* q,
                         void* qs, int rank, int size, int blocks, int u, uint64_t stream) {
  if (size <= 0) return 0;
  if ((size / NG) % 4 || size % NG) return (int)hipErrorInvalidValue;  // whole 32-groups per part
  if (u != 1 && u != 2) return (int)hipErrorInvalidValue;
  Peers in;
  SigPeers sg;
  for (int i = 0; i < NG; ++i) {
    in.p[i] = inputs_in[i];
    sg.s[i] = reinterpret_cast<Sig*>(sigs_in[i]);
  }
  const int part = size / NG;
  const int step = 512 / NG * u;  // positions a block covers per step: arq_2stage_w's TG * U
  int b = (part + step - 1) / step;
  if (b > blocks) b = blocks;
  if (b > MAXB) b = MAXB;
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  auto out = reinterpret_cast<u32x4*>(result);
  auto q8 = reinterpret_cast<uint2*>(q);
  auto sc = reinterpret_cast<uint8_t*>(qs);
  (void)hipGetLastError();  // as in arq_launch_lamport
  if (u == 2)
    hipLaunchKernelGGL(arq_2stage_w<2>, dim3(b), dim3(512), 0, s, in, sg, out, q8, sc, rank, size);
  else
    hipLaunchKernelGGL(arq_2stage_w<1>, dim3(b), dim3(512), 0, s, in, sg, out, q8, sc, rank, size);
  return (int)hipGetLastError();
}

int arq_quant(const void* x, void* q, void* qs, int packs, uint64_t stream) {
  if (packs <= 0) return 0;
  (void)hipGetLastError();  // as in arq_launch_lamport
  hipLaunchKernelGGL(arq_quant_only, dim3((packs + WS - 1) / WS), dim3(WS), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const u32x4*>(x),
                     reinterpret_cast<uint2*>(q), reinterpret_cast<uint8_t*>(qs), packs);
  return (int)hipGetLastError();
}

}  // extern "C"
