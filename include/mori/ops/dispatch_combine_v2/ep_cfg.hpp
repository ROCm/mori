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
// EP intranode dispatch/combine: the specialisation identity, the runtime
// arguments, and the arithmetic both sides share.
//
// Ported from src/ops/dispatch_combine/intranode.hpp, whose symmetric-memory
// surface is `memObj->GetAs<T*>(pe)`. Here that is
// `ccoGetLsaPeerPtr(win, pe, args.offRegion)`: one arena, one window, one offset
// per region, so 13 SymmMemObjPtr fields become a handle plus eight offsets.
//
// HIP-free and attribute-free: host compiles this with a plain C++ compiler,
// the generated device TU with hipcc. See MORI_JIT_V2_DESIGN.md §3.5.

#pragma once

#include <cstddef>
#include <string>

#include "mori/jit/v2/render.hpp"

namespace mori {
namespace ops {
namespace v2 {

// ---------------------------------------------------------------------------
// dtype tag. The generated source expands it to a real type name; nothing here
// includes a HIP header.
//
// The VALUES are load-bearing: an `e`-tagged field crosses as a bare integer and
// the binding has one dtype name->int table (plan_api.DTYPES) for every kernel,
// so this must agree numerically with mori::ops::v2::DType. Renumbering either
// alone is a silent wrong answer, not a refactor.
// ---------------------------------------------------------------------------
// Fp8 and Fp4x2 are TRANSPORT types: dispatch only copies its payload, so both
// move one byte per ELEMENT and render the same C++ type. They are separate
// enumerators so the kernel name says which one it is -- a shared tag makes
// fp8-at-3584 and fp4-at-7168 indistinguishable in a profile. An fp4x2 element
// is two e2m1, so hiddenDim counts BYTES there and the caller halves it.
// Combine reduces and cannot use either -- MakeEpCfg rejects them there.
enum class EpDType : int { Bf16 = 0, Fp32 = 1, Fp8 = 2, Fp4x2 = 3 };

// Both byte transports, for the checks that care about the payload rather than
// the label.
constexpr bool EpDTypeIsByte(EpDType d) { return d == EpDType::Fp8 || d == EpDType::Fp4x2; }

inline const char* EpDTypeName(EpDType d) {
  switch (d) {
    case EpDType::Fp32:
      return "float";
    case EpDType::Fp8:
    case EpDType::Fp4x2:
      return "unsigned char";
    default:
      return "hip_bfloat16";
  }
}

// Identifier-safe short tag, for the kernel symbol name. Separate from
// EpDTypeName, which yields a C++ type -- "unsigned char" has a space in it and
// would not be a legal symbol.
inline const char* EpDTypeTag(EpDType d) {
  switch (d) {
    case EpDType::Fp32:
      return "fp32";
    case EpDType::Fp8:
      return "fp8";
    case EpDType::Fp4x2:
      return "fp4x2";
    default:
      return "bf16";
  }
}

constexpr int EpElemSize(EpDType d) { return d == EpDType::Fp32 ? 4 : (EpDTypeIsByte(d) ? 1 : 2); }

inline std::string RenderValue(EpDType d) {
  switch (d) {
    case EpDType::Fp32:
      return "::mori::ops::v2::EpDType::Fp32";
    case EpDType::Fp8:
      return "::mori::ops::v2::EpDType::Fp8";
    case EpDType::Fp4x2:
      return "::mori::ops::v2::EpDType::Fp4x2";
    default:
      return "::mori::ops::v2::EpDType::Bf16";
  }
}

// ---------------------------------------------------------------------------
// Runtime arguments. One struct for both kernels: the union is small and a
// single published schema keeps the binding generic. Pointers that are NOT in
// the arena stay here (they are plain local buffers no peer reads).
// ---------------------------------------------------------------------------
struct EpArgs {
  // The cco window handle (ccoWindow_t). Runtime, not Cfg: the base address is
  // only known once the arena exists, and it differs per rank.
  unsigned long long window = 0;

  // Arena region byte offsets, matching the region list SymmArena builds. Runtime,
  // not Cfg: as constants they made every arena layout a separate binary AND
  // measured slower on gfx942 (VGPR 9 -> 22 -- the compiler loses "the base is
  // uniform" and rematerialises the address per lane).
  unsigned long long offTokOff = 0;     // index_t[1]            slot allocator
  unsigned long long offRecvNum = 0;    // index_t[worldSize]    recv-count signal
  unsigned long long offRecvToSrc = 0;  // index_t[maxRecv]      slot -> src token
  unsigned long long offOutIdx = 0;     // index_t[maxRecv*topk] forwarded expert ids
  unsigned long long offOutWts = 0;     // float[maxRecv*topk]   forwarded weights
  unsigned long long offDispOut = 0;    // T[maxRecv*hidden]     dispatch landing zone
  unsigned long long offOutTok = 0;     // T[maxRecv*hidden]     combine staging
  unsigned long long offXdb = 0;        // uint64[worldSize]     barrier slots
  // uint8[maxRecv*scaleBytes]. Only read when Cfg.scaleBytes > 0; the arena does
  // not carry the region otherwise, so this stays 0 and nothing dereferences it.
  unsigned long long offOutScales = 0;

  // Which LSA rank this is. Runtime for the same reason: as a Cfg field it made
  // all eight ranks compile their own copy of an identical kernel.
  int rank = 0;

  const int* tokenIndices = nullptr;  // [numTokens * topk] expert ids, <0 drops
  const void* inpTokenBuf = nullptr;  // dispatch: source tokens; combine: post-expert tokens
  const float* weightsBuf = nullptr;  // [numTokens * topk]
  const void* scalesBuf = nullptr;    // [numTokens * scaleBytes] per-token scale rows
  void* outTokenBuf = nullptr;        // combine output, local
  float* outWeightsBuf = nullptr;     // combine weight output, local

  int* dispDestTokIdMap = nullptr;        // [numTokens * topk] flat dest index per (token, k)
  int* destPeTokenCounter = nullptr;      // [worldSize] per-dest send count
  int* totalRecvTokenNum = nullptr;       // [1]
  unsigned int* gridBarrier = nullptr;    // [1] intra-kernel grid rendezvous
  unsigned long long* xdbFlag = nullptr;  // [1] monotone cross-device barrier epoch
  int* combineBarrierFan =
      nullptr;  // [blockNum*16] gfx1250 combine intra-grid fan-out (local scratch)

  int* const* tokOffPeers = nullptr;
  void* stagingBase = nullptr;  // gfx1250 dispatch staging (EpStagingTotalBytes)
  int* recvToSrc = nullptr;
  int* recvIdx = nullptr;

  int numTokens = 0;  // tokens this rank contributes this call
  int cardPull = 0;
  unsigned long long offFwdMap = 0;
  // Pair combine (gfx1250 bf16 LL128 combine only): ranks [r - r % pairSize, +pairSize) each
  // dispatched a slice of the same rows, and each gets all of them back. dispDestTokIdMap is
  // then the expert ids of the whole rows and numTokens counts them. 0 or 1 = off.
  int pairSize = 0;
  // For the launch's record: the caller's tag (a layer), and which open dispatch this is or
  // belongs to (0 .. kCallHandles - 1).
  int callTag = 0;
  int callHandle = 0;
  // Traffic counter block; null = statistics off.
  unsigned long long* trafficStats = nullptr;
};

// The wire schema, generated from the field list rather than kept parallel to it.
// The binding builds its ctypes struct from `name:tag` in this order and checks
// sizeof -- which cannot see two same-type fields swapped, and 9 of the 24 are
// bare pointers. So the static_asserts below take the offsets in SCHEMA order:
// any disagreement with the declaration order stops the sequence increasing.
#define MORI_EP_ARGS_FIELDS(X) \
  X(window, "u64")             \
  X(offTokOff, "u64")          \
  X(offRecvNum, "u64")         \
  X(offRecvToSrc, "u64")       \
  X(offOutIdx, "u64")          \
  X(offOutWts, "u64")          \
  X(offDispOut, "u64")         \
  X(offOutTok, "u64")          \
  X(offXdb, "u64")             \
  X(offOutScales, "u64")       \
  X(rank, "i32")               \
  X(tokenIndices, "p")         \
  X(inpTokenBuf, "p")          \
  X(weightsBuf, "p")           \
  X(scalesBuf, "p")            \
  X(outTokenBuf, "p")          \
  X(outWeightsBuf, "p")        \
  X(dispDestTokIdMap, "p")     \
  X(destPeTokenCounter, "p")   \
  X(totalRecvTokenNum, "p")    \
  X(gridBarrier, "p")          \
  X(xdbFlag, "p")              \
  X(combineBarrierFan, "p")    \
  X(tokOffPeers, "p")          \
  X(stagingBase, "p")          \
  X(recvToSrc, "p")            \
  X(recvIdx, "p")              \
  X(numTokens, "i32")          \
  X(cardPull, "i32")           \
  X(offFwdMap, "u64")          \
  X(pairSize, "i32")           \
  X(callTag, "i32")            \
  X(callHandle, "i32")         \
  X(trafficStats, "p")

#define MORI_EP_ARGS_SCHEMA_ENTRY(name, tag) #name ":" tag ","
// Trailing comma: the binding skips empty items, and a separator rule that does
// not special-case the last element is one less thing to get wrong.
#define MORI_EP_ARGS_SCHEMA MORI_EP_ARGS_FIELDS(MORI_EP_ARGS_SCHEMA_ENTRY)

namespace detail {

#define MORI_EP_ARGS_OFFSET(name, tag) offsetof(::mori::ops::v2::EpArgs, name),
inline constexpr size_t kEpArgsOffsets[] = {MORI_EP_ARGS_FIELDS(MORI_EP_ARGS_OFFSET)};
#undef MORI_EP_ARGS_OFFSET

constexpr size_t kEpArgsFieldCount = sizeof(kEpArgsOffsets) / sizeof(kEpArgsOffsets[0]);

constexpr bool EpArgsOffsetsAscend() {
  for (size_t i = 1; i < kEpArgsFieldCount; ++i)
    if (kEpArgsOffsets[i] <= kEpArgsOffsets[i - 1]) return false;
  return true;
}

}  // namespace detail

static_assert(detail::kEpArgsFieldCount == 34,
              "added an EpArgs field -- add it to MORI_EP_ARGS_FIELDS in the same position "
              "and bump this count");
static_assert(detail::EpArgsOffsetsAscend(),
              "MORI_EP_ARGS_FIELDS is not in EpArgs declaration order -- the binding would "
              "write each argument into the wrong slot");

// ---------------------------------------------------------------------------
// Cfg. Shared by dispatch and combine: they run over the same arena and the
// same shape, and only the launch geometry differs. Two Specs, one Cfg.
// ---------------------------------------------------------------------------
struct EpCfg {
  // ---- topology / shape ----
  int worldSize = 8;
  int hiddenDim = 7168;
  int maxTokPerRank = 128;  // per-rank input token capacity
  int numExpertPerRank = 8;
  int numExpertPerToken = 8;  // topk
  int maxRecv = 0;            // 0 = worldSize * maxTokPerRank
  EpDType dtype = EpDType::Bf16;

  // ---- launch geometry (host-derived; see MakeEpCfg) ----
  int blockNum = 64;
  int warpPerBlock = 16;
  int waveSize = 64;

  // ---- algorithm ----
  bool useWeights = true;
  // Per-token scale row carried alongside the payload, in bytes. 0 = off, and off
  // is free: Render omits default-valued fields, so the Cfg text -- which IS the
  // JIT cache key -- is byte-identical to a build without this feature.
  int scaleBytes = 0;
  bool combineFp4 = false;
  bool combineFp4F32Scale = false;
  // combineFp4's push combine with an MXFP8 wire: e4m3 plus one e8m0 scale per 32
  // elements. Exclusive with combineFp4 (MakeEpCfg).
  bool combineFp8 = false;
  bool combineBf16Push = false;
  // gfx942/gfx950 scatter combine with an fp8 wire: elements per scale, 32 (E8M0)
  // or 128 (f32); 0 = off. Each sender quantizes into the origin's landing row.
  int combineScatterQGroup = 0;
  bool combineScatterFp4 = false;    // e2m1 instead of fp8 on that wire (gfx950)
  bool replay = false;               // dispatch sends to the slots a handle's dest map names
  bool combineScatterPlain = false;  // the unquantized scatter combine (bf16/fp32 rows)
  bool aggReserve = false;
  int callTokMax = 0;
  bool ll128 = false;
  bool ll128CombineOnly = false;
  bool cardDedup = false;
  int cardPullBlocks = 0;
  bool cardFwdMark = false;
  bool cardCombine = false;
  bool ll128Dedup = false;
  bool waitPeersOut = false;  // dispatch, not LL128: no payload while a peer is still combining
};

template <typename Self, typename Visit>
inline void VisitFields(Self& c, const EpCfg& d, Visit&& v) {
#define MORI_FIELD(x) v(#x, c.x, d.x)
  MORI_FIELD(worldSize);
  MORI_FIELD(hiddenDim);
  MORI_FIELD(maxTokPerRank);
  MORI_FIELD(numExpertPerRank);
  MORI_FIELD(numExpertPerToken);
  MORI_FIELD(maxRecv);
  MORI_FIELD(dtype);
  MORI_FIELD(blockNum);
  MORI_FIELD(warpPerBlock);
  MORI_FIELD(waveSize);
  MORI_FIELD(useWeights);
  MORI_FIELD(scaleBytes);
  MORI_FIELD(combineFp4);
  MORI_FIELD(combineFp4F32Scale);
  MORI_FIELD(combineFp8);
  MORI_FIELD(combineBf16Push);
  MORI_FIELD(combineScatterQGroup);
  MORI_FIELD(combineScatterFp4);
  MORI_FIELD(replay);
  MORI_FIELD(combineScatterPlain);
  MORI_FIELD(aggReserve);
  MORI_FIELD(callTokMax);
  MORI_FIELD(ll128);
  MORI_FIELD(ll128CombineOnly);
  MORI_FIELD(cardDedup);
  MORI_FIELD(cardPullBlocks);
  MORI_FIELD(cardFwdMark);
  MORI_FIELD(cardCombine);
  MORI_FIELD(ll128Dedup);
  MORI_FIELD(waitPeersOut);
#undef MORI_FIELD
}

MORI_JIT_ASSERT_FIELD_COUNT(EpCfg, 30, "added an EpCfg field -- update VisitFields(EpCfg) too");

inline std::string Render(const EpCfg& c) {
  const EpCfg d{};
  mori::jit::v2::Fields f;
  VisitFields(c, d, [&f](const char* name, const auto& value, const auto& dflt) {
    f.Put(name, value, dflt);
  });
  return mori::jit::v2::BraceInit("EpCfg", f);
}

// Every field, default or not -- what the plan reports back through `info`.
inline std::string Describe(const EpCfg& c) {
  std::string out;
  VisitFields(c, c, [&out](const char* name, const auto& value, const auto&) {
    using mori::jit::v2::RenderValue;  // ADL for the Ep types, jit's for scalars
    out += name;
    out += "=";
    out += RenderValue(value);
    out += "\n";
  });
  return out;
}

// ---------------------------------------------------------------------------
// Wire schema + generic apply, driven by the same VisitFields walk Render uses.
// Ep-prefixed rather than overloading combine's EmitSchema / ApplyFields: those
// share this namespace, so an unqualified call would find them by ADL.
// ---------------------------------------------------------------------------
template <typename T>
inline void EpEmitSchema(mori::jit::v2::SchemaBuilder& sb, const std::string& name, const T& v) {
  using mori::jit::v2::WireTag;
  using mori::jit::v2::WireValue;
  sb.Add(name, WireTag(v), WireValue(v));
}
// Apply named request values onto a struct. EpRequest is all scalars: one flat walk.
template <typename T, typename Has, typename Get>
inline void EpApplyFields(T& dst, const std::string& prefix, const Has& has, const Get& get) {
  using mori::jit::v2::WireAssign;
  const T defaults{};
  VisitFields(dst, defaults, [&](const char* n, auto& slot, const auto&) {
    const std::string key = prefix.empty() ? std::string(n) : prefix + "." + n;
    if (has(key)) WireAssign(slot, get(key));
  });
}

// ---------------------------------------------------------------------------
// Shared arithmetic. One definition, used by the host to size the launch and by
// the device as a compile-time constant. Attribute-free constexpr on purpose:
// __host__ __device__ here would drag every host TU through hipcc.
// ---------------------------------------------------------------------------
constexpr int EpBlockThreads(const EpCfg& c) { return c.warpPerBlock * c.waveSize; }

// True when worldSize exceeds a single wavefront. The per-peer loops in
// dispatch Phase 2 and the XDB barrier then iterate more than once per lane
// and need the multi-iteration-safe code path. Compile-time via the Cfg NTTP.
constexpr bool EpIsWideEp(const EpCfg& c) { return c.worldSize > c.waveSize; }

// Recv-slot capacity, and the bound on every published slot. The flat token
// index encodes (pe, localTokId) with this stride, so host and device must agree.
constexpr int EpMaxRecv(const EpCfg& c) {
  return c.maxRecv > 0 ? c.maxRecv : c.worldSize * c.maxTokPerRank;
}

// A capacity below the worst case: dispatch drops the slots past it.
constexpr bool EpRecvCapped(const EpCfg& c) { return EpMaxRecv(c) < c.worldSize * c.maxTokPerRank; }

constexpr int EpCallTok(const EpCfg& c) {
  return c.callTokMax > 0 && c.callTokMax < c.maxTokPerRank ? c.callTokMax : c.maxTokPerRank;
}

// Combine's shared memory: one pointer array per warp for the topk sources,
// plus a second one for the weight pointers when weights are enabled.
constexpr int EpCombineSharedBytes(const EpCfg& c) {
  return static_cast<int>(sizeof(void*)) * c.warpPerBlock * c.numExpertPerToken *
         (c.useWeights ? 2 : 1);
}

constexpr int EpTokenBytes(const EpCfg& c) { return c.hiddenDim * EpElemSize(c.dtype); }

// ---------------------------------------------------------------------------
// Intranode dispatch geometry. A block owns one token at a time and its
// warps take fixed roles: warp 0 routes, warp 1 forwards the scale row when there
// is one, and every other warp copies a share of the payload. All of it is a
// function of the Cfg, so the split is exact at compile time: the payload is a
// whole number of rows of one 16 B vector per lane, the rows are dealt out to the
// copy warps with the remainder spread one a warp, and no warp's trip count or
// offset is computed on the device.
// ---------------------------------------------------------------------------
constexpr int EpCtrlWarps(const EpCfg& c) { return c.scaleBytes > 0 ? 2 : 1; }
constexpr int EpCopyWarps(const EpCfg& c) { return c.warpPerBlock - EpCtrlWarps(c); }
constexpr int EpRowBytes(const EpCfg& c) { return 16 * c.waveSize; }
constexpr int EpRowsPerToken(const EpCfg& c) {
  return (EpTokenBytes(c) + EpRowBytes(c) - 1) / EpRowBytes(c);
}
// 16 B vectors in the last row; the lanes past it sit that row out.
constexpr int EpLastRowVecs(const EpCfg& c) {
  return (EpTokenBytes(c) - (EpRowsPerToken(c) - 1) * EpRowBytes(c)) / 16;
}
// Copy warp w takes rows [EpRowBegin, EpRowBegin + EpRowCount): the first
// `rows % copyWarps` warps take one more than the rest.
constexpr int EpRowCount(const EpCfg& c, int w) {
  return EpRowsPerToken(c) / EpCopyWarps(c) + (w < EpRowsPerToken(c) % EpCopyWarps(c) ? 1 : 0);
}
constexpr int EpRowBegin(const EpCfg& c, int w) {
  const int r = EpRowsPerToken(c) % EpCopyWarps(c);
  return w * (EpRowsPerToken(c) / EpCopyWarps(c)) + (w < r ? w : r);
}
constexpr int EpMaxRowCount(const EpCfg& c) { return EpRowCount(c, 0); }
// Destinations a token can fan out to: one per distinct rank, so at most topk.
constexpr int EpMaxDests(const EpCfg& c) {
  return c.worldSize < c.numExpertPerToken ? c.worldSize : c.numExpertPerToken;
}
// The warp count a request without one gets: a row a copy warp wherever the block can
// hold that many warps, the widest split the payload has. Measured against two rows a
// warp (what v1 used) on gfx950, EP8, hidden 7168 bf16, rocprof kernel time, fastest
// of the run: 32 tokens a rank 11.8us against 13.4, 2048 tokens 397us against 401. The
// small count is where it matters -- there every block holds one token, so the row
// count IS the block's parallelism.
//
// Past that many rows the split is the widest the block allows, and EpRowCount
// spreads the remainder; one row a warp is exactly even, so the common shapes also get
// the single-constant row count.
constexpr int EpDefaultDispatchWarps(const EpCfg& c) {
  const int cap = 1024 / c.waveSize - EpCtrlWarps(c);  // EpBlockThreads(c) <= 1024
  const int rows = EpRowsPerToken(c);
  const int copy = rows < cap ? rows : cap;
  return EpCtrlWarps(c) + (copy > 0 ? copy : 1);
}

constexpr int EpCombinePushSlotAlign = 128;

// The push combine: each sender quantizes its rows into the peer's landing zone,
// and the receiver reduces what landed.
constexpr bool EpCombinePush(const EpCfg& c) { return c.combineFp4 || c.combineFp8; }

// The push combine's layout in outTok, shared with the host so it sizes the region.
// After the pull rows: one wire row per token and destination rank, then one u64 flag
// per row when the overlapped reduce can run.
constexpr int EpCombinePushRows(const EpCfg& c) {
  return c.worldSize < c.numExpertPerToken ? c.worldSize : c.numExpertPerToken;
}
constexpr int EpCombinePushLandRows(const EpCfg& c) {
  return c.maxTokPerRank * EpCombinePushRows(c);
}
constexpr int EpCombinePushWireBytes(const EpCfg& c) {
  if (c.combineBf16Push) return EpTokenBytes(c);
  const int pay = c.combineFp8 ? c.hiddenDim : c.hiddenDim / 2;
  const int sc = c.combineFp4F32Scale ? c.hiddenDim / 128 * 4 : c.hiddenDim / 32;
  return (pay + sc + EpCombinePushSlotAlign - 1) / EpCombinePushSlotAlign * EpCombinePushSlotAlign;
}
constexpr size_t EpCombinePushLandOff(const EpCfg& c) {
  return (size_t)EpMaxRecv(c) * EpTokenBytes(c);
}
constexpr size_t EpCombinePushFlagOff(const EpCfg& c) {
  return EpCombinePushLandOff(c) + (size_t)EpCombinePushLandRows(c) * EpCombinePushWireBytes(c);
}
// True when some warp count takes the overlapped reduce (EpFp4Ovl), the row flags' user.
constexpr bool EpCombinePushOvlAny(const EpCfg& c) {
  return (EpCombinePush(c) || c.combineBf16Push) && !c.combineFp4F32Scale && !EpIsWideEp(c) &&
         c.worldSize >= 4;
}

// The scale row's SLOT stride: the caller's row padded to 128 B. A transfer is a
// run of consecutive slots, and TdmWholeOrSplit128 only gives a body to the part
// of a run that starts aligned -- at the natural 224 B only every 4th one does.
// gfx1250, 512 tok/rank, hidden 7168, EP4: dispatch 157.7us at 224 B, 94.8 at 256.
//
// Padded on every arch so the destination layout does not fork per arch. The pad
// is unconditional, so small rows amplify: 224->256 is 1.14x, 32->128 is 4x,
//
// Everything reading the destination uses this, not Cfg.scaleBytes; it assumes
// the arena aligns the region too (SymmArena._ALIGN, checked in hip_backend).
constexpr int EpScaleAlign = 128;
constexpr int EpScaleStride(const EpCfg& c) {
  return c.scaleBytes <= 0 ? 0 : (c.scaleBytes + EpScaleAlign - 1) / EpScaleAlign * EpScaleAlign;
}

constexpr int EpPow2Ceil(int v) {
  int r = 1;
  while (r < v) r <<= 1;
  return r;
}
constexpr int EpScaleWrap(const EpCfg& c) {
  return EpPow2Ceil(c.aggReserve ? EpCallTok(c) : EpMaxRecv(c));
}
constexpr int EpScaleRows(const EpCfg& c) {
  return c.aggReserve ? 2 * EpScaleWrap(c) : EpMaxRecv(c);
}

// The Cfg.aggReserve state, a module global of the dispatch kernel (_resState in
// ep_intranode_1250x.hpp); this rank's blocks are the only ones that touch it.
//   [0]                           calls completed: the number the next call publishes
//                                 under is one more
//   [EpResCntOff + 4 * dst]       (blocks arrived << 20) | this rank's tokens for dst
//                                 so far this call
//   [EpResPubOff(ws) + 64 * dst]  (call number << 32) | the first slot reserved at dst
//                                 this call, stored by the last block to arrive
// Each part starts a 128 B line of its own and the published words are 64 B apart,
// so the blocks waiting on one destination poll a word nothing else writes.
// The last block to arrive puts the counts and the barrier counter back to zero, and a
// published word only counts once it carries this call's number, so nothing has to be
// cleared between calls.
constexpr unsigned long long EpResLine = 128;
constexpr unsigned long long EpResPubStride = 64;
constexpr unsigned long long EpResCntOff = EpResLine;
constexpr unsigned long long EpResPubOff(int worldSize) {
  return EpResCntOff +
         (4ull * (unsigned long long)worldSize + EpResLine - 1) / EpResLine * EpResLine;
}
constexpr unsigned long long EpResStateBytes(int worldSize) {
  return EpResPubOff(worldSize) + EpResPubStride * (unsigned long long)worldSize;
}

// gfx1250 launch LDS. Dispatch stages one token tile per warp through the TDM
// engine; combine reserves the whole budget and sizes its tiles at runtime.
// EpCombine1250xLdsBudget must match MORI_COMB_LDS_BUDGET in ep_intranode_1250x.hpp.
//
// Ep1250xLdsBytes is the physical ceiling; combine's budget happens to be all of
// it. Anything else that needs the ceiling should say so directly rather than
// reach for combine's number -- otherwise retuning combine silently resizes it.
constexpr int Ep1250xLdsBytes = 327680;
constexpr int EpCombine1250xLdsBudget = Ep1250xLdsBytes;
// xdbFlag slots for the per-block combine entry barrier: one uint64 per block, so a
// block is the only writer of its own epoch. 256 == the CU count, which caps the
// combine block_num; the host allocates this many and every call keeps them in step.
constexpr int EpXdbFlagSlots = 256;

// ---------------------------------------------------------------------------
// Staging layout for the gfx1250 dispatch kernel.  The six __device__ globals
// in ep_intranode_1250x.hpp are replaced by one dynamically-allocated buffer;
// these functions compute the byte offset of each sub-array within it.
//
// The buffer is local scratch (not P2P-visible), allocated once per op
// instance and shared by all dispatch schedule variants (they are mutually
// exclusive).  Combine does not use it.
// ---------------------------------------------------------------------------
// Experts a staged row has room for: a power of two, so a rank's rows start on a 64 B line.
// topk is below the 32-wide wavefront (EpCfgIsValid).
constexpr int EpStagingRowTopk(const EpCfg& c) { return c.numExpertPerToken <= 16 ? 16 : 32; }
constexpr int EpStagingMaxBlocks = 512;

constexpr size_t EpAlignUp128(size_t x) { return (x + 127) & ~(size_t)127; }

constexpr size_t EpStagingPoolSlots(const EpCfg& c) { return (size_t)c.worldSize * EpMaxRecv(c); }

constexpr size_t EpStagingIdxOffset(const EpCfg&) { return 0; }
constexpr size_t EpStagingIdxBytes(const EpCfg& c) {
  return EpStagingPoolSlots(c) * EpStagingRowTopk(c) * sizeof(int32_t);
}

constexpr size_t EpStagingWtOffset(const EpCfg& c) {
  return EpAlignUp128(EpStagingIdxOffset(c) + EpStagingIdxBytes(c));
}
constexpr size_t EpStagingWtBytes(const EpCfg& c) {
  return EpStagingPoolSlots(c) * EpStagingRowTopk(c) * sizeof(float);
}

constexpr size_t EpStagingSrcOffset(const EpCfg& c) {
  return EpAlignUp128(EpStagingWtOffset(c) + EpStagingWtBytes(c));
}
constexpr size_t EpStagingSrcBytes(const EpCfg& c) {
  return EpStagingPoolSlots(c) * sizeof(int32_t);
}

constexpr size_t EpStagingBlkBaseOffset(const EpCfg& c) {
  return EpAlignUp128(EpStagingSrcOffset(c) + EpStagingSrcBytes(c));
}
constexpr size_t EpStagingBlkBaseBytes(const EpCfg& c) {
  return (size_t)EpStagingMaxBlocks * c.worldSize * sizeof(int32_t);
}

constexpr size_t EpStagingBlkCountOffset(const EpCfg& c) {
  return EpAlignUp128(EpStagingBlkBaseOffset(c) + EpStagingBlkBaseBytes(c));
}
constexpr size_t EpStagingBlkCountBytes(const EpCfg& c) {
  return (size_t)EpStagingMaxBlocks * c.worldSize * sizeof(int32_t);
}

constexpr size_t EpStagingScaleOffset(const EpCfg& c) {
  return EpAlignUp128(EpStagingBlkCountOffset(c) + EpStagingBlkCountBytes(c));
}
constexpr size_t EpStagingScaleBytes(const EpCfg& c) {
  return c.scaleBytes <= 0 ? 0 : (size_t)c.worldSize * EpScaleRows(c) * EpScaleStride(c);
}

// The scale region is the only one a Cfg can switch off; blkBase and blkCount are
// EpStagingMaxBlocks * worldSize regardless, so the total is never zero and the
// caller always has something to allocate.
constexpr size_t EpStagingTotalBytes(const EpCfg& c) {
  return EpAlignUp128(EpStagingScaleOffset(c) + EpStagingScaleBytes(c));
}

// ---------------------------------------------------------------------------
// Arena region sizes, reported through plan info (ep_spec.cpp). dispOut and outScales
// are sized by the dispatch Cfg, outTok by the combine one; the arena takes the largest
// any plan asks for. None depends on geometry, so one arena serves every variant.
// ---------------------------------------------------------------------------
constexpr size_t EpLl128StageBytes(const EpCfg& c) {
  const size_t row =
      ((size_t)EpTokenBytes(c) + EpScaleStride(c) + 4 + 8 * (size_t)c.numExpertPerToken + 127) /
      128 * 128;
  return 512 + 256 + 2 * (size_t)c.worldSize * 128 + 2 * (size_t)c.worldSize * 512 * row;
}
constexpr int EpLl128LandRowBytes(const EpCfg& c) {
  const int data = EpCombinePush(c)
                       ? (c.combineFp8 ? c.hiddenDim : c.hiddenDim / 2) + c.hiddenDim / 32
                       : EpTokenBytes(c) + 8 * ((c.numExpertPerToken + 1) / 2);
  return ((data + 119) / 120 + 7) / 8 * 1024;
}
constexpr size_t EpRegionTokOffBytes(const EpCfg&) { return 4; }
constexpr size_t EpRegionTokOff1250xBytes(const EpCfg& c) {
  // The counts the ranks exchange or, past 8 ranks, waitPeersOut's word a rank.
  if (c.worldSize <= 8) return 256 + 4 * (size_t)c.worldSize * c.worldSize;
  return c.waitPeersOut ? 256 + 4 * (size_t)c.worldSize : EpRegionTokOffBytes(c);
}
// Two words per source: the count, and the push combine's landing offset.
constexpr size_t EpRegionRecvNumBytes(const EpCfg& c) { return 8 * (size_t)c.worldSize; }
constexpr size_t EpRegionRecvToSrcBytes(const EpCfg& c) { return (size_t)EpMaxRecv(c) * 4; }
constexpr size_t EpRegionOutIdxBytes(const EpCfg& c) {
  return (size_t)EpMaxRecv(c) * c.numExpertPerToken * 4;
}
constexpr size_t EpRegionOutWtsBytes(const EpCfg& c) { return EpRegionOutIdxBytes(c); }
constexpr size_t EpRegionDispOutBytes(const EpCfg& c) {
  return (size_t)EpMaxRecv(c) * EpTokenBytes(c);
}
// The scatter combine's layout in outTok, after the pull rows: one row per (source
// rank, origin token) holding the fp8 / e2m1 payload, its scales (an E8M0 byte a
// 32-element group, or an f32 a 128-element block) and the token's topk weights,
// padded to 128 B.
constexpr bool EpCombineScatter(const EpCfg& c) {
  return c.combineScatterQGroup != 0 || c.combineScatterPlain;
}
constexpr int EpScatterScaleBytes(const EpCfg& c) {
  if (c.combineScatterPlain) return 0;
  return c.combineScatterQGroup == 32 ? c.hiddenDim / 32 : c.hiddenDim / 128 * 4;
}
constexpr int EpScatterPayloadBytes(const EpCfg& c) {
  if (c.combineScatterPlain) return EpTokenBytes(c);
  return c.combineScatterFp4 ? c.hiddenDim / 2 : c.hiddenDim;
}
constexpr int EpScatterRowBytes(const EpCfg& c) {
  return (int)EpAlignUp128((size_t)EpScatterPayloadBytes(c) + EpScatterScaleBytes(c) +
                           4 * c.numExpertPerToken);
}
constexpr size_t EpScatterLandOff(const EpCfg& c) { return EpAlignUp128(EpCombinePushLandOff(c)); }

constexpr size_t EpRegionOutTokBytes(const EpCfg& c) {
  if (EpCombineScatter(c))
    return EpScatterLandOff(c) + (size_t)c.worldSize * c.maxTokPerRank * EpScatterRowBytes(c);
  if (c.ll128 || c.ll128CombineOnly)
    return EpCombinePushLandOff(c) + (size_t)EpCombinePushLandRows(c) * EpLl128LandRowBytes(c);
  if (!EpCombinePush(c) && !c.combineBf16Push) return EpCombinePushLandOff(c);
  return EpCombinePushFlagOff(c) +
         (EpCombinePushOvlAny(c) ? (size_t)EpCombinePushLandRows(c) * 8 : 0);
}
constexpr size_t EpRegionXdbBytes(const EpCfg& c) { return 8 * (size_t)c.worldSize; }
constexpr size_t EpRegionOutScalesBytes(const EpCfg& c) {
  return (size_t)EpMaxRecv(c) * EpScaleStride(c);
}
constexpr size_t EpCardRevOff(const EpCfg& c) {
  return EpAlignUp128((size_t)EpMaxRecv(c) * 4 + 64);
}
constexpr size_t EpCardFlagOff(const EpCfg& c) {
  return EpAlignUp128(EpCardRevOff(c) + (size_t)EpMaxRecv(c) * 4);
}
constexpr size_t EpRegionFwdMapBytes(const EpCfg& c) {
  if (c.cardCombine) return EpAlignUp128(EpCardFlagOff(c) + (size_t)EpMaxRecv(c) * 8);
  return c.cardDedup ? (size_t)EpMaxRecv(c) * 4 + (c.cardPullBlocks > 0 ? 64 : 0) : 0;
}

constexpr bool EpCardDedupOk(const EpCfg& c) {
  return (c.dtype != EpDType::Fp4x2 || (c.worldSize > 4 && c.warpPerBlock != c.worldSize)) &&
         !c.ll128 && c.worldSize % 2 == 0 && c.worldSize < 32 && c.warpPerBlock > 8 &&
         c.worldSize <= c.warpPerBlock && c.cardPullBlocks >= 0 && c.cardPullBlocks <= 64;
}

constexpr int EpCardCombineRowsMax = 2048;

constexpr bool EpCardCombineOk(const EpCfg& c) {
  return (c.combineBf16Push || EpCombinePush(c)) && c.warpPerBlock == 16 &&
         EpCombinePushOvlAny(c) && !c.ll128 && !c.ll128CombineOnly && c.worldSize >= 8 &&
         c.worldSize % 2 == 0 && c.worldSize < 32 &&
         (EpMaxRecv(c) + c.blockNum - 1) / c.blockNum <= EpCardCombineRowsMax;
}

// Per-warp LDS slab. The metadata tile and the payload tile share it (same
// address, different phases), so its size bounds BOTH -- and the metadata batch
// size is (slab - headroom) / bytes-per-token.
//
// Sizing it off the payload dtype alone is fine until a scale row joins the
// metadata: an fp8 payload halves the slab exactly when per-token metadata grows
// from 52 to 276 bytes, and the batch collapses ~11x.
//
// The floor is EMPIRICAL, and from one shape: hidden 7168, topk 6, EP4, 512
// tokens/rank on gfx1250, where it moved dispatch from 93.1us back to 36.7us.
// The mechanism (a narrower slab shrinks the metadata batch) is general; the
// conclusion that the bf16 width is the right target is not necessarily so for a
// very different hidden size, and this is the first thing to re-measure if one
// shows up.
//
// Capped by the physical LDS rather than by combine's budget: the two are the
// same number today, but for a shared physical reason, not because dispatch
// follows combine.
//
// The dispatch body's static __shared__ arrays take LDS beside the dynamic slabs, so
// the slabs get the ceiling less EpDispatch1250xStaticLdsBytes. A workgroup over the
// ceiling is accepted by the launch and then never scheduled: the dispatch hangs.
constexpr int EpDispatch1250xStaticLdsBytes = 4096;
constexpr int EpDispatch1250xSlabLdsBytes = Ep1250xLdsBytes - EpDispatch1250xStaticLdsBytes;
constexpr int EpDispatch1250xSlabBytes(const EpCfg& c) {
  const int payload = c.hiddenDim * EpElemSize(c.dtype);
  if (c.dtype == EpDType::Fp4x2) {
    constexpr int kFp4Pack = 4;
    const long long packedTotal = (long long)c.warpPerBlock * kFp4Pack * payload;
    return packedTotal <= EpDispatch1250xSlabLdsBytes ? kFp4Pack * payload : payload;
  }
  if (c.scaleBytes <= 0) return payload;
  const int wide = c.hiddenDim * EpElemSize(EpDType::Bf16);
  const long long total = (long long)wide * c.warpPerBlock;
  return (wide > payload && total <= EpDispatch1250xSlabLdsBytes) ? wide : payload;
}
constexpr int EpDispatch1250xMetaSlabBytes(const EpCfg& c) {
  const int slab = EpDispatch1250xSlabBytes(c);
  return ((long long)c.warpPerBlock * 2 * slab <= EpDispatch1250xSlabLdsBytes) ? slab : 0;
}
constexpr int EpDispatch1250xLdsBytes(const EpCfg& c) {
  return c.warpPerBlock * (EpDispatch1250xSlabBytes(c) + EpDispatch1250xMetaSlabBytes(c));
}

// A Cfg that cannot launch is a host-side error, not a kernel that misbehaves.
// rank is not checked: it is a launch argument, so the op layer owns that bound.
constexpr bool EpCfgIsValid(const EpCfg& c) {
  return c.worldSize > 0 && c.hiddenDim > 0 && c.maxTokPerRank > 0 && c.callTokMax >= 0 &&
         c.numExpertPerToken > 0 && c.numExpertPerRank > 0 && c.blockNum > 0 &&
         (c.waveSize == 32 || c.waveSize == 64) && c.warpPerBlock > 0 &&
         EpBlockThreads(c) <= 1024 &&
         // The dedup ballot assumes one lane per top-k slot within a wavefront.
         // worldSize may exceed waveSize (wide EP) but must fit within one
         // block so the combine XDB barrier's thdId < npes poll covers all peers.
         c.numExpertPerToken < c.waveSize && c.worldSize <= EpBlockThreads(c) &&
         // WarpCopy moves whole 16 B chunks.
         (EpTokenBytes(c) % 16) == 0 &&
         // Scale rows are copied as dwords, so the row must be dword-sized.
         c.scaleBytes >= 0 && (c.scaleBytes % 4) == 0 &&
         // aggReserve: lane p of warp 0 reserves destination p, and the blocks
         // arrived pack into the 12 bits above the 20-bit total of a count word.
         (!c.aggReserve || (c.worldSize <= c.waveSize && c.blockNum < 4096)) &&
         (!c.cardDedup || EpCardDedupOk(c)) && (c.cardDedup || c.cardPullBlocks == 0) &&
         (!c.cardFwdMark || (c.cardDedup && c.cardPullBlocks == 0)) &&
         (!c.cardCombine || c.cardDedup || EpCardCombineOk(c)) &&
         // The quantized scatter combine quantizes whole 128-element blocks with 8 lanes
         // a 64-wide wave; either scatter is the portable body's: no push, ll128 or card
         // mode beside it.
         (EpCombineScatter(c) || !c.combineScatterFp4) &&
         (!c.combineScatterPlain || (c.combineScatterQGroup == 0 && !c.combineScatterFp4)) &&
         (!EpCombineScatter(c) || ((c.combineScatterPlain || ((c.combineScatterQGroup == 32 ||
                                                               c.combineScatterQGroup == 128) &&
                                                              c.hiddenDim % 128 == 0)) &&
                                   c.waveSize == 64 && !EpCombinePush(c) && !c.combineBf16Push &&
                                   !c.ll128 && !c.ll128CombineOnly && !c.cardCombine));
}

}  // namespace v2
}  // namespace ops
}  // namespace mori
