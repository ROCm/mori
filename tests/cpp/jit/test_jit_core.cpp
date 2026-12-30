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
// JIT core: no GPU and no hipcc required. These pin the properties the whole
// design rests on -- that a config cannot reach the compiler without also
// reaching the cache key, and that a forgotten field is a compile error.

#include <gtest/gtest.h>

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "mori/jit/v2/compiler.hpp"
#include "mori/jit/v2/plan_api.hpp"
#include "mori/jit/v2/render.hpp"
#include "mori/jit/v2/toolchain.hpp"
#include "mori/jit/v2/util.hpp"
#include "mori/ops/dispatch_combine_v2/ep_asyncll_spec.hpp"
#include "mori/ops/dispatch_combine_v2/ep_cfg.hpp"
#include "mori/ops/dispatch_combine_v2/ep_spec.hpp"
#include "mori/ops/dispatch_combine_v2/ep_v2sdma_spec.hpp"

namespace fs = std::filesystem;
using namespace mori::jit::v2;
using namespace mori::ops::v2;

// --------------------------------------------------------------------------
// FieldCount
// --------------------------------------------------------------------------

namespace {
struct Flat3 {
  int a = 0;
  bool b = false;
  long c = 0;
};
struct Nested {
  int a = 0;
  Flat3 inner{};
  bool z = false;
};
struct Empty {};
}  // namespace

#if MORI_JIT_HAS_FIELD_COUNT
TEST(FieldCount, CountsFlatMembers) { EXPECT_EQ(FieldCount<Flat3>(), 3u); }

TEST(FieldCount, EmptyAggregate) { EXPECT_EQ(FieldCount<Empty>(), 0u); }

// The property the Cfg guards depend on: a nested aggregate is ONE field, not
// its own field count. If brace elision ever started applying here, every
// FieldCount assertion in the Cfg headers would silently need a different number.
TEST(FieldCount, NestedCountsAsOne) { EXPECT_EQ(FieldCount<Nested>(), 3u); }

// The Cfg's own count: if this ever disagrees with VisitFields(EpCfg), a field is
// silently missing from the rendered text -- a wrong kernel, not a stale one.
// Compared against the walk itself, not a literal, so adding a field cannot stale it.
TEST(FieldCount, MatchesEpCfg) {
  const EpCfg c{};
  size_t visited = 0;
  VisitFields(c, c, [&visited](const char*, const auto&, const auto&) { ++visited; });
  EXPECT_EQ(FieldCount<EpCfg>(), visited);
}
#endif

// --------------------------------------------------------------------------
// EpCfg: rendering and geometry.
//
// The whole design rests on the rendered text being the specialisation AND the
// cache key, so these check that every field reaches the text and that host and
// device compute the launch geometry from the same arithmetic.
// --------------------------------------------------------------------------

TEST(Render, DefaultCfgEmitsNoFields) {
  // Only non-default fields are emitted, so adding a field whose default
  // preserves behaviour leaves every existing instance's text -- and therefore
  // its cached .hsaco -- untouched.
  EXPECT_EQ(Render(EpCfg{}), "EpCfg{}");
}

TEST(Render, OnlyNonDefaultFieldsAppear) {
  EpCfg c;
  c.hiddenDim = 1024;
  const std::string t = Render(c);
  EXPECT_NE(t.find(".hiddenDim=1024"), std::string::npos);
  EXPECT_EQ(t.find("worldSize"), std::string::npos);
}

TEST(Render, EveryScalarFieldReachesTheText) {
  // The load-bearing one: a field that does not reach the text is a field the
  // kernel never sees, which is a silently WRONG kernel rather than a stale
  // cache entry. Perturb each field in turn and require the text to change.
  const EpCfg base;
  auto differs = [&](const EpCfg& c, const char* what) {
    EXPECT_NE(Render(c), Render(base)) << what << " does not reach the rendered text";
  };
  EpCfg c;
  c = base;
  c.worldSize = 4;
  differs(c, "worldSize");
  c = base;
  c.hiddenDim = 1024;
  differs(c, "hiddenDim");
  c = base;
  c.maxTokPerRank = 256;
  differs(c, "maxTokPerRank");
  c = base;
  c.numExpertPerRank = 16;
  differs(c, "numExpertPerRank");
  c = base;
  c.numExpertPerToken = 4;
  differs(c, "numExpertPerToken");
  c = base;
  c.maxRecv = 2048;
  differs(c, "maxRecv");
  c = base;
  c.dtype = EpDType::Fp32;
  differs(c, "dtype");
  c = base;
  c.blockNum = 32;
  differs(c, "blockNum");
  c = base;
  c.warpPerBlock = 4;
  differs(c, "warpPerBlock");
  c = base;
  c.waveSize = 32;
  differs(c, "waveSize");
  c = base;
  c.useWeights = false;
  differs(c, "useWeights");
  c = base;
  c.callTokMax = 64;
  differs(c, "callTokMax");
  c = base;
  c.ll128 = true;
  differs(c, "ll128");
  c = base;
  c.ll128CombineOnly = true;
  differs(c, "ll128CombineOnly");
  c = base;
  c.replay = true;
  differs(c, "replay");
  c = base;
  c.combineScatterPlain = true;
  differs(c, "combineScatterPlain");
}

TEST(Geometry, BlockThreadsIsWarpsTimesWave) {
  EpCfg c;
  c.warpPerBlock = 8;
  c.waveSize = 64;
  EXPECT_EQ(EpBlockThreads(c), 512);
  c.waveSize = 32;  // gfx12xx
  EXPECT_EQ(EpBlockThreads(c), 256);
}

TEST(Geometry, CombineSharedMemCoversOnePointerArrayPerWarp) {
  EpCfg c;
  c.warpPerBlock = 8;
  c.numExpertPerToken = 8;
  c.useWeights = true;  // srcPtrs + srcWeightPtrs
  EXPECT_EQ(EpCombineSharedBytes(c), int(sizeof(void*)) * 8 * 8 * 2);
  c.useWeights = false;  // srcPtrs only
  EXPECT_EQ(EpCombineSharedBytes(c), int(sizeof(void*)) * 8 * 8);
}

TEST(Geometry, WorkgroupLdsOverTheLimitIsRefused) {
  EXPECT_NO_THROW(CheckWorkgroupLds("k", 0, 327680, 327680));
  EXPECT_NO_THROW(CheckWorkgroupLds("k", 48, 327680, 0));  // limit unknown
  try {
    CheckWorkgroupLds("k", 48, 327680, 327680);
    FAIL() << "48 B over the limit was accepted";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("48 B static + 327680 B dynamic"), std::string::npos)
        << e.what();
  }
}

TEST(Geometry, Dispatch1250xSlabsLeaveRoomForTheStaticLds) {
  EpCfg c;
  c.worldSize = 4;
  c.numExpertPerToken = 6;
  c.waveSize = 32;
  c.warpPerBlock = 16;
  // 5120 used to take the metadata slab too: 16 x 2 x 10240 B, all of the LDS.
  const std::pair<int, int> want[] = {
      {4096, 262144}, {5120, 163840}, {6144, 196608}, {7168, 229376}};
  for (const auto& [hidden, bytes] : want) {
    c.hiddenDim = hidden;
    EXPECT_EQ(EpDispatch1250xLdsBytes(c), bytes) << hidden;
    EXPECT_LE(EpDispatch1250xLdsBytes(c) + EpDispatch1250xStaticLdsBytes, Ep1250xLdsBytes);
  }
}

// ROCm/mori#951: a fixed 16-warp dispatch default asks 458752 B of a 327680 B
// workgroup at fp32 7168, which the launch accepts and then never schedules. The
// bound is the slab a row takes, not the dtype: bf16 at 10240 hits it too.
TEST(Geometry, Dispatch1250xDefaultWarpsFitTheSlabs) {
  EpRequest req;
  const struct {
    int hidden;
    EpDType dtype;
    int warps;
  } want[] = {
      {7168, EpDType::Bf16, 16}, {7168, EpDType::Fp32, 8},  {10240, EpDType::Bf16, 8},
      {10240, EpDType::Fp32, 4}, {4096, EpDType::Fp32, 16}, {7168, EpDType::Fp8, 16},
  };
  for (const auto& w : want) {
    req.hiddenDim = w.hidden;
    req.dtype = w.dtype;
    const EpCfg c = MakeEpCfg("gfx1250", req, EpKernelKind::Dispatch);
    EXPECT_EQ(c.warpPerBlock, w.warps) << w.hidden << " dtype " << static_cast<int>(w.dtype);
    EXPECT_LE(EpDispatch1250xLdsBytes(c) + EpDispatch1250xStaticLdsBytes, Ep1250xLdsBytes);
  }
  // Only the arch with the LDS slabs, and only dispatch.
  req.hiddenDim = 7168;
  req.dtype = EpDType::Fp32;
  EXPECT_EQ(MakeEpCfg("gfx950", req, EpKernelKind::Dispatch).warpPerBlock, 16);
  EXPECT_EQ(MakeEpCfg("gfx1250", req, EpKernelKind::Combine).warpPerBlock, 8);
  // A geometry the caller pinned is its own.
  req.warpPerBlock = 16;
  EXPECT_EQ(MakeEpCfg("gfx1250", req, EpKernelKind::Dispatch).warpPerBlock, 16);
}

TEST(Geometry, ValidityRejectsWhatTheKernelCannotRun) {
  EpCfg ok;
  EXPECT_TRUE(EpCfgIsValid(ok));

  EpCfg c = ok;
  c.hiddenDim = 7;  // token bytes not 16 B aligned; WarpCopy moves whole vec4s
  EXPECT_FALSE(EpCfgIsValid(c));

  c = ok;
  c.numExpertPerToken = 64;  // the dedup ballot needs topk < waveSize
  EXPECT_FALSE(EpCfgIsValid(c));

  // Wide EP: worldSize > waveSize is valid when it fits within one block.
  c = ok;
  c.worldSize = 64;
  c.waveSize = 32;
  c.warpPerBlock = 2;  // blockDim = 64 >= worldSize
  EXPECT_TRUE(EpCfgIsValid(c));

  c = ok;
  c.worldSize = 48;
  c.waveSize = 32;
  c.warpPerBlock = 2;
  EXPECT_TRUE(EpCfgIsValid(c));

  // Still reject worldSize > blockDim.
  c = ok;
  c.worldSize = 128;
  c.waveSize = 32;
  c.warpPerBlock = 2;  // blockDim = 64 < 128
  EXPECT_FALSE(EpCfgIsValid(c));

  c = ok;
  // A cap below the worst case is valid: dispatch drops the slots past it.
  c.maxRecv = ok.worldSize * ok.maxTokPerRank - 1;
  EXPECT_TRUE(EpCfgIsValid(c));
  EXPECT_TRUE(EpRecvCapped(c));

  c = ok;
  c.warpPerBlock = 64;  // 64 * 64 > 1024 threads
  EXPECT_FALSE(EpCfgIsValid(c));
}

// --------------------------------------------------------------------------
// Sizes a caller allocates. Pinned to what hip_backend's Python mirrors computed
// before C++ owned them: a change here moves an arena region or the staging.
// --------------------------------------------------------------------------

namespace {
// hidden 7168, topk 8, 128 tokens per rank, bf16 combine, wave32 (gfx1250).
EpCfg PushCfg(int worldSize, bool fp8, bool f32Scale) {
  EpCfg c;
  c.worldSize = worldSize;
  c.waveSize = 32;
  c.combineFp4 = !fp8;
  c.combineFp8 = fp8;
  c.combineFp4F32Scale = f32Scale;
  return c;
}
}  // namespace

TEST(Sizes, StagingMatchesThePinnedLayout) {
  EpCfg c;
  c.worldSize = 8;
  c.maxRecv = 4096;
  c.scaleBytes = 224;
  EXPECT_EQ(EpStagingTotalBytes(c), 12746752u);
  c.scaleBytes = 0;
  EXPECT_EQ(EpStagingTotalBytes(c), 4358144u);
  c.numExpertPerToken = 16;
  EXPECT_EQ(EpStagingTotalBytes(c), 4358144u);
  c.numExpertPerToken = 17;  // past 16 experts a staged row doubles
  EXPECT_EQ(EpStagingTotalBytes(c), 8552448u);
  c.numExpertPerToken = 8;
  c.worldSize = 32;
  c.scaleBytes = 224;
  EXPECT_EQ(EpStagingTotalBytes(c), 50987008u);
  c.worldSize = 1;
  c.maxRecv = 7;
  c.scaleBytes = 0;
  EXPECT_EQ(EpStagingTotalBytes(c), 5248u);
}

TEST(Sizes, PushWireRowsAndLanding) {
  EXPECT_EQ(EpCombinePushWireBytes(PushCfg(8, false, false)), 3840);  // 3584 + 224 scales
  EXPECT_EQ(EpCombinePushWireBytes(PushCfg(8, false, true)), 3840);   // f32 per 128
  EXPECT_EQ(EpCombinePushWireBytes(PushCfg(8, true, false)), 7424);   // 7168 + 224
  EXPECT_EQ(EpCombinePushLandRows(PushCfg(8, false, false)), 128 * 8);
  EXPECT_EQ(EpCombinePushLandRows(PushCfg(4, false, false)), 128 * 4);  // min(ws, topk)
  EXPECT_EQ(EpCombinePushLandOff(PushCfg(8, false, false)), 8u * 128 * 7168 * 2);
}

TEST(Sizes, OutTokCarriesTheLandingAndTheRowFlags) {
  EpCfg pull;
  EXPECT_EQ(EpRegionOutTokBytes(pull), 14680064u);
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(8, false, false)), 18620416u);
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(8, true, false)), 22290432u);
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(4, false, false)), 9310208u);
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(2, false, false)), 4653056u);  // < 4 ranks: no flags
  // No overlapped reduce, so no flags; the Python mirror reserved them anyway.
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(8, false, true)), 18620416u - 1024 * 8);
  EXPECT_EQ(EpRegionOutTokBytes(PushCfg(64, false, false)), 121380864u - 1024 * 8);
}

TEST(Sizes, RegionsFollowTheRecvCapacity) {
  EpCfg c;  // ws 8, 128 tok/rank -> 1024 slots, topk 8
  c.scaleBytes = 224;
  EXPECT_EQ(EpRegionTokOffBytes(c), 4u);
  EXPECT_EQ(EpRegionTokOff1250xBytes(c), 256u + 8 * 8 * 4);
  EXPECT_EQ(EpRegionRecvNumBytes(c), 2u * 8 * 4);
  EXPECT_EQ(EpRegionRecvToSrcBytes(c), 1024u * 4);
  EXPECT_EQ(EpRegionOutIdxBytes(c), 1024u * 8 * 4);
  EXPECT_EQ(EpRegionOutWtsBytes(c), 1024u * 8 * 4);
  EXPECT_EQ(EpRegionDispOutBytes(c), 1024u * 7168 * 2);
  EXPECT_EQ(EpRegionXdbBytes(c), 8u * 8);
  EXPECT_EQ(EpRegionOutScalesBytes(c), 1024u * 256);  // padded to 128 B
  c.scaleBytes = 0;
  EXPECT_EQ(EpRegionOutScalesBytes(c), 0u);
  c.worldSize = 16;
  EXPECT_EQ(EpRegionTokOff1250xBytes(c), 4u);
}

TEST(Sha256, KnownVectors) {
  EXPECT_EQ(HexDigest(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(HexDigest("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(Sha256, SurvivesBlockBoundaries) {
  // 55/56/64/119/120 straddle the padding cases in Final().
  for (size_t n : {55u, 56u, 57u, 63u, 64u, 65u, 119u, 120u, 128u}) {
    const std::string s(n, 'x');
    Sha256 chunked;
    for (char ch : s) chunked.Update(&ch, 1);
    EXPECT_EQ(chunked.HexDigest(), HexDigest(s)) << "length " << n;
  }
}

TEST(Sha256, TruncationIsAPrefix) {
  const std::string full = HexDigest("mori");
  EXPECT_EQ(HexDigest("mori", 24), full.substr(0, 24));
}

// --------------------------------------------------------------------------
// Atomic publication
// --------------------------------------------------------------------------

class FsUtilTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = fs::temp_directory_path() /
            ("mori_jit_test_" + std::to_string(::getpid()) + "_" + std::to_string(counter_++));
    MakeDirs(root_.string());
  }
  void TearDown() override { SafeRemoveAll(root_.string()); }
  fs::path root_;
  static std::atomic<int> counter_;
};
std::atomic<int> FsUtilTest::counter_{0};

TEST_F(FsUtilTest, PublishMovesTheWholeDirectory) {
  const std::string tmp = MakeUniqueTempDir((root_ / "tmp").string(), "k");
  ASSERT_FALSE(tmp.empty());
  ASSERT_TRUE(WriteFileSynced(tmp + "/kernel.hsaco", "binary"));
  const std::string finalDir = (root_ / "cache" / "kernel.abc").string();

  EXPECT_TRUE(PublishDir(tmp, finalDir));
  EXPECT_TRUE(fs::is_regular_file(finalDir + "/kernel.hsaco"));
  EXPECT_FALSE(fs::exists(tmp));
}

TEST_F(FsUtilTest, LosingTheRaceLeavesTheWinnersCopyAndCleansUp) {
  const std::string finalDir = (root_ / "cache" / "kernel.abc").string();
  const std::string first = MakeUniqueTempDir((root_ / "tmp").string(), "k");
  ASSERT_TRUE(WriteFileSynced(first + "/kernel.hsaco", "winner"));
  ASSERT_TRUE(PublishDir(first, finalDir));

  const std::string second = MakeUniqueTempDir((root_ / "tmp").string(), "k");
  ASSERT_TRUE(WriteFileSynced(second + "/kernel.hsaco", "loser"));
  EXPECT_FALSE(PublishDir(second, finalDir));

  std::string content;
  ASSERT_TRUE(ReadFile(finalDir + "/kernel.hsaco", &content));
  EXPECT_EQ(content, "winner");
  EXPECT_FALSE(fs::exists(second));  // the loser cleans up after itself
}

TEST_F(FsUtilTest, ConcurrentPublishersProduceExactlyOneWinner) {
  const std::string finalDir = (root_ / "cache" / "kernel.race").string();
  constexpr int kThreads = 16;
  std::atomic<int> winners{0};
  std::vector<std::thread> ts;
  for (int i = 0; i < kThreads; ++i) {
    ts.emplace_back([&, i] {
      const std::string tmp = MakeUniqueTempDir((root_ / "tmp").string(), "k");
      if (tmp.empty()) return;
      WriteFileSynced(tmp + "/kernel.hsaco", "content-" + std::to_string(i));
      if (PublishDir(tmp, finalDir)) winners.fetch_add(1);
    });
  }
  for (auto& t : ts) t.join();

  EXPECT_EQ(winners.load(), 1);
  EXPECT_TRUE(fs::is_regular_file(finalDir + "/kernel.hsaco"));
  // Nothing left behind: every loser removed its own temp directory.
  int leftovers = 0;
  std::error_code ec;
  for (auto& e : fs::directory_iterator(root_ / "tmp", ec)) {
    (void)e;
    ++leftovers;
  }
  EXPECT_EQ(leftovers, 0);
}

TEST_F(FsUtilTest, UniqueTempDirsDoNotCollide) {
  std::set<std::string> seen;
  for (int i = 0; i < 64; ++i) {
    const std::string d = MakeUniqueTempDir((root_ / "tmp").string(), "k");
    ASSERT_FALSE(d.empty());
    EXPECT_TRUE(seen.insert(d).second) << d;
  }
}

// --------------------------------------------------------------------------
// Subprocess
// --------------------------------------------------------------------------

TEST(Process, CapturesStdoutAndExitCode) {
  CommandResult r = RunProgram({"/bin/sh", "-c", "printf hello; exit 3"});
  EXPECT_EQ(r.exitCode, 3);
  EXPECT_EQ(r.output, "hello");
}

TEST(Process, CapturesStderr) {
  CommandResult r = RunProgram({"/bin/sh", "-c", "printf oops >&2"});
  EXPECT_EQ(r.exitCode, 0);
  EXPECT_EQ(r.output, "oops");
}

TEST(Process, ArgumentsAreNotShellInterpreted) {
  // A path containing shell metacharacters must reach the program verbatim --
  // this is why the compiler is invoked with an argv vector, not a command line.
  CommandResult r = RunProgram({"/bin/echo", "a b; rm -rf /", "$HOME"});
  EXPECT_EQ(r.exitCode, 0);
  EXPECT_EQ(r.output, "a b; rm -rf / $HOME\n");
}

TEST(Process, MissingProgramIsAnError) {
  CommandResult r = RunProgram({"/nonexistent/mori-not-a-program"});
  EXPECT_NE(r.exitCode, 0);
}

// --------------------------------------------------------------------------
// Two-level dispatch: tuned table, then the shape-agnostic fallback.
// Needs no GPU -- MakeCombineCfg takes the arch as a parameter.
// --------------------------------------------------------------------------

// NIC. A GDA build links NIC-specific cco bitcode, so the NIC is a codegen
// input; the old path recorded it only in a hand-spelled `<arch>_<nic>`
// directory name, which is a key that a rename can lose.
// --------------------------------------------------------------------------

namespace {
// Enough of a toolchain for CacheDirFor; no GPU and no hipcc are touched.
Toolchain FakeToolchain(const std::string& arch, const std::string& nic) {
  Toolchain tc;
  tc.arch = arch;
  tc.nic = nic;
  tc.hipcc = "/nonexistent/hipcc";
  tc.rocmPath = "/opt/rocm";
  tc.sourceRoot = "/nonexistent/src";
  tc.cacheRoot = "/tmp/mori-jit-test";
  tc.signature = "test";
  return tc;
}

struct ToolchainOverride {
  explicit ToolchainOverride(const Toolchain& tc) { SetToolchainForTesting(tc); }
  ~ToolchainOverride() { SetToolchainForTesting(Toolchain{}); }
};

std::string CacheDirWith(const std::string& arch, const std::string& nic) {
  ToolchainOverride guard(FakeToolchain(arch, nic));
  return mori::jit::v2::Compiler::Instance().CacheDirFor("combine_reduce", "constexpr int x = 1;",
                                                         {});
}
}  // namespace

// --------------------------------------------------------------------------
// The exported symbol name. One symbol per kernel used to be the design; it made
// every row in a profile read "mori_jit_entry", so dispatch, combine and each
// tuned geometry of both were indistinguishable.
// --------------------------------------------------------------------------

TEST(EntryName, RenderedSourceExportsTheNameTheLoaderAsksFor) {
  // The invariant that replaces "the name is a fixed literal": whatever EntryName
  // says is what the TU defines, because Prepare() passes the same string to
  // hipModuleGetFunction. If these two ever drift, every launch fails with
  // "not found" -- but only on a machine with a GPU, which is late.
  ToolchainOverride guard(FakeToolchain("gfx942", "mlx5"));
  const EpCfg cfg;
  for (const auto& [entry, src] : {std::pair{mori::ops::v2::EpDispatchSpec::EntryName(cfg),
                                             mori::ops::v2::EpDispatchSpec::RenderSource(cfg)},
                                   std::pair{mori::ops::v2::EpCombineSpec::EntryName(cfg),
                                             mori::ops::v2::EpCombineSpec::RenderSource(cfg)}}) {
    EXPECT_NE(src.find(entry + "(EpArgs args)"), std::string::npos)
        << "rendered TU does not define " << entry;
  }
}

TEST(EntryName, DistinguishesWhatAProfileNeedsToTellApart) {
  ToolchainOverride guard(FakeToolchain("gfx942", "mlx5"));
  const EpCfg base;
  const std::string dispatch = mori::ops::v2::EpDispatchSpec::EntryName(base);
  EXPECT_NE(dispatch, mori::ops::v2::EpCombineSpec::EntryName(base));

  // Geometry is the one that matters most in practice: the tuning schedule picks a
  // different (block, warp) per token count, so a single op contributes several
  // kernels to one trace and they are not interchangeable.
  auto renamed = [&](auto mutate, const char* what) {
    EpCfg c = base;
    mutate(c);
    EXPECT_NE(mori::ops::v2::EpDispatchSpec::EntryName(c), dispatch)
        << what << " is not visible in the kernel name";
  };
  renamed([](EpCfg& c) { c.blockNum *= 2; }, "blockNum");
  renamed([](EpCfg& c) { c.warpPerBlock *= 2; }, "warpPerBlock");
  renamed([](EpCfg& c) { c.worldSize = 4; }, "worldSize");
  renamed([](EpCfg& c) { c.hiddenDim = 1024; }, "hiddenDim");
  renamed([](EpCfg& c) { c.numExpertPerToken = 4; }, "numExpertPerToken");
  renamed([](EpCfg& c) { c.dtype = mori::ops::v2::EpDType::Fp8; }, "dtype");
}

TEST(EntryName, IsALegalSymbol) {
  ToolchainOverride guard(FakeToolchain("gfx942", "mlx5"));
  const std::string n = mori::ops::v2::EpDispatchSpec::EntryName(EpCfg{});
  ASSERT_FALSE(n.empty());
  EXPECT_FALSE(std::isdigit(static_cast<unsigned char>(n[0])));
  for (char ch : n) {
    EXPECT_TRUE(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_')
        << "'" << ch << "' cannot appear in a C identifier: " << n;
  }
}

TEST(Nic, ForksTheCacheKey) {
  // Same source, same arch, different NIC -> different digest, not just a
  // different directory. A digest collision here would mean an mlx5 build could
  // serve a bnxt process.
  const std::string none = CacheDirWith("gfx942", "none");
  const std::string mlx5 = CacheDirWith("gfx942", "mlx5");
  const std::string bnxt = CacheDirWith("gfx942", "bnxt");

  EXPECT_NE(fs::path(none).filename(), fs::path(mlx5).filename());
  EXPECT_NE(fs::path(mlx5).filename(), fs::path(bnxt).filename());
}

TEST(Nic, AppearsInTheDirectoryNameForHumans) {
  EXPECT_EQ(fs::path(CacheDirWith("gfx950", "mlx5")).parent_path().filename(), "gfx950_mlx5");
  EXPECT_EQ(fs::path(CacheDirWith("gfx950", "")).parent_path().filename(), "gfx950_none");
}

TEST(Nic, ArchAndNicAreIndependentComponents) {
  // gfx942+mlx5 must not collide with gfx950+mlx5 or with gfx942+bnxt.
  std::set<std::string> digests;
  for (const char* arch : {"gfx942", "gfx950"}) {
    for (const char* nic : {"none", "mlx5", "bnxt"}) {
      digests.insert(fs::path(CacheDirWith(arch, nic)).filename().string());
    }
  }
  EXPECT_EQ(digests.size(), 6u);
}

// --------------------------------------------------------------------------
// AsyncLL protocol selection is part of a plan, not a mutable process-wide
// codegen switch. These tests render and hash only; no GPU/compiler is invoked.
// --------------------------------------------------------------------------

namespace {
EpInterNodeCfg AsyncLLCfgForMode(int mode) {
  EpInterNodeRequest request;
  request.worldSize = 4;
  request.gpuPerNode = 4;
  request.asyncLlMode = mode;
  return MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                            EpInterNodeFamily::AsyncLL);
}

struct ScopedEnvValue {
  ScopedEnvValue(const char* name, const char* value) : name_(name) {
    const char* previous = std::getenv(name);
    present_ = previous != nullptr;
    if (previous) previous_ = previous;
    ::setenv(name, value, 1);
  }
  ~ScopedEnvValue() {
    if (present_) {
      ::setenv(name_.c_str(), previous_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  std::string name_;
  std::string previous_;
  bool present_ = false;
};
}  // namespace

TEST(AsyncLLMode, BareRequestDefaultsToLegacyAndSchemaIncludesMode) {
  EXPECT_EQ(EpInterNodeRequest{}.asyncLlMode, 0);
  EXPECT_EQ(EpInterNodeCfg{}.asyncLlMode, 0);
  EXPECT_EQ(AsyncLLCfgForMode(0).asyncLlMode, 0);
  EXPECT_NE(EpInterNodeRequestSchema().find("asyncLlMode:i32=0"), std::string::npos);
}

TEST(AsyncLLMode, FactoryPreservesModeWithoutChangingDeviceConfiguration) {
  const auto legacy = AsyncLLCfgForMode(0);
  for (int mode : {0, 1, 2}) {
    const auto cfg = AsyncLLCfgForMode(mode);
    EXPECT_EQ(cfg.asyncLlMode, mode);
    EXPECT_EQ(Render(cfg.kernelCfg), Render(legacy.kernelCfg));
    EXPECT_NE(Describe(cfg).find("asyncLlMode=" + std::to_string(mode) + "\n"), std::string::npos);
    if (mode != 0) {
      EXPECT_NE(Render(cfg).find(".asyncLlMode=" + std::to_string(mode)), std::string::npos);
      EXPECT_FALSE(cfg == legacy);
    }
  }
}

TEST(AsyncLLMode, FactoryRejectsInvalidAndIncompatibleModes) {
  for (int mode : {-1, 3}) EXPECT_THROW(AsyncLLCfgForMode(mode), std::runtime_error);

  EpInterNodeRequest request;
  for (int mode : {1, 2}) {
    request.asyncLlMode = mode;
    EXPECT_THROW(MakeEpInterNodeCfg("gfx942", request, EpInterNodeKernel::Dispatch),
                 std::runtime_error);
    request.worldSize = 16;
    EXPECT_THROW(MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                                    EpInterNodeFamily::AsyncLL),
                 std::runtime_error);
    request.worldSize = 8;
  }
  request.worldSize = 16;
  request.asyncLlMode = 0;
  EXPECT_NO_THROW(MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                                     EpInterNodeFamily::AsyncLL));
}

TEST(AsyncLLMode, FusedReceiveGridIsCappedAtHalfTheDeviceByDefault) {
  const auto kinds = {EpAsyncLLKernel::DispatchRecvCopy, EpAsyncLLKernel::CombineRecvCopy};
  // Only the fused mode resolves a ceiling, and only its receive copies use it.
  for (int mode : {0, 1}) {
    const auto cfg = AsyncLLCfgForMode(mode);
    EXPECT_EQ(cfg.asyncLlFusedRecvBlocks, 0);
    for (const auto kind : kinds) {
      EXPECT_EQ(EpAsyncLLGeometry(cfg, kind).gridX, static_cast<unsigned>(cfg.mpCount));
    }
  }
  const auto fused = AsyncLLCfgForMode(2);
  EXPECT_EQ(fused.asyncLlFusedRecvBlocks, fused.mpCount / 2);
  for (const auto kind : kinds) {
    EXPECT_EQ(EpAsyncLLGeometry(fused, kind).gridX, static_cast<unsigned>(fused.mpCount / 2));
  }
  EXPECT_EQ(EpAsyncLLGeometry(fused, EpAsyncLLKernel::CombineSendCopy).gridX,
            static_cast<unsigned>(fused.mpCount));

  // An explicit ceiling is aligned down to worldSize and never widens the grid.
  EpInterNodeRequest request;
  request.worldSize = 4;
  request.gpuPerNode = 4;
  request.asyncLlMode = 2;
  for (const auto& [blocks, grid] : std::vector<std::pair<int, int>>{{10, 8}, {1, 4}, {1000, 64}}) {
    request.asyncLlFusedRecvBlocks = blocks;
    const auto cfg = MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                                        EpInterNodeFamily::AsyncLL);
    EXPECT_EQ(cfg.asyncLlFusedRecvBlocks, blocks);
    EXPECT_EQ(EpAsyncLLGeometry(cfg, EpAsyncLLKernel::DispatchRecvCopy).gridX,
              static_cast<unsigned>(grid));
  }

  request.asyncLlFusedRecvBlocks = -1;
  EXPECT_THROW(MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                                  EpInterNodeFamily::AsyncLL),
               std::runtime_error);
  request.asyncLlMode = 1;
  request.asyncLlFusedRecvBlocks = 16;
  EXPECT_THROW(MakeEpInterNodeCfg("gfx1250", request, EpInterNodeKernel::Dispatch,
                                  EpInterNodeFamily::AsyncLL),
               std::runtime_error);
}

TEST(AsyncLLMode, SegmentedDispatchReceiveGridCoversTwoRowsPerThread) {
  EpInterNodeRequest request;
  request.worldSize = 8;
  request.gpuPerNode = 8;
  request.mpCount = 256;
  request.warpPerBlock = 16;
  const auto make = [&](const char* arch) {
    return MakeEpInterNodeCfg(arch, request, EpInterNodeKernel::Dispatch,
                              EpInterNodeFamily::AsyncLL);
  };
  for (const auto& [tokens, grid] :
       std::vector<std::pair<int, unsigned>>{{128, 8}, {4096, 16}, {16384, 64}, {65536, 256}}) {
    request.maxNumInpTokenPerRank = tokens;
    const auto cfg = make("gfx950");
    const auto finalize = EpAsyncLLGeometry(cfg, EpAsyncLLKernel::DispatchRecvFinalizeSeg);
    ASSERT_EQ(finalize.blockX, 1024u);
    EXPECT_EQ(finalize.gridX, grid) << tokens;
    // The receive that copies tokens keeps the device.
    EXPECT_EQ(EpAsyncLLGeometry(cfg, EpAsyncLLKernel::CombineRecvCopySeg).gridX, 256u);
  }
  // The largest round follows the receive bound: 16384 total rows over 8 ranks.
  request.maxNumInpTokenPerRank = 16384;
  request.maxTotalRecvTokens = 16384;
  EXPECT_EQ(EpAsyncLLGeometry(make("gfx950"), EpAsyncLLKernel::DispatchRecvFinalizeSeg).gridX, 8u);
  request.maxTotalRecvTokens = 0;
  // A receive ceiling still applies on top.
  request.asyncLlRecvBlocks = 16;
  EXPECT_EQ(EpAsyncLLGeometry(make("gfx950"), EpAsyncLLKernel::DispatchRecvFinalizeSeg).gridX, 16u);
  // gfx1250 (wave32) runs the untrimmed body and keeps the whole device.
  request.asyncLlRecvBlocks = 0;
  request.maxNumInpTokenPerRank = 128;
  EXPECT_EQ(EpAsyncLLGeometry(make("gfx1250"), EpAsyncLLKernel::DispatchRecvFinalizeSeg).gridX,
            256u);
}

TEST(AsyncLLMode, DirectSendTransferSplitsPeersByTheSendCeiling) {
  EpInterNodeRequest request;
  request.worldSize = 8;
  request.gpuPerNode = 8;
  request.mpCount = 256;
  request.asyncLlMode = 1;
  request.asyncLlDirect = true;
  const auto grid = [&](bool fuseMeta, int sendBlocks) {
    request.asyncLlFuseMeta = fuseMeta;
    request.asyncLlSendBlocks = sendBlocks;
    return EpAsyncLLGeometry(MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                                EpInterNodeFamily::AsyncLL),
                             EpAsyncLLKernel::DispatchSendTransferSeg)
        .gridX;
  };
  EXPECT_EQ(grid(true, 0), 8u);  // no ceiling: one block per peer
  EXPECT_EQ(grid(true, 8), 8u);
  EXPECT_EQ(grid(true, 32), 32u);  // four per peer
  EXPECT_EQ(grid(true, 36), 32u);  // rounded down to the world size
  EXPECT_EQ(grid(false, 32), 8u);  // only the fused-metadata transfer shares its peers
}

TEST(AsyncLLMode, ReceiveEntryAndDefinesUseThePlanMode) {
  for (const auto kind : {EpAsyncLLKernel::DispatchRecvCopy, EpAsyncLLKernel::CombineRecvCopy}) {
    const std::string stem = kind == EpAsyncLLKernel::DispatchRecvCopy ? "EpDispatchAsyncLLRecvCopy"
                                                                       : "EpCombineAsyncLLRecvCopy";
    for (int mode : {0, 1, 2}) {
      const auto cfg = AsyncLLCfgForMode(mode);
      const std::string entry = EpAsyncLLEntryName(cfg, kind);
      const std::string source = EpAsyncLLRenderSource(cfg, kind);
      EXPECT_NE(source.find("#define MORI_ASYNCLL_EARLY_NOTIFY " + std::to_string(mode > 0)),
                std::string::npos);
      EXPECT_NE(source.find("#define MORI_ASYNCLL_FUSED_RECV " + std::to_string(mode == 2)),
                std::string::npos);
      const std::string macro =
          mode == 2 ? "MORI_EP_INTERNODE_CCO_ENTRY(" : "MORI_EP_INTERNODE_CCO_ENTRY_LOCAL(";
      const std::string body = stem + (mode == 2 ? "Fused_body" : "_body");
      EXPECT_NE(source.find(macro + entry + ", " + body + ")"), std::string::npos);
    }
  }
}

TEST(AsyncLLMode, RendererRejectsUnsafeHandBuiltConfigurations) {
  for (int mode : {-1, 3}) {
    auto cfg = AsyncLLCfgForMode(0);
    cfg.asyncLlMode = mode;
    EXPECT_THROW(EpAsyncLLRenderSource(cfg, EpAsyncLLKernel::DispatchRecvCopy), std::runtime_error);
  }
  for (int mode : {1, 2}) {
    auto cfg = AsyncLLCfgForMode(mode);
    EXPECT_THROW(EpInterNodeRenderSource(cfg, EpInterNodeKernel::Dispatch), std::runtime_error);
    for (const auto kind :
         {EpAsyncLLKernel::DispatchSendCopyLsa, EpAsyncLLKernel::DispatchSendTransferLsa,
          EpAsyncLLKernel::DispatchRecvTransferLsa, EpAsyncLLKernel::CombineSendTransferLsa,
          EpAsyncLLKernel::CombineRecvTransferLsa}) {
      EXPECT_THROW(EpAsyncLLRenderSource(cfg, kind), std::runtime_error);
    }
    cfg.kernelCfg.worldSize = 8;
    EXPECT_THROW(EpAsyncLLRenderSource(cfg, EpAsyncLLKernel::DispatchRecvCopy), std::runtime_error);
  }
}

TEST(AsyncLLMode, ProtocolForksCacheButGeometryDoesNot) {
  ToolchainOverride guard(FakeToolchain("gfx1250", "mlx5"));
  for (const auto kind : {EpAsyncLLKernel::DispatchRecvCopy, EpAsyncLLKernel::CombineRecvCopy}) {
    std::set<std::string> keys;
    for (int mode : {0, 1, 2}) {
      auto cfg = AsyncLLCfgForMode(mode);
      const auto source = EpAsyncLLRenderSource(cfg, kind);
      // Deliberately hold the name constant: the generated source must carry
      // the mode even independently of the profile-facing entry-name prefix.
      keys.insert(Compiler::Instance().CacheDirFor("asyncll_mode_test", source, {}));
      cfg.mpCount *= 2;
      cfg.warpPerBlock *= 2;
      EXPECT_EQ(EpAsyncLLRenderSource(cfg, kind), source);
    }
    EXPECT_EQ(keys.size(), 3u);
  }
}

TEST(AsyncLLMode, ExistingPlanIsUnaffectedByEnvironmentChanges) {
  for (int mode : {0, 1, 2}) {
    const auto cfg = AsyncLLCfgForMode(mode);
    const auto kind = EpAsyncLLKernel::DispatchRecvCopy;
    const auto entry = EpAsyncLLEntryName(cfg, kind);
    const auto source = EpAsyncLLRenderSource(cfg, kind);
    for (const char* value : {"0", "1"}) {
      ScopedEnvValue early("MORI_ASYNCLL_EARLY_NOTIFY", value);
      ScopedEnvValue fused("MORI_ASYNCLL_FUSED_RECV", value);
      EXPECT_EQ(EpAsyncLLEntryName(cfg, kind), entry);
      EXPECT_EQ(EpAsyncLLRenderSource(cfg, kind), source);
    }
  }
}

TEST(AsyncLLMode, FuseMetaNeedsDirectAndForksEntryAndSource) {
  EpInterNodeRequest request;
  request.worldSize = 4;
  request.gpuPerNode = 4;
  request.asyncLlMode = 1;
  request.asyncLlFuseMeta = true;
  EXPECT_THROW(MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                  EpInterNodeFamily::AsyncLL),
               std::runtime_error);
  request.asyncLlDirect = true;
  const auto fuse = MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                       EpInterNodeFamily::AsyncLL);
  request.asyncLlFuseMeta = false;
  const auto plain = MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                        EpInterNodeFamily::AsyncLL);
  EXPECT_TRUE(fuse.asyncLlFuseMeta);
  EXPECT_NE(Describe(fuse).find("asyncLlFuseMeta=true\n"), std::string::npos);
  EXPECT_NE(EpInterNodeRequestSchema().find("asyncLlFuseMeta:b=0"), std::string::npos);
  for (const auto kind :
       {EpAsyncLLKernel::DispatchSlotAssign, EpAsyncLLKernel::DispatchSendTransferSeg}) {
    EXPECT_NE(EpAsyncLLEntryName(fuse, kind).find("fusemeta_"), std::string::npos);
    EXPECT_EQ(EpAsyncLLEntryName(plain, kind).find("fusemeta_"), std::string::npos);
    EXPECT_NE(EpAsyncLLRenderSource(fuse, kind).find("#define MORI_ASYNCLL_FUSE_META 1\n"),
              std::string::npos);
    EXPECT_NE(EpAsyncLLRenderSource(plain, kind).find("#define MORI_ASYNCLL_FUSE_META 0\n"),
              std::string::npos);
  }
  // A hand-built cfg goes through the same check in the render funnel.
  auto hand = fuse;
  hand.asyncLlDirect = false;
  EXPECT_THROW(EpAsyncLLRenderSource(hand, EpAsyncLLKernel::DispatchSlotAssign),
               std::runtime_error);
}

TEST(AsyncLLMode, CompactReserveNeedsFuseMetaAndForksEntrySourceAndGrid) {
  EpInterNodeRequest request;
  request.worldSize = 8;
  request.gpuPerNode = 8;
  request.asyncLlMode = 1;
  request.asyncLlDirect = true;
  request.asyncLlCompactReserve = true;
  EXPECT_THROW(MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                  EpInterNodeFamily::AsyncLL),
               std::runtime_error);
  request.asyncLlFuseMeta = true;
  const auto reserve = MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                          EpInterNodeFamily::AsyncLL);
  request.asyncLlCompactReserve = false;
  const auto plain = MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                                        EpInterNodeFamily::AsyncLL);
  EXPECT_TRUE(reserve.asyncLlCompactReserve);
  EXPECT_NE(Describe(reserve).find("asyncLlCompactReserve=true\n"), std::string::npos);
  EXPECT_NE(EpInterNodeRequestSchema().find("asyncLlCompactReserve:b=0"), std::string::npos);
  for (const auto kind :
       {EpAsyncLLKernel::DispatchSlotAssign, EpAsyncLLKernel::DispatchSendTransferSeg,
        EpAsyncLLKernel::DispatchRecvFinalizeSeg, EpAsyncLLKernel::CombineSendTransfer,
        EpAsyncLLKernel::CombineRecvCopy}) {
    EXPECT_NE(EpAsyncLLEntryName(reserve, kind).find("reserve_"), std::string::npos);
    EXPECT_EQ(EpAsyncLLEntryName(plain, kind).find("reserve_"), std::string::npos);
    EXPECT_NE(EpAsyncLLRenderSource(reserve, kind).find("#define MORI_ASYNCLL_COMPACT_RESERVE 1\n"),
              std::string::npos);
    EXPECT_NE(EpAsyncLLRenderSource(plain, kind).find("#define MORI_ASYNCLL_COMPACT_RESERVE 0\n"),
              std::string::npos);
  }
  // The receive is one block's epilogue; the segmented finalize keeps its row grid.
  EXPECT_EQ(EpAsyncLLGeometry(reserve, EpAsyncLLKernel::DispatchRecvFinalizeSeg).gridX, 1u);
  EXPECT_GT(EpAsyncLLGeometry(plain, EpAsyncLLKernel::DispatchRecvFinalizeSeg).gridX, 1u);
  auto hand = reserve;
  hand.asyncLlFuseMeta = false;
  EXPECT_THROW(EpAsyncLLRenderSource(hand, EpAsyncLLKernel::DispatchSlotAssign),
               std::runtime_error);
}

#if MORI_JIT_HAS_FIELD_COUNT
TEST(AsyncLLMode, HostCfgAndRequestFieldCountsMatchTheirVisitors) {
  const EpInterNodeCfg cfg;
  size_t cfgFields = 0;
  VisitFields(cfg, cfg, [&cfgFields](const char*, const auto&, const auto&) { ++cfgFields; });
  EXPECT_EQ(FieldCount<EpInterNodeCfg>(), cfgFields);
  const EpInterNodeRequest request;
  size_t requestFields = 0;
  VisitFields(request, request,
              [&requestFields](const char*, const auto&, const auto&) { ++requestFields; });
  EXPECT_EQ(FieldCount<EpInterNodeRequest>(), requestFields);
}
#endif

// --------------------------------------------------------------------------
// v2_sdma: the internode Request and Cfg, its own kernels.
// --------------------------------------------------------------------------

namespace {
EpInterNodeCfg V2SdmaCfg(int blockNum, int warpPerBlock = 0) {
  EpInterNodeRequest request;
  request.worldSize = 8;
  request.gpuPerNode = 8;
  request.mpCount = 256;
  request.blockNum = blockNum;
  request.warpPerBlock = warpPerBlock;
  return MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch,
                            EpInterNodeFamily::V2Sdma);
}
}  // namespace

TEST(V2SdmaSpec, DispatchAndSendAreOneBlockPerPeer) {
  const auto cfg = V2SdmaCfg(4);  // blockNum never reaches them
  for (const auto kind :
       {EpV2SdmaKernel::Dispatch, EpV2SdmaKernel::DispatchSmall, EpV2SdmaKernel::DispatchDual}) {
    const auto dispatch = EpV2SdmaGeometry(cfg, kind);
    EXPECT_EQ(dispatch.gridX, 8u);
    EXPECT_EQ(dispatch.blockX, 256u);
  }
  for (const auto kind : {EpV2SdmaKernel::CombineSend, EpV2SdmaKernel::CombineSendFold}) {
    const auto send = EpV2SdmaGeometry(cfg, kind);
    EXPECT_EQ(send.gridX, 8u);
    EXPECT_EQ(send.blockX, 64u);
    EXPECT_EQ(send.sharedBytes, 0u);
  }
}

TEST(V2SdmaSpec, ReceiveAndStreamGridsAreBlockNumAlignedToTheWorld) {
  for (const auto& [blocks, grid] : std::vector<std::pair<int, unsigned>>{
           {16, 16u}, {20, 16u}, {64, 64u}, {4, 8u}, {512, 256u}}) {
    const auto cfg = V2SdmaCfg(blocks, 16);
    const auto recv = EpV2SdmaGeometry(cfg, EpV2SdmaKernel::CombineRecv);
    EXPECT_EQ(recv.gridX, grid) << blocks;
    EXPECT_EQ(recv.blockX, 1024u);
    EXPECT_EQ(recv.sharedBytes, 0u);
    EXPECT_EQ(EpV2SdmaGeometry(cfg, EpV2SdmaKernel::CombineRecvFold).gridX, grid);
    const auto stream = EpV2SdmaGeometry(cfg, EpV2SdmaKernel::CombineStream);
    EXPECT_EQ(stream.gridX, grid) << blocks;
    EXPECT_EQ(stream.blockX, 1024u);
    EXPECT_EQ(EpV2SdmaGeometry(cfg, EpV2SdmaKernel::CombineStreamFold).gridX, grid);
  }
  // The receive width follows warpPerBlock; the stream is always 16 waves.
  const auto narrow = V2SdmaCfg(32, 4);
  EXPECT_EQ(EpV2SdmaGeometry(narrow, EpV2SdmaKernel::CombineRecv).blockX, 256u);
  EXPECT_EQ(EpV2SdmaGeometry(narrow, EpV2SdmaKernel::CombineStream).blockX, 1024u);
}

TEST(V2SdmaSpec, EntryNamesBodiesAndTheFoldDefine) {
  const auto cfg = V2SdmaCfg(16, 16);
  const std::string oneQueue = "#define MORI_V2SDMA_DUAL 0\n#define MORI_V2SDMA_FIELDQ 0\n";
  const std::string twoQueues =
      "#define MORI_V2SDMA_DUAL_MIN 0\n#define MORI_V2SDMA_FIELDQ_MIN 0\n";
  for (const auto& [kind, tag, body, fold] :
       std::vector<std::tuple<EpV2SdmaKernel, std::string, std::string, bool>>{
           {EpV2SdmaKernel::Dispatch, "dispatch", "EpV2SdmaDispatch_body", false},
           {EpV2SdmaKernel::DispatchSmall, "dispatch_small", "EpV2SdmaDispatch_body", false},
           {EpV2SdmaKernel::DispatchDual, "dispatch_dual", "EpV2SdmaDispatch_body", false},
           {EpV2SdmaKernel::CombineSend, "combine_send", "EpV2SdmaCombineSend_body", false},
           {EpV2SdmaKernel::CombineSendFold, "combine_send_fold", "EpV2SdmaCombineSend_body", true},
           {EpV2SdmaKernel::CombineRecv, "combine_recv", "EpV2SdmaCombineRecv_body", false},
           {EpV2SdmaKernel::CombineRecvFold, "combine_recv_fold", "EpV2SdmaCombineRecv_body", true},
           {EpV2SdmaKernel::CombineStream, "combine_stream", "EpV2SdmaCombineStream_body", false},
           {EpV2SdmaKernel::CombineStreamFold, "combine_stream_fold", "EpV2SdmaCombineStream_body",
            true}}) {
    const std::string entry = EpV2SdmaEntryName(cfg, kind);
    EXPECT_EQ(entry, "mori_ep_v2sdma_" + tag + "_bf16");
    const std::string source = EpV2SdmaRenderSource(cfg, kind);
    EXPECT_NE(source.find("#define MORI_V2SDMA_FOLD " + std::string(fold ? "1" : "0") + "\n"),
              std::string::npos)
        << tag;
    EXPECT_NE(source.find("src/ops/dispatch_combine_v2/ep_v2sdma_kernel.hpp"), std::string::npos);
    EXPECT_EQ(source.find("ep_asyncll_kernel.hpp"), std::string::npos);
    EXPECT_NE(source.find("MORI_EP_INTERNODE_CCO_ENTRY(" + entry + ", " + body + ")"),
              std::string::npos)
        << tag;
    // Only the small dispatch is built with the one-post path.
    EXPECT_EQ(source.find("#define MORI_V2SDMA_SMALL 1\n") != std::string::npos,
              kind == EpV2SdmaKernel::DispatchSmall)
        << tag;
    // The dispatch's queue count is fixed per plan, ahead of the kernel header; combines set none.
    const bool dual = kind == EpV2SdmaKernel::DispatchDual;
    const bool one = kind == EpV2SdmaKernel::Dispatch || kind == EpV2SdmaKernel::DispatchSmall;
    const size_t include = source.find("#include");
    EXPECT_EQ(source.find(oneQueue) < include, one) << tag;
    EXPECT_EQ(source.find(twoQueues) < include, dual) << tag;
    EXPECT_EQ(source.find("CDUAL"), std::string::npos) << tag;
  }
  // The plain and the two-queue dispatch's defines, up to the config.
  for (const auto& [kind, golden] : std::vector<std::pair<EpV2SdmaKernel, std::string>>{
           {EpV2SdmaKernel::Dispatch, oneQueue}, {EpV2SdmaKernel::DispatchDual, twoQueues}}) {
    const std::string source = EpV2SdmaRenderSource(cfg, kind);
    EXPECT_EQ(source.substr(0, source.find("constexpr")),
              "// mori jit — generated, do not edit.\n#define MORI_V2SDMA_FOLD 0\n" + golden +
                  "#include \"src/ops/dispatch_combine_v2/ep_v2sdma_kernel.hpp\"\n");
  }
  // Geometry is not rendered: two receive grids share one module.
  EXPECT_EQ(EpV2SdmaRenderSource(V2SdmaCfg(16, 16), EpV2SdmaKernel::CombineRecv),
            EpV2SdmaRenderSource(V2SdmaCfg(64, 16), EpV2SdmaKernel::CombineRecv));
}

TEST(V2SdmaSpec, OneNodeOnlyAndNoAsyncLLMode) {
  EpInterNodeRequest request;
  request.worldSize = 16;
  request.gpuPerNode = 8;
  EXPECT_THROW(
      MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch, EpInterNodeFamily::V2Sdma),
      std::runtime_error);
  request.worldSize = 8;
  request.noRdmaAtomics = true;
  EXPECT_THROW(
      MakeEpInterNodeCfg("gfx950", request, EpInterNodeKernel::Dispatch, EpInterNodeFamily::V2Sdma),
      std::runtime_error);
  // A receive grid at or below rdmaBlockNum is fine: there is no RDMA leg.
  EXPECT_NO_THROW(V2SdmaCfg(8, 16));
  auto cfg = V2SdmaCfg(16, 16);
  cfg.asyncLlMode = 2;
  EXPECT_THROW(EpV2SdmaRenderSource(cfg, EpV2SdmaKernel::Dispatch), std::runtime_error);
  cfg = V2SdmaCfg(16, 16);
  cfg.kernelCfg.gpuPerNode = 4;
  EXPECT_THROW(EpV2SdmaRenderSource(cfg, EpV2SdmaKernel::Dispatch), std::runtime_error);
}

TEST(V2SdmaSpec, PlansAreRegistered) {
  for (const char* name :
       {"ep_v2sdma_dispatch", "ep_v2sdma_dispatch_small", "ep_v2sdma_dispatch_dual",
        "ep_v2sdma_combine_send", "ep_v2sdma_combine_send_fold", "ep_v2sdma_combine_recv",
        "ep_v2sdma_combine_recv_fold", "ep_v2sdma_combine_stream",
        "ep_v2sdma_combine_stream_fold"}) {
    EXPECT_NE(mori::jit::v2::FindPlan(name), nullptr) << name;
  }
}

// --------------------------------------------------------------------------
// describe: a plan's info for a request, without compiling it.
// --------------------------------------------------------------------------

namespace {
std::map<std::string, std::string> ParseInfo(const std::string& text) {
  std::map<std::string, std::string> kv;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    const auto eq = line.find('=');
    if (eq != std::string::npos) kv[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return kv;
}

std::string DescribePlan(const char* kernel, std::vector<std::pair<const char*, long long>> req) {
  std::vector<const char*> names;
  std::vector<long long> values;
  for (const auto& [n, v] : req) {
    names.push_back(n);
    values.push_back(v);
  }
  const auto* vt = mori::jit::v2::FindPlan(kernel);
  EXPECT_NE(vt, nullptr) << kernel;
  return vt->describe(FieldBag(names.data(), values.data(), static_cast<int>(names.size())));
}
}  // namespace

TEST(Describe, ReportsTheSizesWithoutCompiling) {
  // The toolchain has no hipcc, so anything that compiled would fail here.
  ToolchainOverride guard(FakeToolchain("gfx1250", "ionic"));
  auto d = ParseInfo(DescribePlan("ep_dispatch", {{"scaleBytes", 224}}));
  EpCfg c;
  c.scaleBytes = 224;
  c.aggReserve = true;
  EXPECT_EQ(d["stagingBytes"], std::to_string(EpStagingTotalBytes(c)));
  EXPECT_EQ(d["scaleStride"], "256");
  EXPECT_EQ(d["region.dispOut"], std::to_string(EpRegionDispOutBytes(c)));
  EXPECT_EQ(d["region.outTok"], "0");  // combine's
  EXPECT_EQ(d["cacheDir"], "");

  auto k = ParseInfo(DescribePlan("ep_combine", {{"combineFp4", 1}}));
  EXPECT_EQ(k["region.dispOut"], "0");  // dispatch's
  EXPECT_EQ(k["region.outTok"], std::to_string(EpRegionOutTokBytes(PushCfg(8, false, false))));
  EXPECT_EQ(k["pushWireBytes"], "3840");
  EXPECT_EQ(k["gridX"], k["blockNum"]);
}

TEST(Describe, StagingIsZeroWhereTheDispatchDoesNotStage) {
  ToolchainOverride guard(FakeToolchain("gfx942", "mlx5"));
  EXPECT_EQ(ParseInfo(DescribePlan("ep_dispatch", {}))["stagingBytes"], "0");
}

TEST(Describe, FailsWhereCreateWould) {
  // The push combine is gfx125x only; RenderSource rejects it, compiled or not.
  ToolchainOverride guard(FakeToolchain("gfx942", "mlx5"));
  EXPECT_THROW(DescribePlan("ep_combine", {{"combineFp4", 1}}), std::runtime_error);
}

// --------------------------------------------------------------------------
// arch= retargets one plan call and is gone when it returns.
// --------------------------------------------------------------------------

extern "C" const char* mori_jit_plan_describe(const char*, const char*, const char* const*,
                                              const long long*, int);

namespace {
std::string CacheDirNow() {
  return Compiler::Instance().CacheDirFor("combine_reduce", "constexpr int x = 1;", {});
}
}  // namespace

TEST(Arch, ScopedArchRetargetsOnlyItsScope) {
  ToolchainOverride guard(FakeToolchain("gfx950", "mlx5"));
  const std::string base = CacheDirNow();
  {
    ScopedArch scope("gfx1250");
    EXPECT_EQ(ActiveArch(), "gfx1250");
    EXPECT_EQ(ActiveArchSource(), "arch=");
    EXPECT_NE(CacheDirNow().find("/gfx1250_mlx5/"), std::string::npos);
    {
      ScopedArch keep(nullptr);
      EXPECT_EQ(ActiveArch(), "gfx1250");
    }
    {
      ScopedArch inner("gfx942");
      EXPECT_EQ(ActiveArch(), "gfx942");
    }
    EXPECT_EQ(ActiveArch(), "gfx1250");
  }
  EXPECT_EQ(ActiveArch(), "gfx950");
  EXPECT_EQ(CacheDirNow(), base);
}

TEST(Arch, ScopedArchIsThreadLocal) {
  ToolchainOverride guard(FakeToolchain("gfx950", "mlx5"));
  ScopedArch scope("gfx1250");
  std::string seen;
  std::thread([&seen] { seen = ActiveArch(); }).join();
  EXPECT_EQ(seen, "gfx950");
}

TEST(Arch, DescribeArchDoesNotOutliveTheCall) {
  // Two arch= in a row used to throw "toolchain already resolved", and the first
  // one stuck: every later plan in the process compiled for it.
  ToolchainOverride guard(FakeToolchain("gfx1250", "mlx5"));
  const char* text = mori_jit_plan_describe("ep_dispatch", "gfx942", nullptr, nullptr, 0);
  ASSERT_NE(text, nullptr) << PlanError();
  EXPECT_EQ(ParseInfo(text)["stagingBytes"], "0");
  ASSERT_NE(mori_jit_plan_describe("ep_dispatch", "gfx950", nullptr, nullptr, 0), nullptr)
      << PlanError();
  EXPECT_EQ(ActiveArch(), "gfx1250");
  text = mori_jit_plan_describe("ep_dispatch", nullptr, nullptr, nullptr, 0);
  ASSERT_NE(text, nullptr) << PlanError();
  EXPECT_NE(ParseInfo(text)["stagingBytes"], "0");
}

// --------------------------------------------------------------------------
// gfx1250-strict is a gfx125x target of its own.
// --------------------------------------------------------------------------

TEST(Gfx1250Strict, RoutesLikeGfx1250) {
  EXPECT_EQ(mori::jit::v2::WaveSizeForArch("gfx1250-strict"), 32);
  ToolchainOverride guard(FakeToolchain("gfx1250-strict", "ionic"));
  const EpCfg cfg;
  EXPECT_NE(mori::ops::v2::EpDispatchSpec::RenderSource(cfg).find("ep_intranode_1250x.hpp"),
            std::string::npos);
  EXPECT_NE(mori::ops::v2::EpDispatchSpec::EntryName(cfg).find("_tdm"), std::string::npos);
  EpCfg c;
  c.scaleBytes = 224;
  c.aggReserve = true;
  EXPECT_EQ(ParseInfo(DescribePlan("ep_dispatch", {{"scaleBytes", 224}}))["stagingBytes"],
            std::to_string(EpStagingTotalBytes(c)));
  EXPECT_NO_THROW(DescribePlan("ep_combine", {{"combineFp4", 1}}));
}

TEST(Gfx1250Strict, HasItsOwnCacheEntries) {
  EXPECT_EQ(fs::path(CacheDirWith("gfx1250-strict", "ionic")).parent_path().filename(),
            "gfx1250-strict_ionic");
  EXPECT_NE(fs::path(CacheDirWith("gfx1250-strict", "ionic")).filename(),
            fs::path(CacheDirWith("gfx1250", "ionic")).filename());
}
