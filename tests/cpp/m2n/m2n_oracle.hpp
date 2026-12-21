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

// The CPU oracle every M2N executor's tests share (the CCO executor's now, MORI-IO's
// and UMBP's later): every rank's host tiles for a plan, the sources filled from a
// seed and the destinations as ExecuteOnHost leaves them. A test runs its executor on
// copies of Sources() and compares what it wrote with Expected(). For a region map
// nothing else can say what the destinations should hold.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "src/m2n/planner/planner.hpp"
#include "src/m2n/planner/reference_executor.hpp"
#include "tests/cpp/m2n/m2n_test_util.hpp"

namespace m2n_test {

class HostOracle {
 public:
  using Key = std::pair<uint32_t, int>;  // entry, rank
  using Tiles = std::map<Key, std::vector<uint8_t>>;
  // Destination bytes no fragment writes keep this value.
  static constexpr uint8_t kUnwritten = 0xCD;

  // A source tile's bytes, the same on every rank holding that tile.
  using SourceFn = std::function<std::vector<uint8_t>(uint32_t entry, int rank, uint64_t bytes)>;

  // Fills every source tile the plan's geometry binds from `seed` and runs ExecuteOnHost.
  mori::m2n::planner::Status Run(const mori::m2n::planner::LogicalReshardPlan& plan,
                                 uint64_t seed) {
    if (!plan.geometry) return mori::m2n::planner::Status::Invalid("empty plan");
    const mori::m2n::planner::SetGeometry& g = *plan.geometry;
    return RunWith(plan, [&g, seed](uint32_t e, int r, uint64_t n) {
      return SourceBytes(e, SourceTileOf(g, e, r), n, seed);
    });
  }

  mori::m2n::planner::Status RunWith(const mori::m2n::planner::LogicalReshardPlan& plan,
                                     const SourceFn& fill) {
    using namespace mori::m2n::planner;
    sources_.clear();
    expected_.clear();
    if (!plan.geometry) return Status::Invalid("empty plan");
    const SetGeometry& g = *plan.geometry;
    for (uint32_t e = 0; e < g.numEntries; ++e) {
      for (int r = 0; r < g.commSize; ++r) {
        if (const uint64_t n = g.SrcBytes(e, r)) {
          sources_[{e, r}] = fill(e, r, n);
          if (sources_[{e, r}].size() != n)
            return Status::Invalid("a source tile of the wrong size");
        }
        if (const uint64_t n = g.DstBytes(e, r)) {
          expected_[{e, r}] = std::vector<uint8_t>(n, kUnwritten);
        }
      }
    }
    return ExecuteOnHost(
        plan,
        [this](uint32_t e, int r) -> const uint8_t* {
          auto it = sources_.find({e, r});
          return it == sources_.end() ? nullptr : it->second.data();
        },
        [this](uint32_t e, int r) -> uint8_t* {
          auto it = expected_.find({e, r});
          return it == expected_.end() ? nullptr : it->second.data();
        });
  }

  const Tiles& Sources() const { return sources_; }
  const Tiles& Expected() const { return expected_; }

  // The source tile rank `rank` holds at `entry`, which fixes its bytes.
  static uint64_t SourceTileOf(const mori::m2n::planner::SetGeometry& g, uint32_t entry, int rank) {
    if (!g.src.empty()) {
      uint64_t tile[mori::m2n::planner::kMaxTensorDims];
      g.src[entry].TileOf(rank, tile);
      return g.src[entry].TileLinear(tile);
    }
    const uint64_t end = entry + 1 < g.numEntries ? g.replicaBase[entry + 1] : g.srcBuffers.size();
    for (uint64_t k = g.replicaBase[entry]; k < end; ++k) {
      for (int r : g.srcBuffers[k].ranks) {
        if (r == rank) return k - g.replicaBase[entry];
      }
    }
    return ~uint64_t{0};
  }

  static std::vector<uint8_t> SourceBytes(uint32_t entry, uint64_t tile, uint64_t n,
                                          uint64_t seed) {
    std::vector<uint8_t> bytes(n);
    for (uint64_t i = 0; i < n; ++i) {
      const uint64_t v =
          Mix((uint64_t{entry} << 40) ^ (tile << 20) ^ (i / 8) ^ (seed * 0xD1B54A32D192ED03ull));
      bytes[i] = uint8_t(v >> (8 * (i % 8)));
    }
    return bytes;
  }

 private:
  Tiles sources_;
  Tiles expected_;
};

}  // namespace m2n_test
