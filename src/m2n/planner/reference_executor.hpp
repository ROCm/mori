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

#include <cstdint>
#include <functional>

#include "src/m2n/planner/planner.hpp"
#include "src/m2n/planner/region.hpp"
#include "src/m2n/planner/status.hpp"

namespace mori::m2n::planner {

// Copies one region between two host tiles.
void CopyRegion(const Region& region, const uint8_t* src, uint8_t* dst);

// The rank's local tile of entry `entry`, or nullptr when the caller has none.
using SrcTileFn = std::function<const uint8_t*(uint32_t entry, int rank)>;
using DstTileFn = std::function<uint8_t*(uint32_t entry, int rank)>;

// The serial reference for what a plan means: every fragment copied from its
// owner's source tile (at the fragment's srcEntry) into its destination tile (at its
// entry). Tiles are at least SetGeometry::SrcBytes / DstBytes long. Every executor's
// tests compare against it (tests/cpp/m2n/m2n_oracle.hpp), as region maps have no
// descriptor to derive the expected bytes from.
Status ExecuteOnHost(const LogicalReshardPlan& plan, const SrcTileFn& src, const DstTileFn& dst);

}  // namespace mori::m2n::planner
