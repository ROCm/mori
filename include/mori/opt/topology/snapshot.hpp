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

// The topology schema mori::opt owns: what one process knows about its host. The
// application layer's discovery fills it (application::ProcessTopology); the types are
// plain data, so it does so without linking libmori_opt. Canonical form and
// fingerprint are in libmori_opt.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mori::opt {

struct GpuInfo {
  int kfdNode = -1;    // N in /sys/class/kfd/kfd/topology/nodes/N: one numbering per host
  std::string pciBdf;  // "dddd:bb:dd.f"
  int numa = -1;
};

struct NicInfo {
  std::string name;  // the RDMA device's name
  std::string pciBdf;
  int numa = -1;
  double gbps = 0;
};

// Every GPU and NIC this process finds on its host, which may be fewer than the host
// has when a device cgroup hides some.
struct LocalSnapshot {
  std::string hostId;  // equal for every process on one host (mori::ResolveNodeId)
  std::vector<GpuInfo> gpus;
  std::vector<NicInfo> nics;
};

// The same snapshot gives the same bytes in any process and build: GPUs ordered by KFD
// node, NICs by name, whatever order discovery found them in.
std::string CanonicalForm(const LocalSnapshot& snapshot);
uint64_t Fingerprint(const LocalSnapshot& snapshot);

}  // namespace mori::opt
