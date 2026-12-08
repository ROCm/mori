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
#include "mori/opt/topology/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

#include "mori/opt/hash.hpp"

namespace mori::opt {

std::string CanonicalForm(const LocalSnapshot& s) {
  std::vector<GpuInfo> gpus = s.gpus;
  std::sort(gpus.begin(), gpus.end(), [](const GpuInfo& a, const GpuInfo& b) {
    return std::tie(a.kfdNode, a.pciBdf, a.numa) < std::tie(b.kfdNode, b.pciBdf, b.numa);
  });
  std::vector<NicInfo> nics = s.nics;
  std::sort(nics.begin(), nics.end(), [](const NicInfo& a, const NicInfo& b) {
    return std::tie(a.name, a.pciBdf, a.numa, a.gbps) < std::tie(b.name, b.pciBdf, b.numa, b.gbps);
  });
  std::string out = "mori-opt-snapshot-v1\nhost " + s.hostId + "\n";
  for (const GpuInfo& g : gpus) {
    out +=
        "gpu " + std::to_string(g.kfdNode) + " " + g.pciBdf + " " + std::to_string(g.numa) + "\n";
  }
  for (const NicInfo& n : nics) {
    // Whole Mb/s, so the form holds no floating-point formatting.
    out += "nic " + n.name + " " + n.pciBdf + " " + std::to_string(n.numa) + " " +
           std::to_string(std::llround(n.gbps * 1000)) + "\n";
  }
  return out;
}

uint64_t Fingerprint(const LocalSnapshot& snapshot) {
  return Hasher("mori-opt-snapshot-fingerprint-v1").Add(CanonicalForm(snapshot)).value();
}

}  // namespace mori::opt
