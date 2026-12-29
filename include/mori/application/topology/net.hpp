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

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "mori/application/topology/node.hpp"
#include "mori/application/topology/pci.hpp"

namespace mori {
namespace application {

// Extract a PCI BDF (e.g. 0000:8c:00.0) from a sysfs path by walking up parents;
// PciBusId(0) when no component is one (a virtual device).
PciBusId ParseBusIdFromSysfs(std::filesystem::path path);

/* ---------------------------------------------------------------------------------------------- */
/*                                           TopoNodeNic                                          */
/* ---------------------------------------------------------------------------------------------- */
class TopoNodeNic : public TopoNode {
 public:
  TopoNodeNic() = default;
  ~TopoNodeNic() = default;

 public:
  std::string name{};
  PciBusId busId{0};
  double totalGbps{0};
  // False for a NIC that MORI_RDMA_DEVICES filters out. Such NICs are kept only so the
  // NIC <-> GPU pairing can be computed as if they were present.
  bool enabled{true};
};

class TopoSystemNet {
 public:
  TopoSystemNet();
  ~TopoSystemNet();

  int NumNics() const;
  // NICs that MORI_RDMA_DEVICES leaves enabled: the ones this process may use.
  std::vector<TopoNodeNic*> GetNics() const;
  // Every NIC of the host, including those MORI_RDMA_DEVICES filters out.
  std::vector<TopoNodeNic*> GetAllNics() const;

  // Add an externally-discovered NIC (e.g. a fabric NIC not exposed through
  // ibverbs). Keeps fabric-specific discovery out of the generic topology layer.
  void AddNic(std::string name, PciBusId busId, double totalGbps);

 private:
  void Load();
  void LoadFilteredOutNics();

 private:
  std::vector<std::unique_ptr<TopoNodeNic>> nics;
};

}  // namespace application
}  // namespace mori
