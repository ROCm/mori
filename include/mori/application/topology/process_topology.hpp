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

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "mori/application/topology/system.hpp"
#include "mori/opt/topology/snapshot.hpp"

namespace mori {
namespace application {

// The host's topology, discovered once and shared by everything in this library that
// matches GPUs to NICs: Context (shmem and CCO), MORI-IO's RDMA and OFI backends and
// EP's kiwi transport. Discovery runs on the first call, and every query is
// serialized, since TopoSystem caches PCI paths as it answers. Each shared library
// that embeds the application layer privately (libmori_cco.so does) has its own.
class ProcessTopology {
 public:
  static ProcessTopology& Get();

  std::string MatchGpuAndNic(int hipDev);
  std::vector<std::string> MatchGpuAndNics(int hipDev, int k);
  std::vector<std::string> MatchCpuNics(int numaNode, int k);
  int NumNics();

  // This process's snapshot in mori::opt's schema, built with the topology.
  const opt::LocalSnapshot& Snapshot();

 private:
  ProcessTopology() = default;
  void LoadLocked();

  std::mutex mu_;
  std::unique_ptr<TopoSystem> topo_;
  opt::LocalSnapshot snapshot_;
};

// The KFD topology node (N in /sys/class/kfd/kfd/topology/nodes/N) of a HIP device this
// process sees: one numbering for the whole host, while HIP ordinals restart at 0 in
// every process under sliced HIP_VISIBLE_DEVICES. Reads sysfs, not HSA. -1 if no node
// matches.
int KfdNodeOfHipDevice(int hipDev);

}  // namespace application
}  // namespace mori
