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
#include "mori/application/topology/process_topology.hpp"

#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "mori/utils/host_utils.hpp"

namespace mori {
namespace application {

namespace {

// KFD's location_id packs bus, device and function as PCI's routing id does.
int KfdNodeOfPciAddress(uint32_t domain, uint32_t locationId) {
  // Nodes are numbered 0..N-1 with no gaps (CPU NUMA nodes first): stop at the first
  // missing directory.
  for (int node = 0;; ++node) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
    std::ifstream f(path);
    if (!f.is_open()) return -1;
    uint64_t loc = ~0ull, dom = ~0ull;
    std::string key, value;
    // As strings: some properties (hive_id) overflow a numeric read and would end it.
    while (f >> key >> value) {
      if (key == "location_id") loc = std::strtoull(value.c_str(), nullptr, 0);
      if (key == "domain") dom = std::strtoull(value.c_str(), nullptr, 0);
    }
    if (loc == locationId && dom == domain) return node;
  }
}

int NumaOf(TopoSystemPci* pci, PciBusId bdf) {
  TopoNodePci* node = pci ? pci->Node(bdf) : nullptr;
  return node ? static_cast<int>(node->NumaNode()) : -1;
}

}  // namespace

ProcessTopology& ProcessTopology::Get() {
  // Never destroyed: components may still query it from their own destructors at exit.
  static ProcessTopology* topology = new ProcessTopology();
  return *topology;
}

// Discovery may throw; nothing is kept unless all of it succeeds, so a later call tries
// again rather than finding half a snapshot.
void ProcessTopology::LoadLocked() {
  if (topo_) return;
  auto topo = std::make_unique<TopoSystem>();
  opt::LocalSnapshot snapshot;
  char hostname[HOST_NAME_MAX + 1] = {};
  gethostname(hostname, HOST_NAME_MAX);
  snapshot.hostId = ResolveNodeId(hostname);
  TopoSystemPci* pci = topo->GetTopoSystemPci();
  for (TopoNodeGpu* g : topo->GetTopoSystemGpu()->GetGpus()) {
    opt::GpuInfo info;
    info.pciBdf = g->busId.String();
    info.kfdNode = KfdNodeOfPciAddress(g->busId.Domain(), g->busId.packed & 0xFFFF);
    info.numa = NumaOf(pci, g->busId);
    snapshot.gpus.push_back(std::move(info));
  }
  for (TopoNodeNic* n : topo->GetTopoSystemNet()->GetNics()) {
    opt::NicInfo info;
    info.name = n->name;
    info.pciBdf = n->busId.String();
    info.numa = NumaOf(pci, n->busId);
    info.gbps = n->totalGbps;
    snapshot.nics.push_back(std::move(info));
  }
  snapshot_ = std::move(snapshot);
  topo_ = std::move(topo);
}

std::string ProcessTopology::MatchGpuAndNic(int hipDev) {
  std::lock_guard<std::mutex> lock(mu_);
  LoadLocked();
  return topo_->MatchGpuAndNic(hipDev);
}

std::vector<std::string> ProcessTopology::MatchGpuAndNics(int hipDev, int k) {
  std::lock_guard<std::mutex> lock(mu_);
  LoadLocked();
  return topo_->MatchGpuAndNics(hipDev, k);
}

std::vector<std::string> ProcessTopology::MatchCpuNics(int numaNode, int k) {
  std::lock_guard<std::mutex> lock(mu_);
  LoadLocked();
  return topo_->MatchCpuNics(numaNode, k);
}

int ProcessTopology::NumNics() {
  std::lock_guard<std::mutex> lock(mu_);
  LoadLocked();
  return topo_->GetTopoSystemNet()->NumNics();
}

const opt::LocalSnapshot& ProcessTopology::Snapshot() {
  std::lock_guard<std::mutex> lock(mu_);
  LoadLocked();
  return snapshot_;
}

int KfdNodeOfHipDevice(int hipDev) {
  char bdf[64] = {};
  if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), hipDev) != hipSuccess) return -1;
  unsigned domain = 0, bus = 0, dev = 0, func = 0;
  if (std::sscanf(bdf, "%x:%x:%x.%x", &domain, &bus, &dev, &func) != 4) return -1;
  return KfdNodeOfPciAddress(domain, ((bus & 0xFF) << 8) | ((dev & 0x1F) << 3) | (func & 0x7));
}

}  // namespace application
}  // namespace mori
