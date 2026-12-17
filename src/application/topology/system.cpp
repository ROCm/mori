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
#include "mori/application/topology/system.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {
namespace application {

/* ---------------------------------------------------------------------------------------------- */
/*                                           TopoSystem                                           */
/* ---------------------------------------------------------------------------------------------- */
TopoSystem::TopoSystem() { Load(); }

TopoSystem::~TopoSystem() {}

void TopoSystem::Load() {
  gpu.reset(new TopoSystemGpu());
  pci.reset(new TopoSystemPci());
  net.reset(new TopoSystemNet());
}

namespace {

// The DRM render minor of every AMD GPU on the host, keyed by PCI bus id. amdgpu
// assigns render minors and KFD nodes in the same probe order, which is the order
// HIP numbers GPUs in when all are visible. PCI sysfs lists every GPU regardless of
// HIP_VISIBLE_DEVICES or of which GPUs a container exposes, unlike amd_smi and
// unlike KFD sysfs, which refuses to read the nodes of GPUs a container was not given.
// Only devices with one of `deviceIds` (the PCI device ids of the GPUs this process can use) count,
// so that an AMD display card or an integrated GPU with a render node is not taken for a
// compute GPU.
std::unordered_map<uint64_t, long> RenderMinorByBusId(
    const std::unordered_set<std::string>& deviceIds) {
  namespace fs = std::filesystem;
  std::unordered_map<uint64_t, long> minors;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
    std::string vendor;
    std::getline(std::ifstream(entry.path() / "vendor"), vendor);
    if (vendor != "0x1002") continue;
    std::string deviceId;
    std::getline(std::ifstream(entry.path() / "device"), deviceId);
    if (!deviceIds.count(deviceId)) continue;
    long minor = -1;
    std::error_code drmEc;
    for (const auto& drm : fs::directory_iterator(entry.path() / "drm", drmEc)) {
      std::string name = drm.path().filename().string();
      if (name.rfind("renderD", 0) != 0) continue;
      long m = std::strtol(name.c_str() + 7, nullptr, 10);
      if (minor < 0 || m < minor) minor = m;
    }
    if (minor < 0) continue;
    PciBusId bus(entry.path().filename().string());
    if (bus.packed != 0) minors[bus.packed] = minor;
  }
  return minors;
}

}  // namespace

struct Candidate {
  TopoPathPci* path{nullptr};
  TopoNodePci* node{nullptr};
  TopoNodeNic* nic{nullptr};
};

std::vector<Candidate> SortCandidates(TopoSystem* sys, TopoNodeGpu* dev, bool allNics) {
  assert(sys != nullptr && dev != nullptr);

  TopoSystemPci* pci = sys->GetTopoSystemPci();
  TopoSystemNet* net = sys->GetTopoSystemNet();

  TopoNodePci* devPci = pci->Node(dev->busId);
  if (devPci == nullptr) return {};
  NumaNodeId gpuNumaNodeId = devPci->NumaNode();

  // Collect nic candidates
  auto nics = allNics ? net->GetAllNics() : net->GetNics();
  std::vector<Candidate> candidates;
  for (auto* nic : nics) {
    // No PCI BDF (a virtual device): its 0 would name the domain-0 root complex.
    if (nic->busId.packed == 0) continue;
    TopoNodePci* nicPci = pci->Node(nic->busId);
    if (!nicPci) continue;  // NIC BDF not present in the scanned PCI tree
    TopoPathPci* path = pci->Path(dev->busId, nic->busId);
    if (!path) continue;
    candidates.push_back({path, nicPci, nic});
  }

  // Sort by 1) speed 2) numa 3) hops 4) name
  std::sort(candidates.begin(), candidates.end(),
            [&gpuNumaNodeId](Candidate a, Candidate b) -> bool {
              bool tie = (a.nic->totalGbps == b.nic->totalGbps);
              if (!tie) return a.nic->totalGbps > b.nic->totalGbps;

              if ((a.node->NumaNode() == gpuNumaNodeId) && (b.node->NumaNode() != gpuNumaNodeId))
                return true;
              if ((a.node->NumaNode() != gpuNumaNodeId) && (b.node->NumaNode() == gpuNumaNodeId))
                return false;

              tie = (a.path->Hops() == b.path->Hops());
              if (!tie) return a.path->Hops() <= b.path->Hops();

              return a.nic->name <= b.nic->name;
            });

  return candidates;
}

std::vector<Candidate> CollectAndSortCandidates(TopoSystem* sys, int id) {
  assert(sys != nullptr);

  TopoNodeGpu* dev = sys->GetTopoSystemGpu()->GetGpuByLogicalId(id);
  if (dev == nullptr) {
    MORI_APP_WARN("Topology: GPU logical id {} not found; no NIC candidates", id);
    return {};
  }
  if (sys->GetTopoSystemPci()->Node(dev->busId) == nullptr) {
    MORI_APP_WARN("Topology: GPU {} bdf {} not in PCI tree; no NIC candidates", id,
                  dev->busId.String());
    return {};
  }
  return SortCandidates(sys, dev, /*allNics=*/false);
}

std::string TopoSystem::MatchGpuAndNic(int id) {
  std::vector<std::string> matches = MatchAllGpusAndNics();
  assert(id < matches.size());
  return matches[id];
}

std::vector<std::string> TopoSystem::MatchGpuAndNics(int id, int k) {
  if (k <= 0) return {};

  std::vector<Candidate> candidates = CollectAndSortCandidates(this, id);
  std::vector<std::string> matches;
  matches.reserve(std::min<int>(k, candidates.size()));

  std::unordered_set<std::string> seen;
  // The NIC MatchGpuAndNic gives this GPU comes first, so that every GPU of a NUMA node
  // does not start from the same NIC on a flat PCIe tree.
  std::vector<std::string> all = MatchAllGpusAndNics();
  if (id >= 0 && id < static_cast<int>(all.size()) && !all[id].empty()) {
    seen.insert(all[id]);
    matches.push_back(all[id]);
  }
  for (const auto& candidate : candidates) {
    if (static_cast<int>(matches.size()) >= k) break;
    if (candidate.nic == nullptr) continue;
    const std::string& name = candidate.nic->name;
    if (!seen.insert(name).second) continue;
    matches.push_back(name);
    if (static_cast<int>(matches.size()) >= k) break;
  }

  return matches;
}

std::vector<std::string> TopoSystem::MatchCpuNics(int numaNode, int k) {
  if (k <= 0) return {};

  TopoSystemPci* pci = GetTopoSystemPci();
  TopoSystemNet* net = GetTopoSystemNet();

  auto nics = net->GetNics();
  std::vector<TopoNodeNic*> candidates;
  candidates.reserve(nics.size());
  for (auto* nic : nics) {
    if (nic == nullptr) continue;
    candidates.push_back(nic);
  }

  std::sort(candidates.begin(), candidates.end(), [&](TopoNodeNic* a, TopoNodeNic* b) -> bool {
    // A NIC without a PCI BDF ranks last, as GPU pairing skips it.
    if ((a->busId.packed == 0) != (b->busId.packed == 0)) return b->busId.packed == 0;
    if (numaNode >= 0) {
      TopoNodePci* aNode = pci->Node(a->busId);
      TopoNodePci* bNode = pci->Node(b->busId);
      const bool aLocal = (aNode != nullptr) && (aNode->NumaNode() == numaNode);
      const bool bLocal = (bNode != nullptr) && (bNode->NumaNode() == numaNode);
      if (aLocal != bLocal) return aLocal;
    }

    bool tie = (a->totalGbps == b->totalGbps);
    if (!tie) return a->totalGbps > b->totalGbps;

    return a->name <= b->name;
  });

  std::vector<std::string> matches;
  matches.reserve(std::min<int>(k, candidates.size()));
  std::unordered_set<std::string> seen;
  for (const auto* nic : candidates) {
    if (nic == nullptr) continue;
    if (!seen.insert(nic->name).second) continue;
    matches.push_back(nic->name);
    if (static_cast<int>(matches.size()) >= k) break;
  }

  return matches;
}

// NICs are handed out over every GPU on the host, in the order HIP numbers them
// when all are visible, not only over the GPUs this process can see. Otherwise a
// process limited by HIP_VISIBLE_DEVICES to one GPU always gets the first NIC of
// that GPU's NUMA node, so several such processes share one NIC while the NICs of
// their own GPUs sit idle.
//
// The hand-out also counts the NICs MORI_RDMA_DEVICES filters out, so that a GPU keeps
// the NIC it has on the full host. A GPU whose own NIC is filtered out then takes the
// least-loaded enabled NIC, over every GPU of the host.
std::vector<std::string> TopoSystem::MatchAllGpusAndNics() {
  // Every GPU of the host. amd_smi lists only the GPUs a container exposes, so the
  // ones it does not list are added from PCI sysfs.
  std::vector<TopoNodeGpu*> hostGpus = gpu->GetGpus();
  int count;
  HIP_RUNTIME_CHECK(hipGetDeviceCount(&count));
  // PCI device ids of the GPUs this process can use: those amd_smi lists and those HIP
  // sees, so that the list does not depend on amd_smi alone.
  std::unordered_set<std::string> deviceIds;
  auto addDeviceId = [&deviceIds](const std::string& bdf) {
    std::string id;
    std::getline(std::ifstream("/sys/bus/pci/devices/" + bdf + "/device"), id);
    if (!id.empty()) deviceIds.insert(id);
  };
  for (auto* g : hostGpus) addDeviceId(g->busId.String());
  for (int i = 0; i < count; i++) {
    std::string bdf(13, '\0');
    if (hipDeviceGetPCIBusId(bdf.data(), static_cast<int>(bdf.size()), i) == hipSuccess)
      addDeviceId(bdf.c_str());
  }
  std::unordered_map<uint64_t, long> renderMinor = RenderMinorByBusId(deviceIds);
  std::vector<std::unique_ptr<TopoNodeGpu>> unlistedGpus;
  {
    std::unordered_set<uint64_t> listed;
    for (auto* g : hostGpus) listed.insert(g->busId.packed);
    for (const auto& entry : renderMinor) {
      if (listed.count(entry.first)) continue;
      auto g = std::make_unique<TopoNodeGpu>();
      g->busId = PciBusId(entry.first);
      hostGpus.push_back(g.get());
      unlistedGpus.push_back(std::move(g));
    }
  }
  auto order = [&renderMinor](TopoNodeGpu* g) {
    auto it = renderMinor.find(g->busId.packed);
    return std::make_pair(it == renderMinor.end() ? std::numeric_limits<long>::max() : it->second,
                          g->busId.packed);
  };
  std::sort(hostGpus.begin(), hostGpus.end(),
            [&order](TopoNodeGpu* a, TopoNodeGpu* b) { return order(a) < order(b); });

  // Each GPU takes the best NIC that no earlier GPU took, over all NICs of the host.
  std::unordered_map<uint64_t, std::string> nicByBusId;
  std::unordered_set<std::string> matched;
  for (size_t i = 0; i < hostGpus.size(); i++) {
    std::vector<Candidate> candidates = SortCandidates(this, hostGpus[i], /*allNics=*/true);
    if (candidates.empty()) continue;

    std::string& nic = nicByBusId[hostGpus[i]->busId.packed];
    for (auto& cand : candidates) {
      if (matched.insert(cand.nic->name).second) {
        nic = cand.nic->name;
        break;
      }
    }
    if (nic.empty()) nic = candidates[i % candidates.size()].nic->name;
  }

  std::unordered_set<std::string> enabled;
  for (auto* nic : net->GetNics()) enabled.insert(nic->name);

  // Enabled NICs by the number of host GPUs paired with them.
  std::unordered_map<std::string, int> load;
  for (const auto& entry : nicByBusId)
    if (enabled.count(entry.second)) load[entry.second]++;

  // A GPU whose NIC is filtered out takes the least-loaded enabled NIC, in its candidate
  // order. This runs over every GPU of the host, in host order, so the result does not
  // depend on which GPUs this process sees.
  for (auto* g : hostGpus) {
    auto it = nicByBusId.find(g->busId.packed);
    if (it == nicByBusId.end() || enabled.count(it->second)) continue;
    std::vector<Candidate> candidates = SortCandidates(this, g, /*allNics=*/false);
    if (candidates.empty()) {
      nicByBusId.erase(it);
      continue;
    }
    auto best = std::min_element(candidates.begin(), candidates.end(),
                                 [&load](const Candidate& a, const Candidate& b) {
                                   return load[a.nic->name] < load[b.nic->name];
                                 });
    it->second = best->nic->name;
    load[it->second]++;
  }

  std::vector<std::string> matches(count);
  for (int i = 0; i < count; i++) {
    TopoNodeGpu* dev = gpu->GetGpuByLogicalId(i);
    auto it = (dev == nullptr) ? nicByBusId.end() : nicByBusId.find(dev->busId.packed);
    if (it == nicByBusId.end()) {
      MORI_APP_WARN("Topology: GPU logical id {} has no NIC candidates", i);
      continue;
    }
    matches[i] = it->second;
  }

  return matches;
}

}  // namespace application
}  // namespace mori
