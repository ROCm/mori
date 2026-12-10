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
#include "mori/application/topology/net.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <utility>

#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {
namespace application {

TopoSystemNet::TopoSystemNet() { Load(); }

TopoSystemNet::~TopoSystemNet() {}

PciBusId ParseBusIdFromSysfs(std::filesystem::path path) {
  for (auto it = path; !it.empty(); it = it.parent_path()) {
    auto comp = it.filename().string();
    if (IsBdfString(comp)) return PciBusId(comp);
    // "/" is its own parent: an absolute path without a BDF (a virtual device such as
    // /sys/devices/virtual/infiniband/rxe0) ends here.
    if (it == it.parent_path()) break;
  }

  return PciBusId(0);
}

namespace {

// Active speed of an ibverbs device read from sysfs, so that no device has to be opened.
double SysfsTotalActiveGbps(const std::string& name) {
  namespace fs = std::filesystem;
  double total = 0;
  std::error_code ec;
  for (const auto& port :
       fs::directory_iterator(fs::path("/sys/class/infiniband") / name / "ports", ec)) {
    std::string state, rate;
    std::getline(std::ifstream(port.path() / "state"), state);
    std::getline(std::ifstream(port.path() / "rate"), rate);
    if (state.rfind("4:", 0) != 0) continue;  // not ACTIVE
    total += std::strtod(rate.c_str(), nullptr);
  }
  return total;
}

// Whether MORI_RDMA_DEVICES, in the same syntax RdmaContext reads, leaves `name` out.
bool ExcludedByRdmaDevicesEnv(const std::string& name) {
  const char* env = std::getenv("MORI_RDMA_DEVICES");
  if (env == nullptr) return false;
  std::string str(env);
  bool exclude = !str.empty() && str[0] == '^';
  if (exclude) str = str.substr(1);
  std::set<std::string> listed;
  std::stringstream ss(str);
  for (std::string dev; std::getline(ss, dev, ',');) {
    dev.erase(0, dev.find_first_not_of(" \t"));
    dev.erase(dev.find_last_not_of(" \t") + 1);
    if (!dev.empty()) listed.insert(dev);
  }
  if (listed.empty()) return false;
  return exclude ? listed.count(name) > 0 : listed.count(name) == 0;
}

}  // namespace

void TopoSystemNet::Load() {
  // Verbs (ibverbs) NICs. Non-verbs fabrics (e.g. HPE Slingshot/CXI) are
  // discovered by their transport backend and injected via AddNic().
  try {
    application::RdmaContext rdma(application::RdmaBackendType::IBVerbs);
    auto devices = rdma.GetRdmaDeviceList();

    for (auto& dev : devices) {
      // TODO: finish nic plane
      auto nic = std::make_unique<TopoNodeNic>();
      auto rPath = std::filesystem::canonical(dev->GetIbvDevice()->ibdev_path);
      nic->name = dev->Name();
      nic->busId = ParseBusIdFromSysfs(rPath);
      if (nic->busId.packed == 0) {
        MORI_APP_WARN(
            "TopoSystemNet: NIC {} has no PCI BDF in its sysfs path {}; it is not paired with a "
            "GPU automatically (MORI_DISABLE_TOPO=1 picks NICs by index)",
            nic->name, rPath.string());
      }
      nic->totalGbps = dev->TotalActiveGbps();

      nics.emplace_back(std::move(nic));
    }
  } catch (const std::exception& e) {
    MORI_APP_WARN("TopoSystemNet: ibverbs enumeration failed ({}); continuing without verbs NICs",
                  e.what());
  }
  // Only when MORI_RDMA_DEVICES is set, and only the devices it excludes: a device
  // RdmaContext skipped for another reason (an unsupported vendor, say) must not take part
  // in the pairing.
  if (std::getenv("MORI_RDMA_DEVICES") != nullptr) LoadFilteredOutNics();
}

void TopoSystemNet::LoadFilteredOutNics() {
  // NICs MORI_RDMA_DEVICES hides are listed without being opened (one may be excluded
  // because it is broken), from the ibverbs device list and sysfs.
  int num = 0;
  ibv_device** list = ibv_get_device_list(&num);
  if (list == nullptr) return;
  for (int i = 0; list[i] != nullptr; i++) {
    std::string name = list[i]->name;
    bool known =
        std::any_of(nics.begin(), nics.end(), [&](const auto& n) { return n->name == name; });
    if (known || !ExcludedByRdmaDevicesEnv(name)) continue;
    std::error_code ec;
    auto rPath = std::filesystem::canonical(list[i]->ibdev_path, ec);
    if (ec) continue;
    auto nic = std::make_unique<TopoNodeNic>();
    nic->name = name;
    nic->busId = ParseBusIdFromSysfs(rPath);
    nic->totalGbps = SysfsTotalActiveGbps(name);
    nic->enabled = false;
    nics.emplace_back(std::move(nic));
  }
  ibv_free_device_list(list);
}

void TopoSystemNet::AddNic(std::string name, PciBusId busId, double totalGbps) {
  auto nic = std::make_unique<TopoNodeNic>();
  nic->name = std::move(name);
  nic->busId = busId;
  nic->totalGbps = totalGbps;
  nics.emplace_back(std::move(nic));
}

int TopoSystemNet::NumNics() const { return GetNics().size(); }

std::vector<TopoNodeNic*> TopoSystemNet::GetNics() const {
  std::vector<TopoNodeNic*> v;
  for (const auto& nic : nics)
    if (nic->enabled) v.push_back(nic.get());
  return v;
}

std::vector<TopoNodeNic*> TopoSystemNet::GetAllNics() const {
  std::vector<TopoNodeNic*> v(nics.size());
  for (int i = 0; i < nics.size(); i++) v[i] = nics[i].get();
  return v;
}

}  // namespace application
}  // namespace mori
