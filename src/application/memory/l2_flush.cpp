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
#include "mori/application/memory/l2_flush.hpp"

#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "mori/utils/env_utils.hpp"
#include "mori/utils/mori_log.hpp"
#include "src/application/memory/l2_flush_code_objects.hpp"

namespace mori {
namespace application {

namespace {

// hipMemAllocationTypeUncached; the symbol is missing from some HIP headers.
constexpr int kUncachedType = 0x40000000;
// Loading costs ~0.13 ms and holds 2 MB of VRAM until unloaded; unloading costs ~1.5 ms.
constexpr size_t kMaxKeptModules = 8;

std::mutex gMutex;
std::unordered_map<int, const L2FlushCodeObject*> gCodeObjectByDevice;
std::vector<hipModule_t> gKept;
bool gLogged = false;
bool gWarnedMissing = false;

// The code object for dev's arch, or null if dev does not need the flush. Holds gMutex.
const L2FlushCodeObject* CodeObjectFor(int dev) {
  auto it = gCodeObjectByDevice.find(dev);
  if (it != gCodeObjectByDevice.end()) return it->second;
  const L2FlushCodeObject* found = nullptr;
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
    std::string arch = prop.gcnArchName;
    arch = arch.substr(0, arch.find(':'));
    for (const L2FlushCodeObject* o = kL2FlushCodeObjects; o->arch != nullptr; ++o) {
      if (arch == o->arch) found = o;
    }
    if (found == nullptr && (arch == "gfx942" || arch == "gfx950") && !gWarnedMissing) {
      gWarnedMissing = true;
      MORI_APP_WARN("MORI_FLUSH_L2_ON_UNCACHED_FREE: this build has no L2 flush code object for {}",
                    arch);
    }
  }
  gCodeObjectByDevice[dev] = found;
  return found;
}

// The owner device of an uncached handle, or -1.
int UncachedOwner(hipMemGenericAllocationHandle_t handle) {
  hipMemAllocationProp prop{};
  if (handle == nullptr || hipMemGetAllocationPropertiesFromHandle(&prop, handle) != hipSuccess) {
    return -1;
  }
  if (static_cast<int>(prop.type) != kUncachedType ||
      prop.location.type != hipMemLocationTypeDevice) {
    return -1;
  }
  return prop.location.id;
}

bool FlushDevice(int dev, bool waitForDevice) {
  std::lock_guard<std::mutex> lock(gMutex);
  const L2FlushCodeObject* obj = CodeObjectFor(dev);
  if (obj == nullptr) return false;

  int prev = -1;
  (void)hipGetDevice(&prev);
  if (prev != dev) (void)hipSetDevice(dev);
  // The write-back must come after the last access; loading does not wait for running kernels.
  hipError_t err = waitForDevice ? hipDeviceSynchronize() : hipSuccess;
  hipModule_t module = nullptr;
  if (err == hipSuccess) err = hipModuleLoadData(&module, obj->data);
  if (prev != dev) (void)hipSetDevice(prev);
  if (err != hipSuccess) {
    MORI_APP_WARN("L2 flush before freeing uncached memory failed on device {}: {}", dev,
                  hipGetErrorString(err));
    return false;
  }
  if (!gLogged) {
    gLogged = true;
    MORI_APP_INFO(
        "MORI_FLUSH_L2_ON_UNCACHED_FREE: writing back the L2 of device {} ({}) before "
        "releasing uncached memory",
        dev, obj->arch);
  }
  gKept.push_back(module);
  if (gKept.size() > kMaxKeptModules) {
    (void)hipModuleUnload(gKept.front());
    gKept.erase(gKept.begin());
  }
  return true;
}

}  // namespace

bool FlushL2BeforeRelease(hipMemGenericAllocationHandle_t handle) {
  if (!env::IsEnvVarEnabled("MORI_FLUSH_L2_ON_UNCACHED_FREE")) return false;
  const int dev = UncachedOwner(handle);
  return dev >= 0 && FlushDevice(dev, false);
}

bool FlushL2BeforeFree(int device) {
  return env::IsEnvVarEnabled("MORI_FLUSH_L2_ON_UNCACHED_FREE") && FlushDevice(device, true);
}

bool FlushL2Now(int device) { return FlushDevice(device, true); }

bool FlushL2BeforeRelease(const std::vector<hipMemGenericAllocationHandle_t>& handles) {
  if (!env::IsEnvVarEnabled("MORI_FLUSH_L2_ON_UNCACHED_FREE")) return false;
  std::unordered_set<int> devices;
  for (auto handle : handles) {
    const int dev = UncachedOwner(handle);
    if (dev >= 0) devices.insert(dev);
  }
  bool flushed = false;
  for (int dev : devices) flushed |= FlushDevice(dev, false);
  return flushed;
}

}  // namespace application
}  // namespace mori
