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
#include "umbp/common/nic_limits.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "mori/application/transport/rdma/providers/ionic/ionic.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori::umbp {
namespace {

// The firmware that takes a larger region: 1.117.5 from build 190 on.
constexpr application::IonicFwVersion kUnlimitedFrom{1, 117, 5, 190}, kUnlimitedTo{1, 118, 0, 0};

std::string FirmwareName(const std::optional<application::IonicFwVersion>& v) {
  if (!v) return "unknown";
  const auto& [major, minor, patch, build] = *v;
  return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch) + "-a-" +
         std::to_string(build);
}

// The firmware of this host's AINICs, the RDMA devices the ionic driver binds;
// nullopt for one whose version cannot be read.  Read once.
const std::vector<std::optional<application::IonicFwVersion>>& AinicFirmware() {
  static const auto versions = [] {
    std::vector<std::optional<application::IonicFwVersion>> found;
    std::error_code ec;
    for (const auto& dev : std::filesystem::directory_iterator("/sys/class/infiniband", ec)) {
      std::error_code link_ec;
      const auto driver = std::filesystem::read_symlink(dev.path() / "device" / "driver", link_ec);
      if (link_ec || driver.filename() != "ionic") continue;
      found.push_back(application::ReadIonicFwVersion(dev.path().filename().c_str()));
    }
    return found;
  }();
  return versions;
}

// Whether an AINIC of this host has the limit, or may have.
bool AinicLimitApplies() {
  const auto& firmware = AinicFirmware();
  return std::any_of(firmware.begin(), firmware.end(),
                     [](const auto& v) { return !v || *v < kUnlimitedFrom || *v >= kUnlimitedTo; });
}

std::atomic<uint64_t> g_pages_for_test{0};

}  // namespace

void SetNicRegionLimitForTest(uint64_t pages) { g_pages_for_test = pages; }

uint64_t NicRegionLimitBytes(uint64_t page_size) {
  static const bool applies = AinicLimitApplies();
  if (const uint64_t pages = g_pages_for_test) return pages * page_size;
  return applies ? kAinicRegionPages * page_size : std::numeric_limits<uint64_t>::max();
}

uint64_t UsableAsOneNicRegion(std::string_view what, uint64_t bytes, uint64_t page_size,
                              std::string_view remedy) {
  if (page_size == 0 || bytes <= NicRegionLimitBytes(page_size)) return bytes;
  std::set<std::string> names;
  for (const auto& v : AinicFirmware()) names.insert(FirmwareName(v));
  std::string versions;
  for (const auto& name : names) versions += (versions.empty() ? "" : ", ") + name;
  MORI_UMBP_WARN(
      "[UMBP] only {} of {} MiB of the {} are used: an AINIC of this host (firmware {}) translates "
      "no more than {} pages of a memory region, of {} KiB here. {}",
      NicRegionLimitBytes(page_size) >> 20, bytes >> 20, what, versions, kAinicRegionPages,
      page_size >> 10, remedy);
  return NicRegionLimitBytes(page_size);
}

}  // namespace mori::umbp
