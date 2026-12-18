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

// How MORI ranks an RDMA port's GIDs to pick the one its traffic uses, when MORI_IB_GID_INDEX
// doesn't name one. AutoSelectGidIndex reads the GIDs through ibverbs and RAS's NIC inventory
// reads them from sysfs; both rank them here, so both name the same GID. Free of ibverbs, so
// RAS needn't link it.

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <optional>
#include <string>

namespace mori {
namespace application {

enum class GidType { kIb, kRoceV1, kRoceV2 };

inline bool IsZeroGid(const uint8_t* gid) {
  for (int i = 0; i < 16; ++i) {
    if (gid[i] != 0) return false;
  }
  return true;
}

inline bool IsIpv4MappedGid(const uint8_t* gid) {
  for (int i = 0; i < 10; ++i) {
    if (gid[i] != 0) return false;
  }
  return gid[10] == 0xff && gid[11] == 0xff;
}

inline bool IsLinkLocalGid(const uint8_t* gid) { return gid[0] == 0xfe && (gid[1] & 0xc0) == 0x80; }

// Higher is better: RoCE v2 over RoCE v1 over IB, then an IPv4-mapped address over a global
// IPv6 one over a link-local one, then the lower index. A zero GID scores INT_MIN, so it is
// never picked.
inline int ScoreGid(const uint8_t* gid, GidType type, int index) {
  if (IsZeroGid(gid)) return INT_MIN;
  bool ipv4 = IsIpv4MappedGid(gid);
  bool globalIpv6 = !ipv4 && !IsLinkLocalGid(gid);
  int score = 0;
  if (type == GidType::kRoceV2) {
    score += 1000;
  } else if (type == GidType::kRoceV1) {
    score += 500;
  } else {
    score += 100;
  }
  if (ipv4) {
    score += 200;
  } else if (globalIpv6) {
    score += 100;
  }
  return score - index;
}

// A gid_attrs/types/<index> line from sysfs ("IB/RoCE v1", "RoCE v2"), or nullopt if it names
// no type.
inline std::optional<GidType> ParseSysfsGidType(std::string line) {
  std::transform(line.begin(), line.end(), line.begin(),
                 [](unsigned char ch) { return std::tolower(ch); });
  if (line.find("v2") != std::string::npos) return GidType::kRoceV2;
  if (line.find("v1") != std::string::npos) return GidType::kRoceV1;
  if (line.find("ib") != std::string::npos) return GidType::kIb;
  return std::nullopt;
}

}  // namespace application
}  // namespace mori
