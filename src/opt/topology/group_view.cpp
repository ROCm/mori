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
#include "mori/opt/topology/group_view.hpp"

#include <cstring>
#include <map>
#include <string>
#include <utility>

#include "mori/opt/hash.hpp"

namespace mori::opt {

namespace {

std::string Domain(int start, int size) {
  return "[" + std::to_string(start) + ", " + std::to_string(start + size) + ")";
}

// A NIC field that may lack its terminator.
std::string NicName(const MemberRecord& m) {
  return std::string(m.nic, strnlen(m.nic, sizeof(m.nic)));
}

}  // namespace

uint64_t HostKey(std::string_view hostId) { return Hasher("mori-opt-host-v1").Add(hostId).value(); }

bool SetNic(MemberRecord* record, std::string_view name) {
  if (name.size() >= sizeof(record->nic)) return false;
  std::memset(record->nic, 0, sizeof(record->nic));
  std::memcpy(record->nic, name.data(), name.size());
  return true;
}

Status BuildGroupView(const std::vector<MemberRecord>& members, GroupView* out,
                      std::string_view planningInputs) {
  const int n = static_cast<int>(members.size());
  if (n < 1) return Status::Invalid("a group needs at least one member");
  for (int r = 1; r < n; ++r) {
    if (members[r].planning != members[0].planning) {
      return Status::Invalid("ranks 0 and " + std::to_string(r) + " differ in their " +
                             std::string(planningInputs) + "; every rank must use the same");
    }
  }
  for (int r = 0; r < n; ++r) {
    const MemberRecord& m = members[r];
    if (m.lsaSize < 1 || m.lsaStart < 0 || m.lsaStart > n - m.lsaSize || r < m.lsaStart ||
        r >= m.lsaStart + m.lsaSize) {
      return Status::Invalid("rank " + std::to_string(r) + " reports the LSA domain " +
                             Domain(m.lsaStart, m.lsaSize) +
                             ", which does not hold it in a "
                             "group of " +
                             std::to_string(n));
    }
  }
  for (int r = 0; r < n; ++r) {
    const MemberRecord& m = members[r];
    for (int q = m.lsaStart; q < m.lsaStart + m.lsaSize; ++q) {
      if (members[q].lsaStart != m.lsaStart || members[q].lsaSize != m.lsaSize) {
        return Status::Invalid("ranks " + std::to_string(r) + " and " + std::to_string(q) +
                               " disagree on their LSA domain: " + Domain(m.lsaStart, m.lsaSize) +
                               " and " + Domain(members[q].lsaStart, members[q].lsaSize));
      }
    }
  }

  GroupView v;
  v.size = n;
  v.planning = members[0].planning;
  for (int r = 0; r < n; r += members[r].lsaSize) {
    v.lsaDomains.push_back({members[r].lsaStart, members[r].lsaSize});
  }
  v.ranksPerDomain = v.lsaDomains[0].size;
  for (const LsaDomain& d : v.lsaDomains) {
    if (d.size != v.ranksPerDomain || d.start % v.ranksPerDomain != 0) v.ranksPerDomain = 0;
  }
  // NIC ids in order of first use, by host and name.
  std::map<std::pair<uint64_t, std::string>, int> ids;
  bool everyRankHasNic = true;
  for (const MemberRecord& m : members) {
    const std::string nic = NicName(m);
    if (nic.empty()) everyRankHasNic = false;
    v.nicOfRank.push_back(ids.emplace(std::make_pair(m.host, nic), ids.size()).first->second);
    v.snapshots.push_back(m.snapshot);
  }
  if (!everyRankHasNic) v.nicOfRank.clear();

  Hasher h("mori-opt-group-view-v1");
  h.Add(static_cast<uint64_t>(n));
  for (const LsaDomain& d : v.lsaDomains) {
    h.Add(static_cast<uint64_t>(d.start)).Add(static_cast<uint64_t>(d.size));
  }
  h.Add(v.nicOfRank.size());
  for (int id : v.nicOfRank) h.Add(static_cast<uint64_t>(id));
  for (uint64_t s : v.snapshots) h.Add(s);
  v.fingerprint = h.Add(v.planning).Add(v.topologyEpoch).value();
  *out = std::move(v);
  return Status::Ok();
}

}  // namespace mori::opt
