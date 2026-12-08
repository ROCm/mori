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

// A communication group's view of its topology. Every member contributes a record of
// what it sees, and every member builds the view from all the records; given the same
// records they build the same view, or reject it with the same message. Plans that
// every member computes on its own (replicated plans) read their topology from here.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "mori/opt/status.hpp"

namespace mori::opt {

// One member's contribution: fixed-size and trivially copyable, so any transport can
// gather it. Every field is this member's own local knowledge.
struct MemberRecord {
  uint64_t host = 0;      // HostKey(its host id)
  uint64_t snapshot = 0;  // Fingerprint() of its LocalSnapshot, 0 if it has none
  uint64_t planning = 0;  // a digest of what replicated planning reads from it
  int32_t kfdNode = -1;   // its GPU on its host
  int32_t lsaStart = 0;   // its LSA domain as its transport reports it:
  int32_t lsaSize = 1;    // ranks [lsaStart, lsaStart + lsaSize)
  int32_t unused = 0;     // no implicit padding: records are compared byte for byte
  char nic[64] = {};      // the NIC it sends through, empty for none
};

uint64_t HostKey(std::string_view hostId);
// Writes `name` into a record's NIC field; false when it doesn't fit.
bool SetNic(MemberRecord* record, std::string_view name);

struct LsaDomain {
  int start = 0;
  int size = 0;
};

struct GroupView {
  int size = 0;
  // Ranks that load and store into each other's windows, in rank order; they
  // partition the group.
  std::vector<LsaDomain> lsaDomains;
  int ranksPerDomain = 0;  // every domain's size when all are equal and aligned, else 0
  // Each rank's NIC as a dense id over the group, or empty when some rank has none.
  std::vector<int> nicOfRank;
  std::vector<uint64_t> snapshots;  // per rank
  uint64_t planning = 0;            // the planning digest every member shares
  uint64_t topologyEpoch = 0;       // changes only at an agreed epoch boundary
  uint64_t fingerprint = 0;         // over everything above
};

// Builds the view from every member's record, in rank order. kInvalidArgument, naming
// the ranks, when the records contradict each other: planning digests that differ, or
// LSA domains that don't contain their member, overlap, or disagree among their members.
// `planningInputs` says what the caller's planning digest covers, for that message.
Status BuildGroupView(const std::vector<MemberRecord>& members, GroupView* out,
                      std::string_view planningInputs = "planning inputs");

}  // namespace mori::opt
