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
#include "mori/opt/topology/agreement.hpp"

#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace mori::opt {

static_assert(std::is_trivially_copyable_v<MemberRecord>, "records travel as raw bytes");
static_assert(sizeof(MemberRecord) == 3 * 8 + 4 * 4 + 64, "records have no padding bytes");

Status AgreeOnGroupView(AgreementChannel& channel, const MemberRecord& mine, GroupView* out,
                        std::string_view planningInputs) {
  const int n = channel.Size();
  const int rank = channel.Rank();
  if (n < 1 || rank < 0 || rank >= n) {
    return Status::Invalid("rank " + std::to_string(rank) + " of a group of " + std::to_string(n));
  }
  std::vector<MemberRecord> all(n);
  Status s = channel.AllGather(&mine, sizeof(MemberRecord), all.data());
  if (!s.ok()) return s;
  // What came back at this rank's place must be what it sent.
  if (std::memcmp(&all[rank], &mine, sizeof(MemberRecord)) != 0) {
    return Status::Unavailable("the agreement channel returned another record at rank " +
                               std::to_string(rank));
  }
  return BuildGroupView(all, out, planningInputs);
}

}  // namespace mori::opt
