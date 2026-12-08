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

// Agreement over whatever channel a group has: CCO's bootstrap network, a framework's
// own control channel, or UMBP's metadata service. Groups agree at attach, prepare or
// an epoch change, never per operation. Replicated plans need identical inputs on every
// member, so the members gather what each sees and check it together.
#pragma once

#include <cstddef>

#include "mori/opt/status.hpp"
#include "mori/opt/topology/group_view.hpp"

namespace mori::opt {

class AgreementChannel {
 public:
  virtual ~AgreementChannel() = default;
  virtual int Rank() const = 0;
  virtual int Size() const = 0;
  // Collective: every member contributes `bytes` bytes and receives every member's,
  // in rank order, at `all`. kUnavailable when the transport fails.
  virtual Status AllGather(const void* mine, size_t bytes, void* all) = 0;
};

// Collective: gathers every member's record and builds the group's view from them
// (BuildGroupView). Every member sees the same records, so all of them return the same
// view, or fail with the same message; only a transport failure can make them differ.
Status AgreeOnGroupView(AgreementChannel& channel, const MemberRecord& mine, GroupView* out,
                        std::string_view planningInputs = "planning inputs");

}  // namespace mori::opt
