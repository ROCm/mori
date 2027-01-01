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

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <cstdint>
#include <string>

#include "umbp_peer.grpc.pb.h"
#include "umbp_peer.pb.h"

namespace mori::umbp {

// The ranges of a request that name the caller's memory (FabricDirectRange),
// in the order in which one without a descriptor refers to the one before it.
template <class Visit>
void ForEachDirectRange(::umbp::BatchPushKeysRequest* request, Visit&& visit) {
  for (auto& key : *request->mutable_keys())
    for (auto& range : *key.mutable_ranges()) visit(&range);
}
template <class Visit>
void ForEachDirectRange(::umbp::BatchCommitSlotsRequest* request, Visit&& visit) {
  for (auto& entry : *request->mutable_entries())
    for (auto& range : *entry.mutable_pull()) visit(&range);
}

// Gives every range the descriptor it stands for.
template <class Request>
void SpellOutDescriptors(Request* request) {
  const std::string* last = nullptr;
  ForEachDirectRange(request, [&](::umbp::FabricDirectRange* range) {
    if (range->desc().empty() && last != nullptr) range->set_desc(*last);
    last = &range->desc();
  });
}

// Sends a request whose ranges leave out descriptors when `shared`. The peer
// said it takes them when the connection was set up. One that has been replaced
// by an older build since then refuses the request before it touches anything:
// it gets the ranges spelled out, and `shares` remembers that for the next ones.
template <class Request, class Send>
grpc::Status SendDirectRanges(std::atomic<bool>* shares, bool shared, Request* request,
                              Send&& send) {
  auto status = send(*request);
  if (!shared || status.error_code() != grpc::StatusCode::INVALID_ARGUMENT) return status;
  SpellOutDescriptors(request);
  status = send(*request);
  if (status.ok()) *shares = false;
  return status;
}

// A call that has a peer's GPU copy from or to this node's memory broke off. Waits until
// no such copy can be under way, or start, any more: `end` names the slots or pushes of
// the call, and the peer answers it once they are over. A peer that nobody listens for
// at `address` any more has ended them before it closed the port, or has crashed, and
// then its GPU gets two seconds for what it had queued. False if that cannot be told:
// the peer cannot be reached for a minute, does not know itself, or is too old to say.
// The memory must then stay as it is for good.
//
// `closed_since` is the peer's: when its port was first found closed (steady clock, ns),
// for the caller to set back to 0 when a call gets through. A call that was made after
// that has reached nobody, and need not wait. Null for a peer whose closed port says
// nothing (GetPeerInfoResponse.closes_port_last).
bool DirectCopiesEnded(::umbp::UMBPPeer::Stub* stub, const std::string& address,
                       const ::umbp::BatchAbortSlotsRequest& end,
                       std::atomic<int64_t>* closed_since);

}  // namespace mori::umbp
