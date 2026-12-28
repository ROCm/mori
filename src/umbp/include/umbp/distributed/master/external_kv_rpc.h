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

#include <string>
#include <utility>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/master/external_kv_reports.h"
#include "umbp/distributed/tier_proto.h"

namespace mori::umbp {

// Tells the master of a change at `node_id`.  `call(name, rpc)` makes the call, by running
// rpc(grpc::ClientContext*).
template <typename Call>
grpc::Status TellMaster(::umbp::UMBPMaster::Stub* stub, const std::string& node_id,
                        const ExternalKvReports::Change& change, const Call& call) {
  using Kind = ExternalKvReports::Change::Kind;
  using Stub = ::umbp::UMBPMaster::Stub;
  const auto send = [&](const char* name, auto request, auto response, auto method) {
    request.set_node_id(node_id);
    return call(name,
                [&](grpc::ClientContext* ctx) { return (stub->*method)(ctx, request, &response); });
  };
  const auto with_hashes = [&](auto request) {
    request.set_tier(TierToProto(change.tier));
    for (const auto& hash : change.hashes) request.add_hashes(hash);
    return request;
  };
  switch (change.kind) {
    case Kind::kReport:
      return send("ReportExternalKvBlocks", with_hashes(::umbp::ReportExternalKvBlocksRequest{}),
                  ::umbp::ReportExternalKvBlocksResponse{}, &Stub::ReportExternalKvBlocks);
    case Kind::kRevoke:
      return send("RevokeExternalKvBlocks", with_hashes(::umbp::RevokeExternalKvBlocksRequest{}),
                  ::umbp::RevokeExternalKvBlocksResponse{}, &Stub::RevokeExternalKvBlocks);
    case Kind::kRevokeTier: {
      ::umbp::RevokeAllExternalKvBlocksAtTierRequest request;
      request.set_tier(TierToProto(change.tier));
      return send("RevokeAllExternalKvBlocksAtTier", std::move(request),
                  ::umbp::RevokeAllExternalKvBlocksAtTierResponse{},
                  &Stub::RevokeAllExternalKvBlocksAtTier);
    }
    case Kind::kRevokeAll:
      return send("RevokeAllExternalKvBlocksForNode",
                  ::umbp::RevokeAllExternalKvBlocksForNodeRequest{},
                  ::umbp::RevokeAllExternalKvBlocksForNodeResponse{},
                  &Stub::RevokeAllExternalKvBlocksForNode);
  }
  return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "unknown change");
}

}  // namespace mori::umbp
