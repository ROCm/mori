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

// Host ResidencyEvent -> wire ::umbp::ResidencyEvent, and the snapshot a
// WatchResidency subscriber starts from. Any value outside the known kinds /
// reasons maps to the proto's *_UNSPECIFIED.

#include <cstdint>
#include <functional>
#include <string>

#include "umbp.pb.h"
#include "umbp/distributed/master/master_metadata_store.h"
#include "umbp/distributed/master/residency_events.h"
#include "umbp/distributed/tier_proto.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

inline ::umbp::ResidencyEvent::Kind ResidencyKindToProto(ResidencyEvent::Kind kind) {
  switch (kind) {
    case ResidencyEvent::Kind::PUT:
      return ::umbp::ResidencyEvent::PUT;
    case ResidencyEvent::Kind::EVICT:
      return ::umbp::ResidencyEvent::EVICT;
    case ResidencyEvent::Kind::NODE_UP:
      return ::umbp::ResidencyEvent::NODE_UP;
    case ResidencyEvent::Kind::NODE_DOWN:
      return ::umbp::ResidencyEvent::NODE_DOWN;
    case ResidencyEvent::Kind::SNAPSHOT_END:
      return ::umbp::ResidencyEvent::SNAPSHOT_END;
    default:
      return ::umbp::ResidencyEvent::KIND_UNSPECIFIED;
  }
}

inline ::umbp::ResidencyEvent::Reason ResidencyReasonToProto(ResidencyEvent::Reason reason) {
  switch (reason) {
    case ResidencyEvent::Reason::HEARTBEAT:
      return ::umbp::ResidencyEvent::REASON_HEARTBEAT;
    case ResidencyEvent::Reason::FULL_SYNC:
      return ::umbp::ResidencyEvent::REASON_FULL_SYNC;
    case ResidencyEvent::Reason::NODE_UNREGISTERED:
      return ::umbp::ResidencyEvent::REASON_NODE_UNREGISTERED;
    case ResidencyEvent::Reason::NODE_EXPIRED:
      return ::umbp::ResidencyEvent::REASON_NODE_EXPIRED;
    case ResidencyEvent::Reason::SNAPSHOT:
      return ::umbp::ResidencyEvent::REASON_SNAPSHOT;
    case ResidencyEvent::Reason::REGISTERED:
      return ::umbp::ResidencyEvent::REASON_REGISTERED;
    default:
      return ::umbp::ResidencyEvent::REASON_UNSPECIFIED;
  }
}

// `epoch` is the log's (ResidencyEventLog::Epoch()).
inline ::umbp::ResidencyEvent ResidencyEventToProto(const ResidencyEvent& ev, uint64_t epoch) {
  ::umbp::ResidencyEvent out;
  out.set_seq(ev.seq);
  out.set_kind(ResidencyKindToProto(ev.kind));
  out.set_reason(ResidencyReasonToProto(ev.reason));
  out.set_key(ev.key);
  out.set_node_id(ev.node_id);
  out.set_tier(TierToProto(ev.tier));
  out.set_logical_tier(ev.logical_tier);
  out.set_size(ev.size);
  out.set_node_address(ev.node_address);
  out.set_peer_address(ev.peer_address);
  out.set_time_ms(ev.time_ms);
  out.set_epoch(epoch);
  return out;
}

// Snapshot entries (seq 0, reason SNAPSHOT): a registered node, and a location.
inline ::umbp::ResidencyEvent SnapshotNodeUp(const ClientRecord& record, uint64_t epoch) {
  ::umbp::ResidencyEvent ev;
  ev.set_kind(::umbp::ResidencyEvent::NODE_UP);
  ev.set_reason(::umbp::ResidencyEvent::REASON_SNAPSHOT);
  ev.set_node_id(record.node_id);
  ev.set_node_address(record.node_address);
  ev.set_peer_address(record.peer_address);
  ev.set_epoch(epoch);
  return ev;
}

inline ::umbp::ResidencyEvent SnapshotPut(const std::string& key, const Location& loc,
                                          uint64_t epoch) {
  ::umbp::ResidencyEvent ev;
  ev.set_kind(::umbp::ResidencyEvent::PUT);
  ev.set_reason(::umbp::ResidencyEvent::REASON_SNAPSHOT);
  ev.set_key(key);
  ev.set_node_id(loc.node_id);
  ev.set_tier(TierToProto(loc.tier));
  ev.set_logical_tier(loc.logical_tier);
  ev.set_size(loc.size);
  ev.set_epoch(epoch);
  return ev;
}

enum class SnapshotResult {
  COMPLETE,       // every entry was written
  CONSUMER_GONE,  // `write` returned false; nothing more was written
  UNSUPPORTED,    // the store cannot enumerate its locations
};

// Writes the store's current state through `write`: a NODE_UP for every alive
// node, then a PUT for every location. Store errors propagate as exceptions.
inline SnapshotResult WriteResidencySnapshot(
    const IMasterMetadataStore& store, uint64_t epoch,
    const std::function<bool(const ::umbp::ResidencyEvent&)>& write) {
  for (const auto& record : store.ListAliveClients()) {
    if (!write(SnapshotNodeUp(record, epoch))) return SnapshotResult::CONSUMER_GONE;
  }
  bool open = true;
  const bool enumerated = store.ForEachLocation([&](const std::string& key, const Location& loc) {
    if (open) open = write(SnapshotPut(key, loc, epoch));
  });
  if (!enumerated) return SnapshotResult::UNSUPPORTED;
  return open ? SnapshotResult::COMPLETE : SnapshotResult::CONSUMER_GONE;
}

}  // namespace mori::umbp
