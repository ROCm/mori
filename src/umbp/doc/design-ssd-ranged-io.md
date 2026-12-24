# Ranged I/O on SSD

A request for a few bytes has two costs. The owner reads from disk into a
registered staging buffer, then a transfer engine copies bytes from that
buffer. Reducing network traffic can leave disk traffic unchanged. Measure
both before changing staging policy. See [pure SSD mode](pure-ssd-mode.md)
for deployment and scratch sizing.

## D0. Range support

The staging buffer makes an SSD object addressable like other host memory.
A capability check distinguishes an unsupported request from a cache miss.
The [end-to-end tests](../../../tests/cpp/umbp/distributed/test_ssd_ranged_io.cpp)
cover local, remote and standalone access. A ranged put assembles a whole
object. Supporting partial updates would require a separate decision about
concurrent writers and atomic publication.

## D1. Local staging

An enclosing extent trades some extra disk traffic for one contiguous
mapping. Very sparse reads can still touch most of an object. The
[range mapping tests](../../../tests/cpp/umbp/distributed/test_range_map.cpp)
cover offsets relative to the staged window.

- **D1a.** Batching per [shard](../../../tests/cpp/umbp/local/test_sharded_ssd_tier.cpp)
  lets multiple drives progress independently.
- **D1b.** [Staging pressure](../../../tests/cpp/umbp/distributed/test_ssd_backend.cpp)
  can be temporary. Reporting a miss can cause a caller to exclude a peer
  that still holds the data.
- **D1c.** Two readers asking for the same key can need disjoint bytes.
  [Coalescing](../../../tests/cpp/umbp/distributed/test_peer_ssd_single_flight.cpp)
  is safe only when the in-flight read covers the requested extent.

## D2. Remote staging proposal

The reader can select spans after a remote owner stages a whole object.
Reducing disk reads at that owner would require communicating the extent
before resolution. Any [wire change](../distributed/proto/umbp_peer.proto)
needs to tolerate an older owner returning the whole object. A reader
assuming the requested base offset could silently copy the wrong bytes.
