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
- **D1d.** SGLang's packed draft layer sits at the far end of each object and
  loads with layer 0, so that group's enclosing extent is nearly the whole
  object. With `UMBP_SSD_EXTENT_SPLIT_MIN_GAP` set (off by default), the
  medium [skips the widest gap](../../../tests/cpp/umbp/distributed/test_ssd_backend.cpp)
  between a key's ranges: two windows, staged back to back in one span.
  The group is then read as ranges, so it is not CRC-checked, and a loader
  that reads the later groups one after another no longer finds their bytes
  staged by the whole read. The `device_read_*` outcome counters count batch
  entries, so a split counts once per window; single-flight lead, dup and
  merged count it once.

## D2. Remote staging proposal

The reader can select spans after a remote owner stages a whole object.
Reducing disk reads at that owner would require communicating the extent
before resolution. Any [wire change](../distributed/proto/umbp_peer.proto)
needs to tolerate an older owner returning the whole object. A reader
assuming the requested base offset could silently copy the wrong bytes.
