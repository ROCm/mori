# UMBP master control plane

Peers own the bytes. The master uses a heartbeat view of their locations and
capacity to suggest a route. This saves a synchronous directory update on
every mutation. The cost is a window in which a new copy is invisible or a
route names a copy that has already moved. A route alone cannot guarantee a
read, reserve space or prove that the last copy is safe to delete.

## Recovery and eviction

A gap in the event stream makes later deltas ambiguous. A full snapshot
repairs the view. Replaying older queued events after that snapshot could
resurrect a deleted location. Compare the [peer registry tests](../../../tests/cpp/umbp/distributed/test_backend_registry.cpp)
with the [master reconciliation tests](../../../tests/cpp/umbp/distributed/test_in_memory_master_metadata_store.cpp)
when changing this boundary. The latter also distinguish a lookup from a
route that affects leases and recency.

The master can rank cold keys across peers, but only the owner knows whether
a reader still depends on a particular allocation. Treat a victim selection
as a request. Physical capacity may remain occupied after a logical move.
The [eviction tests](../../../tests/cpp/umbp/distributed/test_master_eviction_chain.cpp)
exercise both peer and master decisions, including named tiers on one medium.

## Choosing a deployment

Use a master for discovery across nodes. A [masterless pool](../../../tests/cpp/umbp/distributed/test_no_master.cpp)
avoids that dependency for local access. To share a pool across worker
processes on one host, see [standalone mode](design-standalone-process-mode.md).
Process sharing and cross-node discovery are separate decisions.

The master also keeps a [directory of the L1 pools](design-l1-master.md) of
the standalone servers: which of them hold a block in HBM, and which one
writes it. It routes nothing by it. A store that has to evict is named the
blocks some server still holds in HBM, to drop first.

The [master protocol](../distributed/proto/umbp.proto) and
[peer protocol](../distributed/proto/umbp_peer.proto) define the wire formats.
See [placement policy](pool-rules.md) for routing choices and
[configuration](runtime-env-vars.md) for deployment settings.
