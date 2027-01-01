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

## A master that restarts

A new master knows no node and no key. Every node notices the lost
connection, registers again and reports all it holds, so the view is complete
again about a second after the master is up, plus the time the reports take.
Until then a node's keys are found on that node only. The node also remembers
the external KV it has registered, since the engine it got that from reports
nothing but changes. A registration that a sidecar makes for another node is
not remembered, and has to be made again.

The keys go out as ADDs in bounded bundles, not as a full snapshot. A master
that just registered a node has nothing for a snapshot to replace, and a
snapshot is one message with one deadline however many keys it carries. A
node reports the moment it learns that it was expired, so the master finishes
dropping an expired node's keys before it registers that node again. The
[restart tests](../../../tests/cpp/umbp/distributed/test_master_restart.cpp)
cover both sides.

Neither side has to start first. A node that finds no master serves its own
engine and joins when one answers.

## A node that dies

The heartbeats a dead node misses give it away only after
`UMBP_HEARTBEAT_TTL_SEC` times `UMBP_MAX_MISSED_HEARTBEATS`, half a minute by
default. Until then the master would answer the lookups of other nodes with
keys nobody can read any more, and send them puts. So it holds a connection to
each node's peer service, which breaks milliseconds after the process has ended.
The node is expired if the connection then cannot be made again, or once another
node registers with its address. A node the master cannot reach that way is left
to its heartbeats. One expired by mistake, for example because it stood still for
10 s, hears of it with its next heartbeat and reports itself again, with the
external KV it had registered.

A killed process ends only when the kernel has freed its memory, about 20 s per
TiB of 4 KiB pages, and keeps its connections until then. So the master pings
the nodes over these connections, and a node pings the one it waits for. A ping
that is not answered within 3 s breaks the connection: a read of a dying node's
keys is a miss after about 6 s, and after about 7 s nobody is sent there.

A standalone server that restarts joins as a new node, `UMBP_NODE_ID` with a
random suffix. It need not wait for its predecessor's record to go, and no
other node takes it for the one whose addresses and RDMA keys it remembers.

## A master that does not answer

A node goes on as a cache of its own: puts are stored on it, and reads and
lookups see what it holds, unless `UMBP_DISTRIBUTED_LOCAL_FIRST=0` (for a client
inside the engine, `local_first=False`) sends every read to the master first. The
master hears of the new keys when it is back.
One call waits for a master that is stuck or cut off
(`UMBP_MASTER_RPC_TIMEOUT_MS`). The calls after it do not ask until a
heartbeat gets through, since an engine's scheduler would otherwise wait that
long for every request. With `UMBP_EVICTION_MODE=master` nobody evicts from memory
in the meantime, and a node whose memory is full refuses puts.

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
