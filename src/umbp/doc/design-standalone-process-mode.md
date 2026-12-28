# Standalone UMBP process mode

Multiple workers can share one pool without dividing host capacity by the
worker count. The trade-off is another failure boundary: a server that
restarts has lost the pool's contents and every worker's registrations, which
the workers [renew](#a-server-that-restarts). Size and supervise the pool
for the host, independently of the memory each worker maps.

Prefer an externally managed server when workers have different lifetimes
or deployment settings. With [auto-start](../standalone/standalone_process_client.cpp)
the launching worker supplies the initial environment. A later connection
cannot configure a process that is already serving other workers. The
[server parser](../standalone/bin/standalone_server_main.cpp) owns deployment
selection. See [configuration](runtime-env-vars.md), and
[deploying it](../../../docs/umbp-overview.md#deploying-the-standalone-server) for
what its container and its host need.

## A server that restarts

Workers outlive their server. Each notices that it is gone, waits for one at
the same address and registers its memory and its KV Indexer configuration
again, from a thread of its own. Registering the KV cache of a GPU takes
seconds, and an engine's scheduler thread must not spend them in a cache
call, so nothing waits: until a worker is registered, puts are refused and
reads and lookups miss. Lookups miss even where the server could answer them,
because an engine loads what it is told exists, and a failed load can cost it
the request. vLLM looks up in its scheduler's process, whose client has no memory
to register and is ready before the workers are: for that moment it depends on
`kv_load_failure_policy`. The [restart tests](../../../tests/cpp/umbp/distributed/test_sim.cpp)
(`SimRestartTest`) cover the steps in between.

A server that is killed keeps its connections for a while: the kernel frees its
memory first, about 20 s for each TB of 4 KiB pages. So the server also holds a
robust mutex in memory it shares with each worker. The kernel marks that as soon
as the process is killed, and the worker then ends every call that still waits
(`DeathNotice`).

The cache starts empty. External KV reports are not repeated: the worker's
identity returns with its registration, and what it had reported is still
there only if the master did not expire it meanwhile. Starting a new server
is the supervisor's part. A put or get has no client timeout, since the
server may use the caller's memory until it answers. For the same reason a
call that the server's death cuts off fails half a second later: remote data the
server had asked its NIC for can still be on its way.

One server serves an address. A second one, whether auto-start raced a
supervisor or a restart came before the old server was gone, refuses to start
instead of taking the sockets over and splitting the workers between the two.
The lock is `<socket path>.lock`; it is let go when its holder exits, however
it exits.

## 5.3 Shutdown

A worker can disappear during descriptor handoff. Waiting indefinitely
for that worker would also prevent unrelated users from shutting down.
Conversely, closing a socket alone gives no evidence that an outstanding
transfer has stopped touching the mapping. A stopping server therefore lets
its running data calls answer before gRPC may cancel anything: a cancelled
call looks failed to a worker, which then reuses memory the server is still
copying. The [IPC tests](../../../tests/cpp/umbp/distributed/test_standalone_shm_ipc.cpp)
cover half-open connections, a deregistration race and writer progress.

A crash is over only once the core is written, which used to take minutes for a
big pool, with every connection open and nobody to answer. The pool and the
workers' memory are not part of the core, and the server closes its connections
before it is written (`HangUpOnCrash`). The master does the same.

## 6.3 Backend registration lifecycle

Mapping the same pages in two processes avoids a copy but gives each process
a different address. Pass region-relative offsets across the
[IPC boundary](../distributed/proto/umbp_standalone.proto). Completion is
what makes the result safe for a worker to consume. The
[server](../standalone/standalone_server.cpp) must keep its mapping alive
through the last backend access, including during shutdown. A release therefore
waits for that worker's own data calls. It does not wait for those of the others,
which overlap without end where the pool is busy, and they do not wait for it.

## External KV ownership

The shared pool identifies a server. External KV identifies state held by
an individual worker. Collapsing these identities could attribute one
worker's blocks to a sibling. A heartbeat issued by the
[identity client](../standalone/external_kv_identity_client.cpp) in a
surviving server alone cannot establish that the worker is alive; its
[lifeline](#worker-exit) does.

## Worker exit

A worker opens a lifeline when it starts, a connection to the descriptor
socket that it holds for as long as it lives. The kernel closes it however the
worker exits, and the server then releases what the worker had registered, as
if it had deregistered, and registers nothing more for it. Otherwise the server's mapping would
keep a dead worker's GPU memory allocated, so that an engine restarted on
that GPU finds it taken, and the worker's external KV identity would go on
heartbeating for blocks that are gone. A worker that forks shares its
lifeline with the child: its exit is noticed once both have exited. An older
server refuses the lifeline, and the worker goes on without one.
