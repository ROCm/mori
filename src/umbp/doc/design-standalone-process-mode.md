# Standalone UMBP process mode

Multiple workers can share one pool without dividing host capacity by the
worker count. The trade-off is another failure boundary. Server restarts can
invalidate registrations across all workers. Size and supervise the pool
for the host, independently of the memory each worker maps.

Prefer an externally managed server when workers have different lifetimes
or deployment settings. With [auto-start](../standalone/standalone_process_client.cpp)
the launching worker supplies the initial environment. A later connection
cannot configure a process that is already serving other workers. The
[server parser](../standalone/bin/standalone_server_main.cpp) owns deployment
selection. See [configuration](runtime-env-vars.md).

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

## 6.3 Backend registration lifecycle

Mapping the same pages in two processes avoids a copy but gives each process
a different address. Pass region-relative offsets across the
[IPC boundary](../distributed/proto/umbp_standalone.proto). Completion is
what makes the result safe for a worker to consume. The
[server](../standalone/standalone_server.cpp) must keep its mapping alive
through the last backend access, including during shutdown.

## External KV ownership

The shared pool identifies a server. External KV identifies state held by
an individual worker. Collapsing these identities could attribute one
worker's blocks to a sibling. A heartbeat issued by the
[identity client](../standalone/external_kv_identity_client.cpp) in a
surviving server alone cannot establish that the worker is alive. Account
for abnormal worker exit when interpreting external cache hits.
