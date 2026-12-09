# UMBP Residency Event Stream

`WatchResidency` streams every change to the master's view of where keys live:
`PUT` / `EVICT` per location `(key, node_id, tier, logical_tier)` on every tier,
and `NODE_UP` / `NODE_DOWN`. Fields and request options are documented in
`umbp.proto` (`ResidencyEvent`, `WatchResidencyRequest`). The
[KV Indexer export](https://github.com/ROCm/mori/blob/main/src/umbp/doc/kv-indexer-export.md)
is separate: it reports DRAM blocks by logical hash from the client.

```bash
UMBP_RESIDENCY_EVENT_BUFFER=1000000 umbp_master 0.0.0.0:50051 9091
umbp_residency_watch <master>:50051 [--duration SEC] [--quiet]
```

The buffer is how many recent events the master keeps (about 220 bytes each,
plus strings over 15 characters); unset, `WatchResidency` answers
`FAILED_PRECONDITION`. Up to `UMBP_RESIDENCY_MAX_WATCHERS` streams (16) each hold
a handler thread; one more is `RESOURCE_EXHAUSTED`, and a stream that fell out of
the log and wrote nothing for a reaper pass is `CANCELLED`. The gRPC port has no
authentication and the stream lists every key and node address: enable it only
where cluster components alone reach that port.

Events are published in the critical section that changes the store, only for
real changes; a full sync publishes the difference. Peers report committed writes
and freed bytes at each heartbeat (5 s by default), so a copy that comes and goes
between two heartbeats is never published. Events are absolute: per location the
latest wins, and replaying one is harmless. Per location they arrive in applied
order; a tier move is a `PUT` and an `EVICT` in either order. `NODE_DOWN`
precedes the node's `EVICT`s, though a heartbeat already being applied can land
after them (the master keeps those locations). Re-registering before expiry
sends `NODE_UP` with no `NODE_DOWN`; a full sync reviving an expired node sends
`NODE_UP` and its `PUT`s.

Start with `{snapshot: true}`: `NODE_UP`s and `PUT`s (`seq` 0), then
`SNAPSHOT_END`, whose `seq` is where live events resume. Keep the last `seq` and
`epoch`; resume with `{after_seq, epoch}`. Live events resume from before the
snapshot was read, so changes racing it replay and the consumer converges.
`OUT_OF_RANGE` (events dropped, or a restarted master's new epoch) means discard
state and snapshot again; if it follows `SNAPSHOT_END`, raise the buffer. The
master never waits for a consumer and persists nothing.

`umbp_residency_watch` uses `ResidencyView` (`residency_view.h`), prints JSON
lines and a final view with `"complete"`. Exit 0 complete, 3 if a snapshot did
not finish, 1 if refused or `UNIMPLEMENTED` (an older master), 4 if the master
never answered. The stream reports placement and each node's `peer_address`; it
does not report prefetch results or keep a prefix index.
