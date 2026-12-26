# UMBP admin API and CLI (read-only)

A running master answers two operator questions without any client code:
where a key lives, and how a node is doing. The answers come over HTTP from the
master's metrics port, and the `mori umbp` CLI prints the same JSON.

Nothing here changes the store. The routes accept `GET` only (anything else is
`405`, with `Allow: GET`), and the handler holds the metadata store through a `const` reference,
so it can reach only the store's pure reads. A key lookup reads through
`InspectBlock`, not the `RouteGet` path, so it grants no lease, does not count
as an access and does not move the key in eviction order. Writes such as
pinning a key, quotas or draining a node are not part of this API.

## Where to reach it

The routes are off unless the master is started with `UMBP_MASTER_ADMIN_API=1`
(`MasterServerConfig::admin_api` for code that builds its own config). They
share the master's Prometheus listener: the second `umbp_master` argument,
`9091` by default. A master started with metrics disabled (`metrics_port = 0`
in `MasterServerConfig`) serves neither.

```bash
UMBP_MASTER_ADMIN_API=1 umbp_master 0.0.0.0:50051 9091   # /metrics and /admin/v1 on 9091
```

The listener binds every interface and has no authentication, which is why the
routes are opt-in: with them on, anyone who can reach the port can read key
names, their placement, node and peer addresses and tags, not only metrics.
Turn them on only where the port is on a network only operators and Prometheus
reach. A master without them answers `/admin/v1` like any unknown path (`404`),
and the CLI says how to turn them on.

| Route | Answers | Not found |
| --- | --- | --- |
| `GET /admin/v1/key?key=<key>` | every location of the key (node, peer address, physical tier, logical tier, size), its state, lease and access counters | `404`, `"state":"ABSENT"` |
| `GET /admin/v1/node?node_id=<id>` | status, health, heartbeat timing, per-tier capacity use | `404`, `"found":false` |
| `GET /admin/v1/nodes` | every `ALIVE` node, same fields as above | empty list |
| `GET /admin/v1` | the route list | |

Query values are URL-encoded (`curl --get --data-urlencode key=...` does it;
a hand-written `+` would decode to a space). A missing or empty parameter is
`400`, and a request line longer than 16 KiB (CRLF included) is `414`. A
request line has to end in a newline: one cut off before it is `400`. A
number that is not finite (a peer reporting `nan` utilization) is `null`, and
a key that is not valid UTF-8 comes back with each bad byte as `\ufffd`, so
the reply is always valid JSON.

Each connection is served on its own thread, up to 64 at once and up to 16
from one client address; a connection beyond either is closed unanswered until
one finishes, and counted in
`mori_metrics_server_rejected_connections_total{reason="server_full"|"client_limit"}`. Both directions are
bounded: a connection whose request line has not fully arrived within 3 s of
connecting (nothing sent, or a byte at a time) is closed, and so is one that
takes nothing of the reply for 5 s. A client that keeps reading gets the whole
reply however long it takes, so a large `/metrics` scrape over a slow link is
not cut. After the reply the server reads and discards what the client sent
after the request line (headers, at most 1 MiB, for at most 1 s) so closing
does not reset the connection under the reply. A stalled client holds only
its own connection, and holding up the port takes 64 such connections from at
least four client addresses at once.
When the process runs out of file descriptors, the server waits 100 ms
between attempts to accept a connection rather than retrying at once.

`/metrics` is that path exactly, with or without one trailing slash and a
query string; any other path, such as `/metrics/v2`, is not the Prometheus
dump.

## Key query

```bash
curl -s --get --data-urlencode 'key=<key>' http://<master>:9091/admin/v1/key
mori umbp --url http://<master>:9091 key '<key>'
```

`state` is one of:

| State | Meaning |
| --- | --- |
| `RESIDENT` | at least one copy is registered; no reader holds a lease |
| `LEASED` | resident, and a `RouteGet` granted a lease that has not run out (`lease.remaining_ms`); the master will not evict it until then |
| `ABSENT` | no copy registered (HTTP `404`) |

Each entry in `locations` is one copy: `(node_id, tier, logical_tier)` with its
`size_bytes`. `node_status` is that node's registration state (`ALIVE`,
`EXPIRED`, or `UNKNOWN` when the record is gone); `routable` is true when at
least one copy sits on an `ALIVE` node. Copies on an expiring node disappear
when the reaper runs, so a non-`ALIVE` entry is a short transient.

Lease and access fields are per key, not per copy: a `RouteGet` that resolves
any copy leases and touches the whole key. `access.access_count` counts those
`RouteGet`s and the reads peers report through heartbeats; it starts at zero
when the first copy is registered. Times are Unix epoch milliseconds.

Locations are what peers have reported through heartbeats, so a put shows up
once the writing node next ships its events: at its next heartbeat (every
`UMBP_HEARTBEAT_TTL_SEC / UMBP_HEARTBEAT_INTERVAL_DIVISOR` seconds, 5 s by
default), sooner when `UMBP_AUTO_FLUSH_EVENT_THRESHOLD` (128 by default)
unshipped events trigger a flush, or when the client calls `Flush()`. An
eviction likewise; see
[runtime-env-vars.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md).

## Node status

```bash
curl -s --get --data-urlencode 'node_id=<id>' http://<master>:9091/admin/v1/node
mori umbp --url http://<master>:9091 node <id>
mori umbp --url http://<master>:9091 nodes
```

`health` is derived from the master's own liveness settings:

| Health | Condition |
| --- | --- |
| `HEALTHY` | `ALIVE`, last heartbeat no older than `UMBP_HEARTBEAT_TTL_SEC` |
| `STALE` | still `ALIVE`, but the last heartbeat is older than the TTL. The reaper expires it once the age passes `heartbeat.expires_after_ms` (TTL x `UMBP_MAX_MISSED_HEARTBEATS`) |
| `EXPIRED` | the reaper flipped it to `EXPIRED` and dropped its key locations. It stays queryable by id until it re-registers; `/nodes` lists `ALIVE` nodes only |
| `UNKNOWN` | a status the admin API has no name for |

`heartbeat` carries `last_at_ms`, `age_ms`, the interval the master asked the
node to keep (`interval_ms`), `ttl_ms`, `expires_after_ms` and the last applied
event sequence number.

`tiers` lists the capacity the node last reported per physical tier: total,
available, used (total minus available), utilization, and the largest single
value it can admit. `logical_tiers` lists the named tiers of a node configured
with a backend policy. The figures come from the node's registration or its
last applied heartbeat: a keepalive (an idle node's heartbeat) or a heartbeat
that hit a sequence gap refreshes `heartbeat.age_ms` but not these figures, so
they can be older than that. The master's capacity gauges in `/metrics` follow
every heartbeat. A zero `max_allocatable_bytes` from the node is shown as
`available_bytes`, which is what it means.
A node that never reported capacity has `"capacity_reported": false` and an
empty `tiers` list.

## CLI

`mori umbp` ships with the `amd_mori` wheel. It uses only the Python standard
library and does not load the compiled UMBP module, so it runs on any machine
that can reach the master's metrics port.

```text
mori umbp [--url URL] [--json] [--timeout SEC] {key KEY | node NODE_ID | nodes}
```

`--url` defaults to `$UMBP_MASTER_ADMIN_URL`, then `http://127.0.0.1:9091`.
`--json` prints the master's answer unchanged. Exit status: `0` found, `1` key
or node not found, `2` anything else: the master could not be reached, answered
with an error, or answered with something that is not the admin API (such as
`--url` pointing at the gRPC port), so `1` always means "not found". The CLI
connects directly and ignores `http_proxy`, since the master is an in-cluster
endpoint. A key that starts with `-` goes after `--`: `mori umbp key -- -k1`.

The same `mori umbp` command also runs the pool-rules tool (`state`, `apply`,
`objects`, `profile`, `tune`, `settings`; see
[pool-rules-tuning.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/pool-rules-tuning.md)):
the first argument that names a subcommand picks the tool.

## Examples

Output from a master with two DRAM servers, `srv-a` and `srv-b`. Four 64 KiB
keys were put through `srv-a`. The master's put routing placed `blk-0000` and
`blk-0002` on `srv-a`, and `blk-0001` and `blk-0003` on `srv-b`. All four were
then read through `srv-b`, which fetched the two remote ones over RDMA (one
`RouteGet` each, so `access_count` is 1) and kept a copy
(`UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES`).

```console
$ export UMBP_MASTER_ADMIN_URL=http://10.0.0.5:9091
$ mori umbp nodes
NODE   STATUS  HEALTH   HB_AGE  PEER            CAPACITY (used/total per tier)
srv-a  ALIVE   HEALTHY  2.4s    10.0.0.5:16001  DRAM 128.0 KiB/1.0 GiB
srv-b  ALIVE   HEALTHY  2.4s    10.0.0.5:16101  DRAM 256.0 KiB/1.0 GiB

$ mori umbp node srv-a
node srv-a  status=ALIVE  health=HEALTHY  peer=10.0.0.5:16001  tags=-
heartbeat: last 2.3s ago (interval 5.0s, ttl 10.0s, expires after 30.0s), applied seq 1
capacity (as last reported):
TIER  USED       TOTAL    UTIL  AVAILABLE   MAX_ALLOC
DRAM  128.0 KiB  1.0 GiB  0.0%  1023.9 MiB  1023.9 MiB

$ mori umbp key blk-0000
key 'blk-0000'  state=RESIDENT  routable=yes  lease=none  accesses=1
NODE   TIER  LOGICAL  SIZE      NODE_STATUS  PEER
srv-a  DRAM  -        64.0 KiB  ALIVE        10.0.0.5:16001
srv-b  DRAM  -        64.0 KiB  ALIVE        10.0.0.5:16101

$ mori umbp key missing-key; echo "exit $?"
key 'missing-key': not found (ABSENT)
exit 1
```

The same key over HTTP:

```console
$ curl -s --get --data-urlencode key=blk-0001 http://10.0.0.5:9091/admin/v1/key
{"key":"blk-0001","found":true,"observed_at_ms":1796813098789,"state":"RESIDENT",
 "locations":[{"node_id":"srv-b","peer_address":"10.0.0.5:16101","node_status":"ALIVE",
 "tier":"DRAM","logical_tier":"","size_bytes":65536}],"routable":true,
 "lease":{"leased":false,"expires_at_ms":0,"remaining_ms":0},
 "access":{"created_at_ms":1796813081287,"last_accessed_at_ms":1796813081287,"access_count":0}}
$ curl -s -o /dev/null -w '%{http_code}\n' -X POST 'http://10.0.0.5:9091/admin/v1/key?key=blk-0001'
405
```

(The JSON is one line; it is wrapped here.) A node that stops heartbeating
(here `srv-a` frozen with `SIGSTOP`) turns `STALE` once its last heartbeat is
older than the TTL, then `EXPIRED` when the reaper runs past
`expires_after_ms`, and its copies leave every key:

```console
$ mori umbp node srv-a | head -2          # 17 s after the last heartbeat
node srv-a  status=ALIVE  health=STALE  peer=10.0.0.5:16001  tags=-
heartbeat: last 17.5s ago (interval 5.0s, ttl 10.0s, expires after 30.0s), applied seq 1
$ mori umbp node srv-a | head -2          # 45 s
node srv-a  status=EXPIRED  health=EXPIRED  peer=10.0.0.5:16001  tags=-
heartbeat: last 45.5s ago (interval 5.0s, ttl 10.0s, expires after 30.0s), applied seq 1
$ mori umbp key blk-0000
key 'blk-0000'  state=RESIDENT  routable=yes  lease=none  accesses=1
NODE   TIER  LOGICAL  SIZE      NODE_STATUS  PEER
srv-b  DRAM  -        64.0 KiB  ALIVE        10.0.0.5:16101
```

Resumed, the node re-registers and re-sends its keys in a full sync.
