# UMBP monitoring

Prometheus scrape fragments and the Grafana dashboards for a UMBP deployment.
Point Grafana at `grafana/dashboards/` and Prometheus at
`umbp_master.scrape.yml`; `example/docker-compose.yml` is a working stack that
does both.

Which fragment you want depends on where the metrics come out:

| Deployment | Fragment | Port |
| --- | --- | --- |
| With a master | `umbp_master.scrape.yml` | `9091` |
| Masterless (standalone server) | `umbp_standalone.scrape.yml` | `9092` |

A masterless node has no master to report to, so the standalone server serves
its own `/metrics` (see `UMBP_STANDALONE_METRICS_PORT`) and stamps the `node`
label the master used to add on ingest. **The dashboards below are the same
either way** — they are written against the series, not against the deployment
that published them.

## The dashboards

| Dashboard | Covers |
| --- | --- |
| `umbp_backends.json` | **Every storage medium and transfer engine**, in shared panels |
| `umbp_data_rate_bandwidth.json` | Per-client inbound/outbound data rate and BatchPut/BatchGet bandwidth |
| `umbp_rpc_call_rates.json` | Client capacity, routing and batch API call rates |
| `umbp_master_client_rpc_latency.json` | Master RPC latency, QPS and error rate by RPC |
| `umbp_external_kv.json` | The external-KV index: report/revoke/match and live block counts |

The last four are backend-agnostic — they measure the client, the master and
the KV index, which look the same whatever medium is underneath — and are
unchanged.

## One dashboard for every medium

`umbp_backends.json` is the one that got merged. It replaced the per-medium
dashboards (`umbp_ssd_tier.json`, and whatever the next medium would have
needed): every storage panel groups by `tier`, and every transfer panel by
`engine`, so DRAM, HBM and SSD appear as series in the same panel and can be
read against each other. There is deliberately **no dashboard per medium**.

That is a property of how the metrics are emitted, not a convention this file
asks you to follow. A medium does not name its own metrics: `InstrumentedBackend`
wraps every `MediumBackend` and derives the generic series from the interface
calls, and `CompositeTransferEngine` does the same for every engine it
dispatches to. **A backend or engine added to the code shows up in these panels
with no dashboard change and no metrics code of its own.**

The one thing a component publishes for itself is state its interface cannot
show from outside — what a device actually did, how full an internal arena is.
Those ride generic names with the specifics in a label
(`mori_umbp_backend_medium_events_total{tier="SSD", event="single_flight_dup"}`),
so they land in the existing "medium-internal" panels rather than needing new
ones. See `src/umbp/include/umbp/distributed/metrics/component_metrics.h` for
the vocabulary and the rule.

## Editing the dashboards

All five are plain Grafana JSON, edited the way Grafana dashboards normally
are: change the panel in the Grafana UI, export the dashboard, commit the JSON.

When you add a panel to `umbp_backends.json`, write the query against
**labels** — `sum by (tier) (...)`, `sum by (engine, direction) (...)` — never
against a metric name or a pinned matcher that spells one medium or one
transport (`mori_umbp_ssd_read_total`, `tier="SSD"`). A panel written the other
way stops covering the system the day someone adds a backend, which is exactly
the failure this dashboard replaced.

## Template variables

`umbp_backends.json` uses `node` and `tier`, populated from
`mori_umbp_client_capacity_total_bytes` — a metric every live deployment
publishes, so the pickers fill in as soon as one client registers.

## Client lookup latency

`mori_umbp_client_lookup_calls_total` counts completed nonempty lookup batches on
initialized clients. `mori_umbp_client_lookup_seconds_total` accumulates their
wall time in seconds. Both use `op="exists|contains"` and `phase="total|local"`.
`Exists` counts once as `exists`; duplicate keys do not add calls. Misses, RPC
failures and malformed responses still count as queries.

`total` covers local lookup, key classification, an optional Master RPC and
result merging. `local` covers only an executed `PeerPool::Lookup` or
`PeerPool::BatchContains` call. Route-first queries do not produce local
observations. Zero series are seeded before traffic; they are not observations.
Local time is part of total: do not add the two or subtract their averages to
infer RPC latency, since their call populations can differ. For Master RPC
latency, use the existing `mori_umbp_master_client_rpc_latency_seconds` histogram.

Mean batch latency in seconds over five minutes, with matching labels:

```promql
sum by (node, op, phase) (rate(mori_umbp_client_lookup_seconds_total[5m]))
/
sum by (node, op, phase) (rate(mori_umbp_client_lookup_calls_total[5m]))
```

The existing component publishing tick exports these counters to the master or
the masterless node's sink. Without either destination, lookup timing is disabled.

## Backend queue delay

A tier transition — a watermark offload or an eviction demotion — is queued, not run
by the thread that asked for it. `mori_umbp_client_tier_transition_delay_seconds_total`
sums how long one sat before its first byte moved, by `stage`:

- `queue`: enqueued -> the worker took the job; depth, plus what it was still copying.
- `lock`: there -> the pool lock every commit, resolve and evict also holds.
- `executor`: there -> inside the copy; the re-check and the planning, which is
  dispatch rather than contention, since nothing queues in front of the executor.

`mori_umbp_client_tier_transition_delayed_total` counts the transitions those sums
cover. It carries no `stage` label and must not be split by one: a delayed transition
passes through all three stages, so a per-stage count would be three identical series
and tell you nothing. The one count divides any stage's seconds.

The three are consecutive and disjoint, so they add up to the whole delay; the copy
itself is in `mori_umbp_transfer_seconds_total`. Only successful transitions are
summed — a failed move is in `mori_umbp_client_tier_transitions_total` with no delay
charged, and a job whose placement went stale is in neither — so `delayed_total`
sits below `tier_transitions_total{outcome="succeeded"}`.

The difference between the two is the successful moves that never went through the
queue, and there are two kinds: inline promote-on-read, and the prefetch copies
`PeerPool::Prefetch` makes for `BatchPrefetch`, which run straight on the executor.
Reading the gap as inline promotions alone overstates them on any node that
prefetches. A retried job is on the other side of that line but counted only once,
for its last attempt: re-queueing re-stamps the job, so the backoff between attempts
is not charged to anyone.

Where the delay goes, as a share of the whole, over five minutes:

```promql
sum by (node, stage) (rate(mori_umbp_client_tier_transition_delay_seconds_total[5m]))
/ ignoring(stage) group_left
sum by (node) (rate(mori_umbp_client_tier_transition_delay_seconds_total[5m]))
```

Mean seconds a transition waits in each stage. The count has no `stage`, so the join
matches on `node` alone and fans the one count out across the three stages:

```promql
sum by (node, stage) (rate(mori_umbp_client_tier_transition_delay_seconds_total[5m]))
/ on (node) group_left
sum by (node) (rate(mori_umbp_client_tier_transition_delayed_total[5m]))
```
