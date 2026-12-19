# Tuning pool rules: `mori.umbp_tuning`

Pool rules (`pool-rules.md`) give a store one table per pool, replaceable while it runs. This
package holds what a tuner needs to know to replace those tables well: what can be changed, what
to watch, and what the store's own counters suggest. It decides nothing by itself and runs no
loop; a controller calls it.

The CLI, Python API and HTTP service use one pipeline.

```mermaid
flowchart LR
    P[Stable profile] --> G[Build complete policies]
    G --> S[Estimate retained + recovered reads]
    S --> B[Filter by optional SSD budget]
    B --> R[Rank by MB/s]
    R --> A[Standalone · best policy or hold]
    R --> T[TRIM · replay up to K alternatives]
```

It is pure Python and imports without the native module, so it works where the controller runs,
which need not be where the store runs. It talks to no store itself: the controller uses its own
client, or the `mori umbp` command.

## Use

```python
import json
from mori.umbp_tuning import catalog, state, writes

st = json.loads(client.get_pool_rules_state())
cat = catalog.catalog(state.facts(st))            # one store's catalogue

in_force, versions = state.read(st)               # umbp.<pool>.<tag>.<field> -> value
for knob in cat.knobs:
    print(knob.name, knob.kind, knob.baseline, knob.lo, knob.hi, knob.choices)

# rule changes the counters put forward, over one window of rates
for proposal in cat.hints(window_values, window_seconds, in_force):
    if cat.validate({**in_force, **proposal["values"]}):
        continue                                  # cannot be written: the reasons are returned
    # a proposal may hold values of several pools; a table is one pool's
    for pool, values in writes.by_pool(proposal["values"]).items():
        table = writes.table_write(st, pool, values, policy="my-tuner")
        if table is not None:
            client.set_pool_rules(pool, json.dumps(table))
    break
```

`table_write` raises `ValueError` for a value of another pool than the one named, and for a
name that is no rule field of a class. A shape's parameter (`umbp.<pool>.shape.<axis>`) is such a
name: expand it into the weights it sets first (`Shape.expand`).

From a shell, where `mori.umbp` imports, the `mori` command reads and writes a store that lives in
a `umbp_standalone_server` (one store a call). The address is `--address` or the environment's
`UMBP_STANDALONE_ADDRESS`; with neither it stops with a message (a client made without an address
would be a new, empty store of the command's own process). A server that does not answer is
waited for 30 s, or `--wait-s`, and then reported:

```bash
mori umbp state --address unix:/tmp/umbp.sock
echo '{"pool": "state", "table": {"rules": {"2": {"retain_s": 128}}}}' | \
  mori umbp apply --address unix:/tmp/umbp.sock
mori umbp objects --address unix:/tmp/umbp.sock > objects.bin
```

## What is in it

| Module | What it gives |
|---|---|
| `rules` | What a rule is, once: `FIELDS`, one record a rule field (default, kind, range or steps, whether it acts through a lower tier, whether a chain class has it, its text); `structural()`: why a set of values cannot be written |
| `state` | From the state JSON: tiers, pools and classes, the values in force, the counters as flat series, several stores as one; `facts()` and its typed form `Facts`, the description of a store that the catalogue, the proposals and the tuner are handed whole |
| `catalog` | `catalog(facts)`: metrics, one knob per rule field of every class and per watermark, weight shapes, limits, a validity check, proposals |
| `proposals` | `counted()`: two findings from counts alone; `dense()`: changes ranked by what a class's bytes earn |
| `writes` | The whole table to send for a few changed values; the watermark pairs to set, one step at a time |
| `autotune` | Record and compare profiles. `tune()` forwards to `optimize.tune()` |
| `optimize` | Use `tune()` to maximize estimated cache reads within an optional SSD write budget |
| `settings` | The rules and watermarks as one settings document over HTTP: `Store.get()`, `Store.post()`, `serve()` |

A new rule field is one more entry of `rules.FIELDS` (and, in `catalog`, how a change of it
behaves); a new `mori umbp` command is one more entry of `umbp_entry.COMMANDS`.

Names are the same everywhere: a rule field is `umbp.<pool>.<tag>.<field>`, a watermark is
`umbp.watermarks.<tier>.<high|low>`, a metric of a class is `umbp.<pool>.<tag>.<what>_per_s`.

## What a knob says

| Field | Meaning |
|---|---|
| `kind`, `baseline`, `lo`, `hi`, `log`, `choices` | type, default and range |
| `active(v, p)` | `""` when changing it changes behaviour now, else the reason (for example: the top tier is not evicting) |
| `effect(a, b, v)` | the share of the bytes put that a change from `a` to `b` touches |
| `settle_s(v)`, `revert_s(v)` | how long until the change shows, and until it is undone again |
| `confirm` | metrics that must move when it changes |

`v` is the values of one window by metric name, `p` the values in force.

Every knob's `active` first asks how much of the cache hits the store supplies, and reports "the
UMBP hit share is unknown" unless `v` has it. That value is not one of `cat.metrics`: the engines
know it, the store does not. Put it into `v` under `umbp_hit_share` (or the name given to
`catalog(facts, hit_share=...)`), as a share from 0 to 1; knobs act from `umbp.acts_from` (0.05)
on. A deployment whose rules matter whatever that share sets the fact `umbp.acts_from` to 0.

## The proposals

| Proposal | When | Needs from the state |
|---|---|---|
| `retain_s` on a class | its keys are next to never reused after idling that long, and the store is losing keys it is asked for again | `reuse_by_idle`, `admitted`, `lost` |
| `demote: false` on a class | the class has no puts of its own and its demoted keys are next to never read below | `demoted`, reads by tier, `lost` |
| by yield (`hints.density` given) | classes ranked by reuses per byte put and by reads per byte demoted | `reuse_by_idle`, `admitted_bytes`, `demoted_bytes`, reads by tier |

`lost`, the refusal counts, reads by tier and the watermarks are not in every build of the
store's state. On a store without them:

| Missing from the state | What changes |
|---|---|
| `lost`, reads by tier | the metrics that read them stay empty and the first two proposals stay silent. The ranking by yield still ranks by reuses per byte put (weight up, weight down, not stored); it makes no "never down" and no "promote on read" proposal, because a store that does not count reads by tier cannot show that a class is never read below. `promote` reports "which tier the class is read from is unknown" |
| refused puts and bytes | a class's share of the bytes put (a knob's `effect`) counts stored and declined bytes only; the refused share of a class and the limit on it (`umbp_no_refused`) are not declared |
| watermarks | the state shows a tier only once a key is on it, and `weight` reports "the eviction watermark of tier X is unknown". Give both to `state.facts()`: `tiers=("DRAM", "SSD")` and `start={"umbp.watermarks.DRAM.high": 0.95, "umbp.watermarks.DRAM.low": 0.9, ...}` from the policy file |

A negative `hints.density` uses its size as the share and also puts "the pool back to its
defaults" forward: each pool's own table default, as the state gives it, not the built-in one.
Protected classes (`umbp.dense_protect`) are neither ranked nor put back.

## A table from a profile: `autotune`

For a store that nobody tunes while it runs: record what it does under the table it has, work
out a better one from the record, write it, record again, compare.

```bash
mori umbp profile --out base.jsonl --for 3600 --every 30 --metrics-url http://127.0.0.1:9109/metrics
mori umbp tune --profile base.jsonl --protect umbp.state.1 > table.jsonl      # why, in sentences, on stderr
while read -r op; do echo "$op" | mori umbp apply > /dev/null; done < table.jsonl
mori umbp profile --out tuned.jsonl --for 3600 --every 30 --metrics-url http://127.0.0.1:9109/metrics
python3 -c "from mori.umbp_tuning import autotune as a; print(a.compare(a.load('base.jsonl'), a.load('tuned.jsonl')))"
```

Each line records a rule snapshot and, with `--metrics-url`, a metrics page.
Use `--protect` for classes that other keys depend on. Profile again after
each change. A standalone call prints no write when the current policy wins
or the evidence cannot establish a feasible policy. The reason goes to stderr.

The CLI takes the same accounting facts as Python through `--facts`, for example
`--facts '{"umbp.ssd_write_budget_tb_per_day":8,"umbp.ssd_write_spent_bytes":0}'`
for a profile starting at the beginning of the day. The old `--demand` and
price-of-space calculation have been retired.

## Choose pool rules under an SSD write budget

`optimize.tune()` recommends a set of pool rules for one store. It scores
each policy by **retained + recovered cache reads in MB/s**. If you set a
daily SSD write budget, only policies whose upper write estimate fits the
budget can win. Omit the budget to rank by reads alone.

Use one profile per store and SSD budget. The example below has a single
SSD. Each call evaluates the whole proposed change together.

![Four demotion policies under an 8 TB daily write budget. Stopping A's demotions retains 11.1 MB/s and recovers an estimated 3.5 MB/s, the highest total within budget.](../../../docs/assets/umbp-unified-optimizer.png)

### From counters to a score

1. **Build policies.** Keep chain, protected and young classes fixed. Preserve
   a route to the lower tier in each pool. For an eligible class try eviction
   weights, a shorter retention time, stopping demotion (alone or with a
   weight), or refusing new admissions. Combine changes across classes.
   In a multi-tier store a weight alone gets no predicted read gain or SSD
   savings. Replay can measure its impact. Varying only demotion for
   `state.20` and `state.30` gives four policies.
2. **Estimate retained reads.** Start with the change in `read_bytes` divided
   by the profile duration. Subtract the reads the rule would lose. Stopping
   A's demotions removes 4 MB/s of SSD hits from 15.1 MB/s, leaving 11.1 MB/s.
   The model uses `read_bytes_by_tier` for this cut and `reuse_by_idle` to
   estimate the effect of shorter retention. For older profiles without byte
   counters it flags an estimate based on access counts and mean key size.
3. **Estimate recovered reads.** Under eviction pressure, freeing space can
   let other keys stay longer. Estimate each tier's mean stay as bytes held
   divided by incoming bytes per second. In this 1,000-second example, DRAM
   and SSD hold 9.5 and 30 GB at 100 MB/s each. Total stay is 95 + 300 = 395 s.
   A holds 9 GB on SSD. Stopping its demotions extends the modeled stay to
   `95 + 300 / (1 - 9/30)`, about 524 s.
4. **Check the write budget.** The upper projection includes writes already
   made and the remaining time at the measured rate, subtracting only savings
   supported by the move counters. Shorter retention and admission cuts
   cannot guarantee savings on existing or retagged keys. For A, `100 GB + (100 - 30) MB/s × 85,400 s`
   gives 6.078 TB. An unknown projection or one that spans the budget cannot
   pass. The budget filters candidates and contributes no points to the score.

`lost_by_idle` counts dropped keys that the store later admits again. It
groups them by time from last use to reinsertion. The model uses chain
classes and credits buckets newly reached by the longer stay. It assumes
reinsertions in a bucket crossing the old stay occurred after that stay.
For a new stay inside a bucket, it estimates the fraction reached on a
logarithmic time scale. Without evidence of pressure it credits no recovery.

Here 350 reinsertions land in the (256, 512] s bucket. With A off the new
stay reaches the bucket's upper edge, so the estimate is
`350 × 10 MB / 1,000 s = 3.5 MB/s`. With B off the new stay reaches only
428.33 s. The model credits `ln(428.33/395) / ln(512/395) ≈ 31%`, or 1.09 MB/s.
These values predict bytes served from cache. Actual hits, serving speed and
physical SSD writes can differ.

| Demotion disabled | Retained MB/s | Recovered MB/s | Score MB/s | Upper TB/day | At 8 TB/day |
| --- | ---: | ---: | ---: | ---: | --- |
| Neither | 15.10 | 0.00 | 15.10 | 8.640 | Over budget |
| B | 13.10 | 1.09 | 14.19 | 7.786 | Pass |
| **A** | **11.10** | **3.50** | **14.60** | **6.078** | **Winner** |
| Both | 9.10 | 3.50 | 12.60 | 5.224 | Pass |

### Request a recommendation

```python
from mori.umbp_tuning import optimize

# This profile starts at the beginning of the accounting day.
result = optimize.tune(
    samples, protect=("umbp.state.1",), controls=("demote",),
    facts={
        "umbp.ssd_write_budget_tb_per_day": 8.0,
        "umbp.ssd_write_spent_bytes": 0,
    },
)
decision = result["why"]["decision"]
print(decision["outcome"], result["values"], decision["score"])
```

The example returns `{"umbp.state.20.demote": False}`. For a mid-day window,
provide the actual prior spend and `umbp.ssd_write_left_s` at its end.
If other writers share the SSD, include both their bytes written through
the last sample (`umbp.ssd_write_other_spent_bytes`) and their estimated
rate for the rest of the day (`umbp.ssd_write_other_bytes_per_s`).

Use at least two samples with increasing timestamps, unchanged pool rules
and no store restart. Incomplete evidence can prevent a recommendation.
The budget filters predictions. It cannot enforce a physical write cap.

By default the optimizer checks all combinations through 20,000 policies,
then uses a bounded beam search for larger spaces. Ties favor the current
policy, then fewer and milder changes. Check `decision["search"]` for coverage
and `decision["outcome"]` to distinguish keeping the current policy from
having insufficient evidence or finding no feasible change. The caller
decides whether to apply the recommendation.

## One settings document: `mori umbp settings`

A tool that tunes several components the same way needs none of the names above if each
component tells its settings in one shape. `mori umbp settings` serves a store's rules and
watermarks that way (`mori.umbp_tuning.settings`), over HTTP:

| | |
|---|---|
| `GET /settings` | every setting with its type, its range or its steps, `current_value` and `initial_value`; `revision` and `boot_id`; `advice`; the last `operations` |
| `POST /settings` | `{"values": {name: value}, "if_revision", "if_boot_id", "operation_id"}`: taken whole (`200`) or not at all (`400` invalid, `409` conflict, `401` / `403` no credential, `415` not JSON) |

```bash
UMBP_ADMIN_KEY=... mori umbp settings --address unix:/tmp/umbp.sock --port 9400 \
    --admin-key-env UMBP_ADMIN_KEY --metrics-url http://127.0.0.1:9092/metrics --tiers DRAM,SSD
curl -s http://127.0.0.1:9400/settings | python3 -m json.tool
```

- A name is the library's without `umbp.`: `state.32.admit`, `watermarks.DRAM.high`. The
  document's `component` is `umbp`, so a reader that names a setting `<component>.<name>` has
  the library's names again.
- Types, ranges and texts are `catalog()`'s knobs; `retain_s` is told as its steps. A chain
  pool's `admit` and `demote` are listed as fixed. A class is a setting once the store has seen
  a key of it, so the document grows while the store runs.
- A watermark's range is what one write may set now: the pair stays in order, and a drop is
  one `MARK_STEP` or as far as the value the store started with.
- Nothing is kept but the last 16 operations; every request reads the store. `initial_value`
  is the store's `table_at_start` and `at_start`, `revision` the sum of the versions the store
  counts, `boot_id` its `started_unix_s`. A change by another path (`mori umbp apply`, an
  engine) is in the next read, and a write held to an older `revision` is refused.
- `advice` contains up to `--top-k` complete alternatives (default 5) from
  `optimize.tune(...)["items"]`. Each set of changed fields appears once.
  The standalone result includes the option to keep the current table. Replay
  can still consider a lower-ranked change. GET never applies a policy.
  A new boot or revision requires fresh samples.
- For a rolling budget, pass `Store(..., facts=callback)` where `callback(samples)`
  returns the accounting facts for that window. The CLI settings server
  has no source of daily spend and defaults to ranking reads alone.
- With TRIM, use `umbp_settings` with `own_advice: false`, enable planner hints
  and verify which proposals were replayed. Check the whole policy and current
  budget before applying it. Splitting a policy can invalidate its estimate.
  Use `if_boot_id` and `if_revision`, then read back the settings.
- A write needs `Authorization: Bearer <key>`, the key in the environment variable
  `--admin-key-env` names. `--open-writes` checks none: for an address only a gateway that
  checks can reach. Reads are open.

What it does not do: it speaks for one store (the stores of a cluster are not written all or
none), and the check of `if_revision` and the write are two calls, so a writer on the store's
own socket can get between them: the store replaces a table without comparing versions.

## Limits it brings

- `umbp_no_refused.<pool>.<tag>`: the share of a class's puts that are refused for lack of room
  stays under a tolerance, counted only while the class may demote.
- `ssd_write_budget`: bytes written to the SSD device per second stay under
  `umbp.ssd_write_budget_tb_per_day`, where the caller gives one.

## Tests

`tests/python/umbp/test_umbp_optimize.py` checks the worked example and
compares decisions against exhaustive search on small inputs.

`tests/python/umbp/test_umbp_tuning.py` (the package), `tests/python/umbp/test_umbp_autotune.py`
(`autotune`), `tests/python/umbp/test_umbp_settings.py` (the settings document, over a stand-in
for the store) and `tests/python/umbp/test_umbp_entry.py` (the `mori umbp` command) need no
store and no native module.
