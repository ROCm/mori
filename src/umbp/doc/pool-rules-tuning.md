# Tuning pool rules: `mori.umbp_tuning`

UMBP stores one rule table per pool. This package uses recent cache activity to recommend
which data to admit, what to evict first, how long to retain idle keys and what to move to SSD.
The caller decides whether to apply a recommendation.

The CLI, Python API and HTTP service use one pipeline.

![Standalone tuning returns one recommendation. An external tuner can replay alternatives before applying one or keeping the current rules.](../../../docs/assets/umbp-tuning-flow.png)

It is pure Python and imports without the native module, so it works where the controller runs,
which need not be where the store runs. It talks to no store itself: the controller uses its own
client, or the `mori umbp` command.

## Use

```python
import json
from mori.umbp_tuning import catalog, state

st = json.loads(client.get_pool_rules_state())
cat = catalog.catalog(state.facts(st))            # one store's catalogue

for knob in cat.knobs:
    print(knob.name, knob.kind, knob.baseline, knob.lo, knob.hi, knob.choices)
```

The package no longer provides `Catalog.hints()` or the
`mori.umbp_tuning.proposals` module. To migrate, record a profile with
`mori umbp profile` and pass its raw samples to `optimize.tune()`. The optimizer
needs the original snapshots to validate the rules and counters.

```python
from mori.umbp_tuning import autotune, optimize

result = optimize.tune(autotune.load("base.jsonl"))
print(result["values"])  # recommended changes, empty if no write is advised
for item in result["items"]:
    print(item["values"], item["score"])  # complete alternatives for replay
```

The caller decides whether to apply `result["tables"]`. Pass `protect` to
exclude classes and `controls` to select which rule fields the optimizer
may change. The old density and loss thresholds have no equivalent.
For tier read counts and rule defaults, read the class counters and pool
tables directly. `state.facts()` no longer returns `umbp.counts_reads_by_tier`
or `umbp.rule_defaults`.

`writes.table_write` rejects a pool with conflicting rule tables in a joined snapshot.
It raises `ValueError` for a value of another pool than the one named, and for a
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
| `state` | Read tiers, pools, classes, current rules and counters from the state JSON. Use `facts()` to describe the store to the catalogue. |
| `catalog` | Inspect metrics, rule and watermark knobs, weight shapes, limits and validation with `catalog(facts)`. |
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

Setting `admit=False` declines new puts for that class. Existing keys stay
in the store, and other keys can still be retagged into the class. Its
eviction and demotion rules still apply to those keys. The optimizer
requires evidence that a class has been present for at least one mean
residency time before recommending a restriction. Standalone profiles count from
the first observed positive declaration. The settings sampler carries that time
across rolling windows and rule changes on the same boot while counters stay
continuous, restarting the rate window on each rule change.

## Missing counters and watermarks

| Missing from the state | What changes |
|---|---|
| `lost_by_idle` | The optimizer credits no recovered reads for a class without a reinsertion histogram. |
| reads by tier | The `promote` knob reports an unknown read tier when the caller supplies no per-tier rates. |
| refused puts and bytes | a class's share of the bytes put (a knob's `effect`) counts stored and declined bytes only; the refused share of a class and the limit on it (`umbp_no_refused`) are not declared |
| watermarks | the state shows a tier only once a key is on it, and `weight` reports "the eviction watermark of tier X is unknown". Give both to `state.facts()`: `tiers=("DRAM", "SSD")` and `start={"umbp.watermarks.DRAM.high": 0.95, "umbp.watermarks.DRAM.low": 0.9, ...}` from the policy file |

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

Use one profile per store and SSD budget. The optimizer models one or two tiers.
It withholds recommendations for three tiers because the counters cannot separate
intermediate moves. A file SSD manages its own eviction order, so the optimizer
skips weight changes on SSD-only stores. For pools listed in `--chain`, a missing
prefix can make later keys unusable. The optimizer requires admission and demotion
to be enabled for those classes and keeps their rules fixed.

The example below varies only demotion. The workflow diagram above also allows
retention changes, so the two examples have different winning policies.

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
logarithmic time scale. For a class with reinsertions and zero reads, it uses the
mean live key size when available and labels the estimate. Without evidence of
pressure it credits no recovery.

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
Other keys can occupy the freed space, and a demotion can duplicate a key
already on SSD. Measure device writes again after applying a policy.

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
| `POST /settings` | Submit `values` with optional `if_revision`, `if_boot_id` and `operation_id`. Responses include `200` confirmed, `400` invalid, `409` conflict, `401` / `403` access denied, `415` wrong content type and `500` unconfirmed. |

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
- A weight has `scale: "log"`: a step of it is a ratio. The settings of a class in `--protect`
  have a `caution`: a tool that searches by itself leaves the class unchanged. It does not
  change whether a setting is writable. `--protect`, here and in `mori umbp tune`, takes a
  class by the library's name (`umbp.state.1`) or the document's (`state.1`).
- Nothing is kept but the last 16 operations; every request reads the store. `initial_value`
  is the store's `table_at_start` and `at_start`, `revision` the sum of the versions the store
  counts, `boot_id` its `started_unix_s`. A change by another path (`mori umbp apply`, an
  engine) is in the next read, and a write held to an older `revision` is refused.
- `advice` contains up to `--top-k` complete alternatives (default 5) from
  `optimize.tune(...)["items"]`. The shortlist takes the best change for
  each distinct combination of actions, then fills spare slots with other
  classes and numeric variants. It lists the chosen alternatives in score order.
  Multi-tier eviction weights have equal read estimates. For replay, try the
  largest weight whose estimated top-tier lifetime still covers the last
  observed reuse bucket. For example, with 95 seconds of turnover and reuse
  through 16 seconds, weight 4 leaves about 24 seconds and weight 8 leaves 12.
  The standalone result includes the option to keep the current table. Replay
  can still consider a lower-ranked change. GET never applies a policy.
  A new boot or revision requires fresh samples.
- Set `--window` longer than `--every` to allow for sampling overhead. Advice
  requires at least two samples in the window and expires if sampling stops.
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

The service validates all values before writing. Each pool table or watermark pair
is updated atomically. A request spanning several updates uses best-effort rollback.
Even a successful rollback can advance the revision or leave keys evicted.
After a `500`, read the settings again before retrying. Use one writer per store
because another client can change the rules between the revision check and the write.

## Limits it brings

- `umbp_no_refused.<pool>.<tag>`: the share of a class's puts that are refused for lack of room
  stays under a tolerance, counted only while the class may demote.
- The catalog's `ssd_write_budget` compares measured SSD bytes per second with
  `umbp.ssd_write_budget_tb_per_day × 10¹² / 86400`. The optimizer separately
  projects total bytes for the day using prior spend and time remaining.

## Tests

`tests/python/umbp/test_umbp_optimize.py` checks the worked example and
compares decisions against exhaustive search on small inputs.

`tests/python/umbp/test_umbp_tuning.py` (the package), `tests/python/umbp/test_umbp_autotune.py`
(`autotune`), `tests/python/umbp/test_umbp_settings.py` (the settings document, over a stand-in
for the store) and `tests/python/umbp/test_umbp_entry.py` (the `mori umbp` command) need no
store and no native module.
