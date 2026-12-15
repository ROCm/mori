# Tuning pool rules: `mori.umbp_tuning`

Pool rules (`pool-rules.md`) give a store one table per pool, replaceable while it runs. This
package holds what a tuner needs to know to replace those tables well: what can be changed, what
to watch, and what the store's own counters suggest. It decides nothing by itself and runs no
loop; a controller calls it.

```text
UMBP store --state JSON--> state --facts--> catalog --knobs, metrics, limits, proposals--> your controller
your controller --changed values--> writes --one pool's table / a watermark pair--> mori umbp apply --> UMBP store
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
| `rules` | A rule's fields with defaults and ranges; `structural()`: why a set of values cannot be written |
| `state` | From the state JSON: tiers, pools and classes, the values in force, the counters as flat series, several stores as one |
| `catalog` | `catalog(facts)`: metrics, one knob per rule field of every class and per watermark, weight shapes, limits, a validity check, proposals |
| `proposals` | `counted()`: two findings from counts alone; `dense()`: changes ranked by what a class's bytes earn |
| `writes` | The whole table to send for a few changed values; the watermark pairs to set, one step at a time |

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

## Limits it brings

- `umbp_no_refused.<pool>.<tag>`: the share of a class's puts that are refused for lack of room
  stays under a tolerance, counted only while the class may demote.
- `ssd_write_budget`: bytes written to the SSD device per second stay under
  `umbp.ssd_write_budget_tb_per_day`, where the caller gives one.

## Tests

`tests/python/umbp/test_umbp_tuning.py` (the package) and `tests/python/umbp/test_umbp_entry.py`
(the `mori umbp` command) need no store and no native module.
