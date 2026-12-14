# Tuning pool rules: `mori.umbp_tuning`

Pool rules (`pool-rules.md`) give a store one table per pool, replaceable while it runs. This
package holds what a tuner needs to know to replace those tables well: what can be changed, what
to watch, and what the store's own counters suggest. It decides nothing by itself and runs no
loop; a controller calls it.

```mermaid
flowchart LR
    S[UMBP store] -- state JSON --> ST[state]
    ST -- facts --> C[catalog]
    C -- knobs, metrics, limits --> T[your controller]
    C -- proposals --> T
    T -- changed values --> W[writes]
    W -- table / watermark pair --> CTL[ctl]
    CTL --> S
```

It is pure Python and imports without the native module, so it works where the controller runs,
which need not be where the store runs. Only `ctl` talks to a store.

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
    table = writes.table_write(st, "state", proposal["values"], policy="my-tuner")
    if table is not None and not cat.validate({**in_force, **proposal["values"]}):
        client.set_pool_rules("state", json.dumps(table))
        break
```

From a shell, where `mori.umbp` imports:

```bash
python -m mori.umbp_tuning.ctl state --address unix:/tmp/umbp.sock
echo '{"pool": "state", "table": {"rules": {"2": {"retain_s": 128}}}}' | \
  python -m mori.umbp_tuning.ctl apply --address unix:/tmp/umbp.sock
```

## What is in it

| Module | What it gives |
|---|---|
| `rules` | A rule's fields with defaults and ranges; `structural()`: why a set of values cannot be written |
| `state` | From the state JSON: tiers, pools and classes, the values in force, the counters as flat series, several stores as one |
| `catalog` | `catalog(facts)`: metrics, one knob per rule field of every class and per watermark, weight shapes, limits, a validity check, proposals |
| `proposals` | `counted()`: two findings from counts alone; `dense()`: changes ranked by what a class's bytes earn |
| `writes` | The whole table to send for a few changed values; the watermark pairs to set, one step at a time |
| `ctl` | `state`, `apply` and `objects` from the command line |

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

## The proposals

| Proposal | When | Needs from the state |
|---|---|---|
| `retain_s` on a class | its keys are next to never reused after idling that long, and the store is losing keys it is asked for again | `reuse_by_idle`, `admitted`, `lost` |
| `demote: false` on a class | the class has no puts of its own and its demoted keys are next to never read below | `demoted`, reads by tier, `lost` |
| by yield (`hints.density` given) | classes ranked by reuses per byte put and by reads per byte demoted | `reuse_by_idle`, `admitted_bytes`, `demoted_bytes`, reads by tier |

`lost`, the refusal counts and reads by tier are not in every build of the store. Without them
the metrics that read them stay empty, the first two proposals stay silent and the ranking by
yield works from the counters that are there.

## Limits it brings

- `umbp_no_refused.<pool>.<tag>`: the share of a class's puts that are refused for lack of room
  stays under a tolerance, counted only while the class may demote.
- `ssd_write_budget`: bytes written to the SSD device per second stay under
  `umbp.ssd_write_budget_tb_per_day`, where the caller gives one.

## Tests

`tests/python/umbp/test_umbp_tuning.py`: 15 tests, no store and no native module needed.
