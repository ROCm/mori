# PoolReplay: the pool's own code as a replay model

`PoolReplay` plays recorded traffic (puts, reads, time) against a tier layout
and a pool-rules table, and answers what a UMBP node would have kept, moved and
dropped. It is not a second model of UMBP: it is the code a server runs, a
`PeerPool` with its `PoolRules` over a DRAM/HBM `PageBackend` and the
segment-log `SsdBackend`, built the way the simulator (`UMBP_SIM_ENABLE`)
builds them, with three things taken away:

| Taken away | Instead |
|---|---|
| payload | keys and sizes only; a copy between tiers is done at once, SSD I/O takes no time |
| the real clock | one clock the caller moves (`set_time`), read by the pool, the rules and every backend |
| threads | eviction, queued tier moves and the backends' reapers run when the caller calls `settle()` |

So a change to placement, eviction order, pool rules, SSD segments or their
counters is in the replay as soon as it is in UMBP. It costs a few microseconds
of CPU per key operation and holds no file, socket or thread: one process can
hold several, and a fork gives each child its own copy to play on.

## What it is not

- No duration is modelled. Transfers, device I/O and the lag of the background
  threads are zero: after `settle()` every tier is below its high watermark.
  A real server evicts while puts arrive; here a put never evicts, so a batch
  that does not fit the room the last `settle()` left overflows to the next
  tier or is not stored (`0`). Call `settle()` after each turn's puts.
- One node. No master, no routing, no remote readers, no L1 pool.
- A `read` is a local read and a `put` a local put: no remote reader's lease,
  no lookup lease, no write left half done.
- Not thread-safe: use an instance from one thread.

## Python

```python
import json
from mori.umbp import PoolReplay

r = PoolReplay(
    tiers=[  # hottest first; a tier offloads to the next when it evicts
        {"name": "dram", "medium": "dram", "bytes": 64 << 30, "high": 0.95, "low": 0.90},
        {"name": "ssd", "medium": "ssd", "bytes": 512 << 30, "high": 0.95, "low": 0.90},
    ],
    page_size=65536,
    ssd_segment_bytes=0,  # 0: UMBP's default (4 GiB, or an eighth of a small tier)
)
r.set_rules("kv", json.dumps({"rules": {"2": {"retain_s": 600}}}))  # doc/pool-rules.md

r.set_time(12.5)                    # seconds since the replay began; never goes back
found = r.read(keys)                # per key: tier index (0 = hottest), -1 = not stored
missing = [k for k, tier in zip(keys, found) if tier < 0]
stored = r.put(missing, 262144, pool="kv", tags=2)  # per key: 1, 0, 2 or 3 (below)
r.settle()                          # the background work, until nothing more moves
counters = json.loads(r.state())["pools"]["kv"]["classes"]["2"]
```

| Call | Result |
|---|---|
| `set_time(seconds)`, `now()` | the replay's clock; an earlier value is ignored. Moving it runs the backends' reapers |
| `put(keys, sizes, pool="", tags=0, labels=None, tier=None)` | per key `1` stored, `0` not stored, `2` declined by its class's rule, `3` already there. `sizes`, `tags`: one int or a list. `tier="ssd"` places the keys from that tier on (to seat a store from a listing) |
| `read(keys)` | per key the tier that served it, `-1` if not stored; counted for the class, made most recent. A class with `promote: on_read` is copied up first: the answer is the upper tier, `reads_by_tier` counts the one it was on |
| `where(keys)`, `exists_prefix(keys)` | the same, and the number of leading keys stored; neither changes anything |
| `retag(pool, keys, tags, labels=None)` | what `batch_set_key_class` does |
| `remove(keys)` | drops the keys from every tier |
| `set_rules(pool, json_text)`, `set_watermarks(tier_name, high, low)` | `ValueError` with UMBP's reason when rejected |
| `state()` | the JSON of `get_pool_rules_state()`: `pools` (tables, per-class counters, live keys and bytes by tier), `eviction_watermarks`, `now_unix_s`, `started_unix_s`, `idle_bucket_upper_s` |
| `settle()` | runs reapers, eviction and queued moves; returns the evictions and moves done |
| `usage()` | per tier `name`, `capacity_bytes`, `used_bytes` |

The clock starts a day after the Unix epoch (`started_unix_s` is 86400): zero
means "never" in several places of the pool. Two instances played alike give
the same `state()` once its JSON is parsed; the order of keys in the text is
not kept.

## C++

`mori::umbp::PoolReplay` in `umbp/sim/pool_replay.h` has the same calls
(`SetTime`, `Put`, `Read`, `Where`, ..., `Settle`) and throws
`std::invalid_argument` where Python raises `ValueError`. Underneath are two
seams that production code leaves at their defaults: `PoolRuntime {clock,
own_threads}` (`umbp/common/pool_clock.h`), a constructor argument of
`PeerPool`, `PageBackend` and `SsdBackend`, and `PeerPool::RunBackgroundWork()`.
