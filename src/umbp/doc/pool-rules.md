# Pool rules: per-pool management policy

UMBP is a byte store. It does not know what a key holds. Pool rules let the
caller say which keys belong together and how each group should be managed,
without telling UMBP what the bytes mean:

- A **pool** is a name the caller chooses for a group of keys, for example one
  per component it stores.
- A **tag** is a number the caller attaches to each key inside a pool. It is an
  opaque class label; UMBP only uses it to look up a rule.
- The pool and tag are given **on the put** that stores the key.
- Each pool has a **table** with one **rule** per tag. A rule answers the four
  management decisions for objects of that class.

| Decision | Rule field | Meaning | Default |
|---|---|---|---|
| put | `admit` | store the object, or decline the put | `true` |
| evict | `weight` | the object with the largest *idle time × weight* leaves first; above 1 ages faster, below 1 slower | `1` |
| move | `demote` | on leaving a tier, write it to the next tier (`true`) or drop it (`false`); `false` also keeps a put off the next tier when its own is full | `true` |
| move | `retain_s` | idle seconds after which it is dropped rather than written to the next tier; `0` = no limit | `0` |
| get | `promote` | on a read from a lower tier: `"tier"` follows the tier's `promote_trigger`, `"never"` stays, `"on_read"` moves up | `"tier"` |

A key that is put without a class is managed exactly as before. A store that
never uses pool rules pays one atomic load per operation.

A table is plain data. It can be loaded at start-up and replaced at any time
while the store runs. Replacing a table does not touch stored bytes; the next
decision uses the new table.

## Using it

The puts take the class, and three calls manage it, on `IUMBPClient` (C++) and
`mori.umbp.UMBPClient` (Python). They work the same in-process and through
`umbp_standalone_server`. With a master, `SetPoolRules` and
`GetPoolRulesState` act on the whole cluster: see [In a cluster](#in-a-cluster).

| C++ | Python | Purpose |
|---|---|---|
| `Put` / `BatchPut` / `BatchPutWithDepth` / `BatchPutRanges` `(..., KeyClasses{pool, tags})` | `put_from_ptr(..., pool=, tag=)`, `batch_put_*(..., pool=, tags=)` | store keys with their pool and tag |
| `SetPoolRules(pool, table_json, &error)` | `set_pool_rules(pool, table_json)` | replace a pool's table at run time |
| `GetPoolRulesState()` | `get_pool_rules_state()` | tables and per-class counters, as JSON |
| `BatchSetKeyClass(pool, keys, tags)` | `batch_set_key_class(pool, keys, tags)` | change the class of keys already stored with one |
| `ListPoolObjects(cursor, epoch, max, slice_us, gap_us, &page)` | `list_pool_objects(...)` | the stored objects, a slice at a time |

### 1. Put keys with their class

Every put has a form that takes the class: a pool and `tags`, one tag per
key or a single tag for all keys of the call. The put without it, or with an
empty pool, stores the keys without a class.

```python
import json
from mori.umbp import UMBPClient, UMBPConfig

client = UMBPClient(UMBPConfig())

KV, STATE = "kv", "state"
BLOCK, WINDOW = 1, 2                         # tags: any numbers the caller likes

client.batch_put_from_ptr(kv_keys, kv_ptrs, kv_sizes, pool=KV, tags=[0])      # one tag for all
client.batch_put_from_ptr(state_keys, state_ptrs, state_sizes,
                          pool=STATE, tags=state_tags)                        # one tag per key
client.batch_put_from_ptr(other_keys, other_ptrs, other_sizes)                # no class
```

```cpp
client->BatchPut(keys, srcs, sizes, KeyClasses{"state", tags});
```

- A put that the rule declines returns `False` for that key, like any put that
  did not store. A retry carries the class again and is declined again.
- Tags that are neither one per key nor a single tag fail the whole call.
  From Python, a batch put that names a pool and no tags uses tag 0 for every
  key, as the single put does.
- A key that is already stored keeps the class it has: a second put of it
  changes nothing, as without rules.
- When a master routes the put to another node, the class goes with it and
  that node's table for the pool applies.
- UMBP keeps nothing for a key that is not stored. A class costs memory only
  while its key is stored.

To change the class of stored keys as their role changes, call
`BatchSetKeyClass`. The keys keep their recency. It returns the number of
keys now in the class: a key that is not stored, or that was stored without a
class, is skipped.

`BatchSetKeyClass` takes a fourth argument, `labels`: one 64-bit number per
key, or none. A label is the caller's own name for the object, for example a
hash of what it holds. UMBP keeps it with the key and never reads it; the
listing of section 6 gives it back. A call without labels leaves the labels
the keys have. A put takes the labels of its keys too (`labels` of the batch
puts, `label` of `put_from_ptr`). Either way the labels are one per key or
they are ignored whole: a list of another length labels nothing.

### 2. Write a table

```json
{
  "policy": "hand-tuned",
  "default": {"admit": true, "weight": 1, "demote": true, "retain_s": 0, "promote": "tier"},
  "rules": {
    "2": {"weight": 8, "demote": false},
    "9": {"admit": false}
  }
}
```

- `policy` is free text naming who or what produced the table. It is reported
  back in the state.
- `default` is the rule for tags without an entry in `rules`.
- Every field is optional. A rule inherits the fields it omits from `default`.
- Unknown fields, a weight that is not above 0 and a `rules` key that is not a
  number are errors; the table is rejected whole and the one in force stays.
  A tag is written in plain decimal (`"5"`, not `"05"`, `"+5"` or `" 5"`), so
  that two keys of `rules` cannot name the same tag.

This example reads: tag 2 ages eight times as fast as unclassified data and is
dropped instead of being written to the next tier; tag 9 is not stored at all;
every other tag behaves as it did without rules.

### 3. Load tables at start-up

Set `UMBP_POOL_RULES` to a file with one table per pool:

```json
{"pools": {
  "kv":    {},
  "state": {"policy": "hand-tuned", "rules": {"2": {"weight": 8, "demote": false}}}
}}
```

The process that owns the storage reads it: `umbp_standalone_server` in
standalone mode, the engine process when UMBP is embedded. A file that cannot
be read or parsed stops the start with the reason in the log; the file is taken
whole or not at all. In a cluster each node reads its own file, and a table
the cluster has for a pool replaces the file's.

### 4. Replace a table while the store runs

```python
client.set_pool_rules("state", json.dumps({
    "policy": "tuned-2026-11-19",
    "rules": {"2": {"admit": False}},
}))
```

Python raises `ValueError` with the reason when the table is rejected; C++
returns `false` and fills `*error`. Each accepted table gets a `version`
above the pool's last: the pool's next number on one node, the master's number
for the write in a cluster.

Any program that can reach the store can do this: an operator's script, a
controller that computes tables from the counters below, or the engine itself.

### 5. Read the state

`get_pool_rules_state()` returns one JSON document:

```json
{
  "idle_bucket_upper_s": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
  "pools": {
    "state": {
      "table": {
        "policy": "hand-tuned", "version": 1,
        "default": {"admit": true, "weight": 1, "demote": true, "retain_s": 0, "promote": "tier"},
        "rules": {"2": {"admit": true, "weight": 8, "demote": false, "retain_s": 0, "promote": "tier"}}
      },
      "classes": {
        "2": {
          "declared": 5120, "admitted": 5120, "admitted_bytes": 1546188226560,
          "declined": 0, "declined_bytes": 0,
          "reads": 498, "touches": 0,
          "reuse_by_idle": [0, 0, 0, 3, 12, 80, 201, 150, 40, 10, 2, 0, 0, 0],
          "demoted": 0, "demoted_bytes": 0, "promoted": 0, "promoted_bytes": 0,
          "dropped": 4410, "dropped_bytes": 1331439206400, "dropped_unread": 3982,
          "mean_residency_s": 96.4,
          "live": {"DRAM": {"keys": 710, "bytes": 214748364800}}
        }
      }
    }
  }
}
```

| Field | Meaning |
|---|---|
| `declared` | puts that named this class, stored or not, and keys re-tagged into it |
| `admitted`, `admitted_bytes` | puts stored |
| `declined`, `declined_bytes` | puts refused by `admit: false` |
| `refused`, `refused_bytes` | admitted puts that failed, for example because no medium had room |
| `reads`, `touches` | reads served and `BatchTouch` hints received |
| `reads_by_tier` | reads by the tier that served them; a read that promoted the key counts for the tier it came from |
| `read_bytes`, `read_bytes_by_tier` | bytes those reads took back, in all and by the same tier; value bytes (a ranged read counts its range), not whole pages |
| `reuse_by_idle` | reads and touches by how long the key had been idle; bucket *i* ends at `idle_bucket_upper_s[i]`, the last bucket is open |
| `demoted*`, `promoted*` | moves to a lower / higher tier |
| `dropped`, `dropped_bytes` | keys that left the store |
| `dropped_unread` | of those, keys never read while stored |
| `lost` | puts of a key that had been dropped (the last 262144 dropped keys are remembered) |
| `lost_by_idle` | those puts by how long the key had been idle since its last use, same buckets as `reuse_by_idle` |
| `mean_residency_s` | mean time from put to leaving the store |
| `live` | keys and bytes held now, per tier |

`started_unix_s`, at the top level, is when the counters started from zero,
and `now_unix_s` is when this document was made, on the same clock: a reader
takes rates over the difference of two `now_unix_s`, and sees a restart as a
changed `started_unix_s`.

`eviction_watermarks`, at the top level, is the pair in force for each
backend that evicts locally: `{"dram": {"tier": "DRAM", "high": 0.95, "low": 0.9}}`.
`SetEvictionWatermarks(tier, high, low, &error)` (Python
`set_eviction_watermarks(tier, high, low)`) replaces, while the store runs, the
pair of every backend of one medium (`"HBM"`, `"DRAM"` or `"SSD"`), or of the
one backend `"backend:<name>"`, named as `eviction_watermarks` lists it. A tier
that offloads by watermark follows it. One call is one commit: every pair it
names changes, or it is refused with the reason and none does. A tier that
offloads by watermark has one pair for all its members, so a call that names
only some of them is refused. The next eviction pass uses the pair, so a
lowered pair evicts down to the new low at once: lower it in small steps.
A restart returns to the configured pair.

Bytes are counted as the medium charges them (whole pages), so they add up
with the tier's capacity figures.

These numbers are what a policy needs in order to choose a table. For
example: a class with `dropped_unread` close to `dropped` is a candidate for
`admit: false`; a class whose `reuse_by_idle` mass sits in the first buckets
can take a high `weight`; a class that is rarely read after it has been
demoted can take `demote: false` to spare the lower tier's writes.

### 6. List the stored objects

`list_pool_objects()` gives what the state document has only as totals: one
record per stored object of a class, with its label, class, tier, size, the
time since its last use and since its put, and its read count. No key and no
content leave the store.

```python
import struct

records, page = b"", {"cursor": 0, "epoch": 0, "done": False}
while not page["done"]:
    page = client.list_pool_objects(cursor=page["cursor"], epoch=page["epoch"])
    if page is None:               # a store without the listing, or without pool rules
        raise RuntimeError("this store lists no objects")
    if page["restarted"]:          # the key table was rebuilt: start over
        records = b""
    records += page["records"]
for label, size, tag, idle_ms, age_ms, reads, pool, tier in struct.iter_unpack("<QQIIIHBB", records):
    ...                            # page["pools"][pool] is the pool's name (pool < 255); tier 2 = DRAM, 3 = SSD
```

The listing never holds the pool's lock for the whole table. It walks the
pool's key table bucket by bucket, passing over keys stored without a class,
and holds the lock for one slice at a time: `slice_us` microseconds (default
20, at most 1000) and at most 1024 objects, with nothing allocated while it
is held. Through the
standalone server one call takes as many slices as `max_objects` needs and
sleeps `gap_us` between two; a client in the store's own process takes one
slice a call. `max_objects` is 16384 by default in Python; 0 asks for the store's own default
step. A record names its pool in one byte: objects of a pool past the 255th are listed as pool
255, which `page["pools"]` does not name. A put or a get therefore waits for one slice at most, however
many objects there are.

What is listed is not one instant: an object stored or dropped while the
listing runs may or may not be in it. Each record is true of the moment its
slice was taken. When the key table grows past its buckets during a listing
the walk starts over and the reply says `restarted`.

Keys that were never given a class are not listed.

## In a cluster

With a master, a pool's table is the cluster's and the state is the nodes'
summed. The calls are the same two, made through any node.

```
          SetPoolRules(pool, table)                  GetPoolRulesState()
  tuner ─▶ any node ───────────────▶  master  ◀─────────────── any node ◀─ tuner
                                       │   ▲
        the tables and their           │   │   the generation it runs
        generation, to a node          │   │   and its state document,
        that is behind                 ▼   │   on every heartbeat
                                 node  node  node
                     each applies the tables to its own keys
                     and evicts by its own order, as without a master
```

| | Without a master | With a master |
|---|---|---|
| `SetPoolRules` | this node's table | the cluster's table: the node asked runs it when the call returns, the others after their next heartbeat (5 s by default) |
| `GetPoolRulesState` | this node's state | one document of the same layout, counts summed over the nodes |
| A node that joins | starts with `UMBP_POOL_RULES`, or with no table | has the cluster's tables before it stores its first key |
| A table's `version` | counts the tables the pool was given | the master's number for the write, the same on every node |
| The four decisions | on the node | on the node: the master is asked about no put, read or eviction |

The master keeps two things: the tables, under a **generation** that grows
with every write, and the last state document of each node. It keeps no key.
A node keeps the generation it runs.

**The cluster's state document** has the layout of section 5, so a program
that reads one store reads a cluster unchanged. What differs:

| Field | In the cluster's document |
|---|---|
| `pools.<pool>.classes` | every count is the sum over the nodes; `mean_residency_s` is the mean over all their dropped keys |
| `pools.<pool>.table` | the cluster's table. For a pool the cluster has no table for: the first node's, with `"split": true` where another node's says something else |
| `now_unix_s` | of the oldest node document in the sum |
| `started_unix_s` | the last moment the sum lost history: a node's counters began, or a node that had reported left. A reader sees either as a restart |
| `eviction_watermarks` | every node's, as `"<node>:<backend>"` |
| `generation` | of the cluster's tables |
| `nodes.<node>` | `generation`: the tables that node last said it runs; `started_unix_s`, `now_unix_s`, `age_s`: of its state document |

How fresh it is: a node sends its state with its heartbeat, at most once a
second (a heartbeat comes every 5 s on an idle node and sooner on one that
stores keys). The node a read goes through is counted as of the read.

What holds across failures and versions:

- **The newest write wins, pool by pool.** A table's version is the time of
  its write in milliseconds, raised to stay above the one before it, so a
  write is newer than every earlier one without the master storing anything.
- **A master that restarts learns the tables from its nodes**, as it learns
  their keys. It asks each node that runs tables it did not give out, before
  it gives that node any. For each pool it keeps the table with the highest
  version, and a table written at the new master itself counts as newer than
  all of them. A table is only ever replaced, never taken away: the tables of
  a cluster only gain pools. The nodes run the tables they have meanwhile.
- **A start-up file is the node's own.** A table from `UMBP_POOL_RULES` stays
  in force on its node until the cluster has a table for that pool; pools the
  cluster has no table for stay each node's.
- **A table a node cannot take** (a node of another version) leaves that node
  on the tables it has, with the reason in its log; `nodes.<node>.generation`
  shows it behind.
- **A master without pool rules** (an older one) leaves every node with its
  own tables and its own state, as without a master. When the master does not
  answer, `SetPoolRules` fails with the reason and `GetPoolRulesState` returns
  nothing: a node's own state is not passed off as the cluster's.

## How the classes are kept

The pool has one table of its stored keys, under one lock. An entry says which
medium holds the key. For a key whose put named a class, the entry also
carries the key's class record: pool, tag, label, size, the times of its put
and of its last use, and its read count. The rules have no table of keys and
no lock of their own: they work on the pool's entries, under the pool's lock,
which a put, a read, a move or a drop already holds when it tells the rules.

- A key's medium is written in one place, so the class record cannot say a
  key is on one medium while the pool reads it from another. When the pool
  starts reading a key from another of its copies (a prefetched copy the
  budget dropped, a copy left behind by a promotion), the record goes with
  it: the class's live counts and its eviction order are those of the medium
  the key is read from.
- Each class keeps its keys in the order of their last use, one order per
  medium, for weighted eviction. An order holds no copy of a key; it points at
  the pool's entry.
- The calls that walk many keys hold the lock in bounded pieces: the listing
  for one slice (section 6), a weighted eviction pass for the keys of one
  window, and the sort of what it collected runs after the lock is released.

## How the decisions are applied

- **Put.** `PeerPool::BatchAllocate` takes the class from the put request. If
  its rule has `admit: false`, nothing is allocated and the put reports
  failure. Otherwise the class is kept with the slot and recorded for the key
  when the slot commits.
- **Evict.** When a tier is over its high watermark, local eviction takes the
  medium's coldest keys and reorders them by idle time × weight. Keys of
  classes with a weight above 1 are also taken from deeper than the medium's
  coldest window, so a young key of a fast-ageing class can leave before an
  older unclassified one.
- **Move.** When a key leaves a tier that has a lower tier, it is written there
  unless its rule has `demote: false` or it has been idle for `retain_s` or
  longer; then it is dropped. Watermark-triggered offload skips such keys too.
  A class with `demote: false` is not placed on a lower tier at put time
  either: when its entry tier has no room the put fails for lack of space
  instead of overflowing to the next tier.
- **Get.** A read from a lower tier follows the key's `promote` rule; `"tier"`
  keeps the tier's own `promote_trigger`.

## Limits in this version

- **Without a master, everything is per node.** A class is recorded on the
  node that stores the key, and that node's tables decide.
- **With a master, these are still per node.** `BatchSetKeyClass` re-tags the
  keys stored on the node that receives the call, `ListPoolObjects` lists that
  node's objects and `SetEvictionWatermarks` sets that node's watermarks.
  `lost` counts a key put again on the node that dropped it, not on another.
  `UMBP_POOL_RULES` is read by each node, not by the master. There is one
  table for the cluster, not one per group of nodes.
- **A re-cached copy has no class.** A node that keeps a copy of a key it read
  from another node stores that copy without a class: a read does not carry
  the class. On that node the copy ages at weight 1, follows the tier's own
  move and promote settings, and is in no class's counters.
- **Outside orders ignore weights.** The master's own ranking
  (`UMBP_EVICTION_MODE=master`, `master_ranked`) does not use weights: a
  medium whose candidates come from the master is evicted in the master's
  order. The same holds for candidates
  named by a caller's local eviction hooks (`SetLocalEvictionHooks`): they
  are evicted first, in the caller's order.
- **Paged media only for weights.** Weights apply on DRAM and HBM. The file
  SSD tier frees whole segments in its own order and ignores them; `admit`,
  `demote`, `retain_s` and `promote` apply everywhere.
- **Memory.** Each stored key with a class costs about 130 bytes: its
  record (64 bytes) and its place in the class's order. The key string is
  kept once, in the pool's own table. Keys without a class cost nothing. The
  records are kept in blocks that are reused and not given back while the
  pool runs.
- **Not persistent.** Classes and counters are in memory. After a restart,
  keys recovered from SSD have no class; tables come back from
  `UMBP_POOL_RULES`.
- **Counters do not decay.** They are totals since start; a consumer that
  wants rates takes differences between two reads.
