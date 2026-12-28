# Decode ownership of shared L1 prefixes

In disaggregated serving, prefill and decode can hold the same complete
prompt blocks in HBM. With ownership enabled, the two peers agree which side
will write these blocks to their shared Store. The existing transfer delivers
the bytes. The ownership exchange carries only metadata.

This feature is experimental and disabled by default. It requires matching
L1 servers and a serving engine that reports both ends of the transfer.
Rebuild the server, native clients and Python extension together.

## When writeback moves

1. Prefill publishes a notice identifying the ordered full prompt blocks.
   Until a claim succeeds, prefill keeps its normal last-copy duty. A short
   grace period can defer publication writes. Foreground eviction can still
   write the data during that period.
2. Decode reports a successful receive. Its worker waits for all local
   parts to commit, checks its outstanding write obligations, pins the slots
   and sends a claim to the prefill peer outside the manager lock.
3. Prefill validates the transfer ID, group, generation, named layout,
   ordered keys, slot versions and commits of every part. It accepts the
   whole prefix or leaves it unchanged. A matching retry can reuse a receipt.
4. After acceptance, prefill keeps readable secondary copies that the engine
   can reclaim. Decode tracks writeback responsibility once per key across
   its local pools. It can write cold blocks ahead under pressure or write
   at last-copy eviction. A new prefill hold or republication can restore
   prefill responsibility.

Missing notices, a rejected claim or an incomplete prefix leave prefill
responsible. If the reply is lost, decode takes responsibility conservatively.
Duplicate writes remain possible. A refused eviction write can lose a cache
entry and require recomputation. Unknown data-transfer completion keeps the
affected source pinned and quarantined. This is a cache policy without
durability or a global ownership directory.

## Server setup

Start with two working [multipart FABRIC pools](multipart-fabric-dram.md)
using a common Store master. Each server needs one reciprocal L1 peer,
compatible named layouts, the same content namespace and a working Store.
Set the following overrides on **both** servers.

```sh
export UMBP_L1_MEMORY_KIND=hip_fabric
export UMBP_L1_PEER_SOURCE=1
export UMBP_L1_DRAM_STORE=1
export UMBP_L1_DRAM_WRITE_AT_EVICTION=1
export UMBP_L1_DRAM_LOAD_REMOVE=0
export UMBP_L1_PEER_LAST_COPY=0
```

On prefill, for example, use publication writes with a grace period.

```sh
export UMBP_L1_OWNERSHIP=prefill
export UMBP_L1_DRAM_WRITE=publish
```

On decode, use ahead writes with a positive target. The example sets a
20% high watermark and leaves the 10% low watermark at its default.

```sh
export UMBP_L1_OWNERSHIP=decode
export UMBP_L1_DRAM_WRITE=ahead
export UMBP_L1_DRAM_AHEAD=0.20
```

Ownership disables peer last-copy inference. Adaptive Store publication,
load-and-remove, independent backing stores and disabled eviction writes
are incompatible. Check the startup messages on both servers. Invalid
settings can disable ownership while serving continues. A requested
decode write guard remains active on fallback.

Enabling decode mode changes how unclaimed keys are handled. Decode can
serve those copies but has no obligation to write them to Store. Only
enable the roles with a working engine integration. To roll back, drain
both peers and restart with the original Store configuration and ownership
unset on both servers and clients.

## Engine contract

Check that `mori_umbp_l1.OWNERSHIP_NOTICE_VERSION == 1`. Existing callers
can keep using the five-argument `L1Client.apply` call. A participating
engine adds a list of handoffs to the same batch as the slot operations.

```python
handoffs = [(is_decode, transfer_id, ordered_full_block_keys)]
client.apply(pool_id, kinds, slots, keys, stamp, handoffs)
```

Use the same unique producer transfer ID on both sides, up to 256 bytes.
Set `is_decode` to false on prefill and true on decode. Include the cached
head of the prompt, skip partial blocks and generated tokens, and encode
keys identically on both peers. Each notice covers 1 to 16,384 distinct
blocks with nonempty keys of at most 64 bytes. Cached prefixes can use
empty operation lists. Commit each device part through the corresponding
stamp after its writes complete.

The engine must verify successful transfer of **every** producer stage
before sending a decode notice. Local commit alone cannot establish this.
Skip the notice on cancellation, missing metadata or any failed part.
These server changes do not install scheduler hooks in ATOM.

## Optional controls

The following names all start with `UMBP_L1_OWNER_`. Percentages use
whole numbers. The existing `UMBP_L1_DRAM_AHEAD` uses a fraction.

| Suffix | Default | Effect |
| --- | --- | --- |
| `GRACE_MS` | 250 | Delay prefill background publication, bounded by the notice timeout. |
| `RETAIN_HOT` | 0 | Set to 1 to preserve the release order of prefill secondary copies. |
| `TIMEOUT_MS` | 10000 | Lifetime of unmatched notices and receipts, at most 60000 ms. |
| `MAX_PCT` | 90 | Limit outstanding decode writeback obligations as a percentage of online group slots. Zero denies new claims. |
| `BATCH` | 4 | Ready requests between worker yields, from 1 to 128. |
| `LOW_PCT` | 10 | Trigger background writes when clean headroom falls below this percentage. |
| `DEMOTE_BATCH` | 32 | Complete blocks per background batch, from 1 to 128. |
| `MBPS` | 0 | Optional decimal MB/s limit on decode background writes. |
| `INITIAL_LOW_PCT`, `INITIAL_HIGH_PCT` | 0, 0 | Optional initial marks until a confirmed local Store drop. Set both and keep the low mark at or below the high mark. |
| `PRESSURE_SLOTS` | 0 | With a positive limit, reject new debt while foreground writes are pending or idle dirty slots reach this limit. |
| `STEADY_PRESSURE_SLOTS` | 0 | Replace the preceding positive limit after the initial phase when both limits are positive. |
| `LEAD_MS` | 0 | Positive values adjust steady marks using recent allocations, bursts and observed write latency. Capped at 10000 ms. |
| `HIGH_CAP_PCT` | 70 | Bound the demand adjustment while preserving the configured base high mark. |
| `GUARD_MBPS` | 0 | A positive value serializes and paces foreground and background decode writes in decimal MB/s. |
| `GUARD_SLOTS`, `GUARD_MIB` | 8, 64 | Limit each guarded call by blocks and MiB. A single oversized block stays whole. |
| `GUARD_REFUSE_MS` | 2 | Cooldown after an entirely refused chunk. |
| `GUARD_WAIT_MS` | 0 | Foreground admission timeout. Zero waits without a deadline. A positive value can shed an unissued tail and cause cache loss. |
| `GUARD_ROUTE_US` | 0 | Positive values allow pacing credit for confirmed duplicate routes with no payload and set minimum issue spacing. |

## Verification

Look for `L1Owner` on both servers. Check grants, denials, uncertain
acknowledgements, outstanding debt and skipped writes together. Also check
lost slots and foreground stalls before interpreting a reduction in writes.
`L1Demand` and `L1Guard` describe the optional controllers.

With UMBP and tests enabled, run the host tests for the exchange, failure
paths, guarded writes and the Store adapter.

```sh
cmake --build build --target test_l1_pool test_l1_peer test_l1_peer_rpc test_l1_backing_store
ctest --test-dir build --output-on-failure -R '^(umbp_l1_pool|test_l1_peer|test_l1_peer_rpc|umbp_l1_backing_store)$'
```
