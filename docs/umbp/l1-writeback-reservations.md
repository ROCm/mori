# Using L1 slots while eviction writes drain

An owner that can identify the next set of slots it will use can call
`reserve` in place of `allocate`. This allows work on immediately available
slots to overlap writes of evicted cache entries. Existing callers of
`allocate` still get writable slots when that call returns.

## Owner contract

Use a matching L1 server and Python binding. The owner must serialize changes
to its slot table. Keep the L1 control service on a trusted network, including
any TCP peer listener. Like the existing allocation APIs, these calls assume
trusted clients. Reservation IDs identify slot lifetimes and do not authenticate
owners.

```python
slots, evicted_keys, ticket, pending = client.reserve(pool_id, count, min_count)
# Retire evicted_keys from the local cache index immediately.
# Keep a pending set per ticket. A grant can have no pending slots.
unready = set(pending)

# Before the next compute step or direct copy into the pool:
needed = sorted(unready.intersection(next_step_slots))
if needed:
    client.wait_writable(pool_id, ticket, needed, drop_queued=False)
    unready.difference_update(needed)
```

Hold the entire grant from the moment it arrives. Before reading, writing,
publishing or releasing any pending slot, wait successfully for its ticket
and slot ID. Group a batch spanning several grants by ticket. The worker can
finish a write before the owner calls `wait_writable`. The check still applies.
At cancellation or shutdown, drain outstanding fetches and wait on unused
pending slots before release or detach.

A wait failure or deadline never grants permission to reuse the bytes. Keep
the affected slots held and stop work on a pool if completion is unknown.
The service quarantines a pool when a worker cannot confirm a copy completed.

## Best-effort saves

Only request `drop_queued=True` when an overwrite is imminent and losing the
old cache entry is acceptable. The service validates the whole request under
the pool lock before cancelling any unclaimed saves. Work already claimed by
the worker must complete, even if the copy is part of a larger batch. Other
tickets and unrelated slots stay in order. The owner must also wait for any
incoming fetch before it publishes the new key.

`dropped_queued_slots` counts the deliberate skips and is a subset of
`lost_slots`. Skipping saves can lower subsequent cache hit rates. Reserving
a full prompt still consumes capacity immediately, and selection of victims
remains synchronous. A dirty victim must be readable when it is selected:
a last copy whose stamp the owner has not committed yet is passed over while
anything else is free. If nothing else is, `reserve` and `allocate` wait up
to two seconds for the owner's commit, so keep reporting progress from a
thread that does not wait on them.
