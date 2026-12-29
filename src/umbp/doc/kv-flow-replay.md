# UMBP KV traffic replay

A standalone UMBP server can record aggregate L1, DRAM and SSD counters.
One process represents one instance, including all its pools, ranks and PP parts.
After the run, combine the files into a portable HTML report. No engine changes,
new policy, metrics server or network service are required.

## Build and verify

Use a normal MoRI build with UMBP enabled. Include tests for validation.

```sh
cmake -S . -B build -DBUILD_UMBP=ON -DBUILD_TESTS=ON
cmake --build build --target umbp_standalone_server test_flow_capture \
  test_l1_pool test_l1_peer test_l1_peer_rpc test_l1_backing_store \
  test_peer_pool test_umbp_sim -j 4
ctest --test-dir build --output-on-failure \
  -R '^(test_flow_capture|umbp_l1_pool|test_l1_peer|test_l1_peer_rpc|umbp_l1_backing_store)$'
GTEST_FILTER='*Flow*' ctest --test-dir build --output-on-failure \
  -R '^(umbp_peer_pool|umbp_sim)$'
python3 tests/python/umbp/test_flow_capture.py
```

## Record

Leave `UMBP_FLOW_PATH` unset for normal operation. To enable recording, set
the following environment variables **on the standalone server** before its
usual launch. Create an existing private output directory mounted on each
server. Use a fresh path for each process and epoch. An invalid configuration
disables capture and writes a warning to stderr. Serving continues.

Example for one prefill instance using a decode peer and a split Store

```sh
export UMBP_FLOW_RUN=split_trial_1 UMBP_FLOW_INSTANCE=P0 UMBP_FLOW_ROLE=prefill
export UMBP_FLOW_PATH=/captures/split_trial_1-P0.jsonl UMBP_FLOW_MS=1000
export UMBP_FLOW_L1_PEERS=D0
export UMBP_FLOW_STORE_NODES=decode-store-id=D0
```

Example for its decode instance

```sh
export UMBP_FLOW_RUN=split_trial_1 UMBP_FLOW_INSTANCE=D0 UMBP_FLOW_ROLE=decode
export UMBP_FLOW_PATH=/captures/split_trial_1-D0.jsonl UMBP_FLOW_MS=1000
export UMBP_FLOW_L1_PEERS=P0
export UMBP_FLOW_STORE_NODES=prefill-store-id=P0
```

| Variable | Scope and default |
| --- | --- |
| `UMBP_FLOW_PATH` | Exclusive new file, mode 0600. Unset or empty disables recording. |
| `UMBP_FLOW_RUN` | Required shared ID for the trial. |
| `UMBP_FLOW_INSTANCE` | Required unique alias for this process. |
| `UMBP_FLOW_ROLE` | Required, either `prefill` or `decode`. |
| `UMBP_FLOW_MS` | Common period in milliseconds, 100–60,000. Defaults to 1,000. |
| `UMBP_FLOW_L1_PEERS` | Optional comma-separated aliases, one per **nonempty** `UMBP_L1_PEERS` address, in exactly the same order. |
| `UMBP_FLOW_STORE_NODES` | Optional comma-separated `route.node_id=alias` pairs. Replace example node IDs with the actual remote UMBP node IDs returned by the master. |

Use short anonymous aliases and run IDs matching `[A-Za-z0-9_.-]{1,32}`.
The alias `other` is reserved. Each mapping accepts up to eight entries.
The combined topology supports at most eight distinct remote aliases per
requester. Omit maps for unconfigured paths. Missing mappings collapse into
`other`. These labels do not configure a connection, and the recorder cannot
verify operator-supplied names. Wrong order or IDs can misattribute traffic.

The reporter writes cumulative JSONL at startup, UTC ticks and graceful server
shutdown. Each batch updates bounded in-memory totals. A background thread
copies these totals under a short lock, then serializes and writes outside
the lock. There is no per-key log. No key, prompt, memory address or raw
routing ID is added to the capture. Run IDs and user-supplied aliases are
visible in the report. Capture stops on write failure or at 64 MiB per
file. Graceful shutdown preserves the final partial sample. An interrupted
capture can lose work after its last complete sample.

## Replay after the run

Copy the files to a common directory. Keep the Python tool and its HTML template
together. The generated HTML is self-contained and can be opened offline.

```sh
python3 tools/umbp_flow.py --expect P0 --expect D0 \
  --note 'Prefill and decode with split Store' -o split_trial_1.html \
  /captures/split_trial_1-P0.jsonl /captures/split_trial_1-D0.jsonl
```

The tool uses the Python standard library and refuses to replace an existing
report. Use `--expect` for each expected instance that might be absent. A
missing capture can also be inferred from a declared peer alias. A disappeared
host cannot be inferred when it was neither expected nor mapped.

Choose the two displayed instances independently. The four top numbers
include **all endpoints** for each requester. Arrows show just the selected
pair or the local route. Click any card or arrow to inspect the reporting
instance, payload, definitions and actual time window. The L1 inspector also
lists unassigned traffic. Use **Rate** or **Transfer volume**, step or scrub,
play or pause, set the first and last bin inclusively, or select **Whole run**. Playback advances
one bin per 0.8 seconds independently of the capture frequency.

Each diagram uses its own linear scale per window. For a positive value
`x`, width in pixels is `2 + 10 × x / largest`, using the selected rate or
transfer volume. Zero has a thin gray shaft. Missing paths are dashed.
The scale resets when you change the window, units or instances. Compare
exact labels across windows. In **All traffic**, diagonal arrows connect
to a shared Store port at the opposite L2 edge. The payload can come
from DRAM or SSD. Crossing lines never join. Click a line or its label
to inspect the path.

**Served to** on an L1 card uses the opposite requester's confirmed
`peer_copy` payload and measured duration. This is the same traffic shown
on the peer arrow. P/D handoff bypasses these counters. **Store load** and
**Write ack** are logical slot counts, independent of cached volume.

## Store read sources

The four top numbers cover successful ranged transfers at each requester.
A requester observes which Store served a transfer. Only the serving
Store observes which tier resolved an object. Keep those counters separate.

**All traffic** shows combined requester loads and offloads, peer reads,
and DRAM to SSD moves. Teal means loading or promotion. Purple means
offloading or demotion. Select an L2 or L3 card or a Store load arrow
for that server's resolution split across all clients. This view works
with multiple readers and requires no extra metadata.

**Store loads** opens by default for a verified single reader. Four
arrows connect the two servers' DRAM and SSD tiers directly to that
reader's L1. Teal identifies DRAM and purple identifies SSD. The four
arrows share a scale independent of peer and P/D traffic. Select an
arrow for both its tier's resolved bytes and the requester's total
from that server across both tiers. On an SSD path the inspector also
lists the configured tier link when available. Link labels and arrow
widths cannot establish physical wire traffic.

To enable these paths, supply the verified reader's alias at the top
level of the `--resident` JSON.

```json
{"run":"split_trial_1","hosts":{},"store_reader":"P0"}
```

Only supply `store_reader` after checking the full capture. Confirm
that exactly two participating instances are present, a single client
read from the Stores and there are no other clients. Check each server's
resolved bytes against the corresponding requester `store_read` total
and the combined transfers against installed `load` bytes. Check units
where they map one-to-one. Omit the annotation if attribution is uncertain.
The tool checks the run and both aliases. It rejects a second requester
even when that client only read during a gap in the timeline, provided a
later cumulative snapshot recorded those reads. The operator verifies the
full run. A server may
resolve a read before the client receives it. Never assign backend bytes
to individual requester completions or require equality in a short window.

- A serving instance's DRAM share is its `dram_resolve` bytes divided
  by the sum of `dram_resolve` and `ssd_resolve` bytes. SSD uses the
  same denominator. Shares use successful payload bytes in both **Rate**
  and **Transfer volume**.
- **Both Stores** combines only UTC bins observed by both servers.
  Each combined rate sums the two rates computed using each server's
  own observed monotonic seconds in those bins. Individual arrows use
  every interval that server observed. Partial intervals retain their
  measured durations. Check the shared bin count before comparing totals.
- A tier needs direct resolution evidence somewhere in the capture.
  Without that evidence its quantity is unavailable. Shares require
  both counters and a positive sum. The viewer never derives missing
  observations from occupancy or internal tier movements.

## Optional direct MoRI-IO handoff counters

The separate **MoRI-IO P/D** path consumes native FABRIC counters from
the prefill senders. Use `--mori-io run.io.json` with the normal captures.
The transport collector is independent of UMBP and must be enabled when
the transfer occurs. The report never reconstructs handoffs from peer
fetches, completed prompts or engine logs. Without direct counters the
path stays unavailable. A fully measured interval with zero successful
bytes shows zero.

The optional version 1 input supports two prefill senders and four
decode receivers. Generate a new report with the matching run ID and
instance aliases. The viewer does not start the transport collector.

```sh
python3 tools/umbp_flow.py --expect P0 --expect D0 --mori-io run.io.json \
  -o replay-with-io.html /captures/split_trial_1-P0.jsonl /captures/split_trial_1-D0.jsonl
```

The reader accepts a single JSON object with the following schema.

| Field | Requirement |
| --- | --- |
| `provider`, `schema` | `"mori.io.fabric"`, integer `1` |
| `run` | Same run as the UMBP captures |
| `source`, `destination` | Prefill and decode aliases respectively |
| `senders`, `receivers` | PP ranks `[0,1]` and DP ranks `[0,1,2,3]` |
| `period_us` | `1000000` |
| `frames` | Array of independent sender intervals |

Each interval is `[start_us, end_us, pp_rank, elapsed_us, receivers]`.
The first two timestamps fall on consecutive UTC second boundaries.
Elapsed microseconds come from that sender's monotonic clock. Include
one row per DP destination in ascending order. The row fields are
`[dp_rank, completed_batches, completed_bytes, failed_batches,
pending_at_end, submitted_batches, submitted_bytes, unknown_batches]`.
Use nonnegative integers and preserve zero rows for measured idle routes.
Omit intervals with missing or unmapped transport observations. Limits
are 16 MiB and 200,000 sender intervals.

The report uses complete UTC seconds wholly contained in the selection
and covered by both PP senders. It leaves gaps uncovered and never borrows
an adjacent observation. Rates add each sender's completed bytes divided
by that sender's observed monotonic duration. Transfer volume sums those
completed bytes, including state. Pending is the last covered interval's
closing gauge. The inspector lists submission counts, successful sender
completions, failure and unknown counts, destination totals and coverage.
A completed transport batch does not establish decode readiness or
request-level completion. The sidecar is a separate input from the
occupancy and topology metadata.

## Optional point-in-time capacity and usage

Pass `--resident occupancy.json` with the captures to embed independent
UMBP readings for the same run. The following example illustrates the
file format. Use actual readings when making a report.

```json
{
  "run": "split_trial_1",
  "hosts": {
    "P0": {
      "DRAM": [[1700000001000000, 1073741824, 4294967296]],
      "SSD": [[1700000002000000, 0, 8589934592]]
    }
  },
  "hbm": {
    "D0": [
      {"rank": 0, "slots": 1024, "slot_bytes": 1048576,
       "samples": [[1700000001000000, 480, 10]]},
      {"rank": 1, "slots": 1024, "slot_bytes": 1048576, "samples": []}
    ]
  }
}
```

- Each Store tier has `[UTC epoch microseconds, used bytes, capacity bytes]`
  readings with fixed positive capacity. Omit tiers with no data. Use
  `"hosts": {}` if providing only L1 data.
- Optional `hbm` carries one entry per expected L1 rank, including ranks
  with empty sample lists. Each reading is `[UTC epoch microseconds, cached
  slots, vacant slots]`. Cached means the LRU and kept cache lists. It
  excludes engine KV in use. Cached and vacant counts must be disjoint
  and fit the rank. Vacancy may include unsettled slots. Do not derive
  active KV from these values.
- The viewer chooses each tier or rank's latest observation at or before
  the selected end. Store readings can be rounded by the source. Ranks
  can report asynchronously. The L1 total sums cached slots times slot
  bytes per rank only when every rank has a reading. Otherwise the card
  shows aggregate capacity and rank coverage. The age on the card uses
  the oldest included reading. Ages above 90 seconds are marked stale.
  These values are independent of cumulative traffic and can stay unchanged
  across successive windows. Absence of readings leaves usage unavailable.
- Each host must match an included capture. The run ID must match. Sort
  each series by strictly increasing timestamp. Use only nonnegative
  integers exactly representable in a browser. The limits are 16 MiB,
  200,000 combined readings and 256 ranks per host. Keep rank IDs unique
  within a host. Document the source, cadence and rounding in `--note`.

## Optional connectivity and GPU layout

The same `--resident` JSON can include `layout` and `media` at the top level.
The fields below illustrate the format. Include a medium only when verified
for the corresponding path family throughout this run. If paths differ by
host or direction, omit that family or describe the difference explicitly.

```json
{
  "run": "split_trial_1",
  "hosts": {},
  "layout": {
    "P0": {"gpus": 2, "parallelism": "PP2"},
    "D0": {"gpus": 4, "parallelism": "DEP4"}
  },
  "media": {
    "tier": {
      "label": "PCIe · NVMe",
      "detail": "Example only. Verify each storage device and the host attachment."
    }
  }
}
```

| Path family | Scope |
| --- | --- |
| `peer` | Direct L1 peer copies |
| `local` | L1 to and from the same instance's Store |
| `remote` | L1 to and from a different instance's Store |
| `tier` | Internal DRAM and SSD moves |

Use a concise label (up to 48 printable characters), with configuration
or measurement evidence in the detail (up to 1,024 printable characters).
Exclude hostnames, addresses, credentials and private paths. Links without
evidence show **Link unknown**. These annotations describe the path.
They do not prove the physical route taken by any individual transfer.

Only captured aliases can have a GPU layout. Counts range from 1 to 1,024
and parallelism labels must match `[A-Za-z0-9+._-]{1,24}`. A missing layout
leaves the GPU count unspecified. For the illustrated PP2 setup, one L1
pool accounts for both PP parts through their combined logical slot size.
For DEP4, supply separate readings for all four ranks. Rank counts and GPU
counts are separate fields. The inspector shows cached and capacity GiB
alongside slot counts and sample times.

## Counting rules

Fields describe distinct stages of work. Do not add requester bytes, backend
operations and internal movements to estimate total link traffic.

| Events | Counted at | Definition |
| --- | --- | --- |
| `probe` | L1 | Raw positions inspected during the first local prefix probe. This row stays in the capture only. |
| `lookup`, `fetch` | L1 | Raw prefix positions or fetched slots. The L1 inspector reports failed calls. |
| `load`, `local_copy` | L1 | Usable slots and slot bytes landed from Store or another local pool. Includes all layout regions. |
| `peer_copy` | Requester | Completed L1 slots and payload sourced from another instance. One requester observation per copy, including multipart bytes. |
| `ahead`, `eviction` | L1 | Logical slot acknowledgements and failed writebacks. A duplicate acknowledgement can carry no payload. |
| `store_read`, `store_write` | Ranged client | Successful transfer units and payload on standalone ranged paths, attributed to local or remote Store. A split transfer may use several units. Remote whole-object installation counts completed bytes even if later copy-out fails. |
| `duplicate` | Ranged client | Already-existing or locally in-flight writes accepted without new payload. |
| `dram_resolve`, `ssd_resolve` | Local backend | Resolved objects and bytes, failures and busy outcomes for all clients. |
| `dram_commit`, `ssd_commit` | Local backend | Successful commits, bytes committed, and failures. May include remote clients, caching and tier movement. |
| `dram_evict`, `ssd_evict` | Local backend | Evictions with positive freed bytes. |
| `demote`, `promote` | Local Store | DRAM→SSD or SSD→DRAM transition writes. Counts bytes written, including a target subsequently discarded. Reusing a resident copy adds no transferred bytes. |

A dash means unavailable, including a tier never observed in the file
or a missing host. Zero means no recorded work on a measured path.
A ranged Store arrow can terminate
at either DRAM or SSD. There is no per-requester remote-tier breakdown.

These are completion-side payload observations. They omit protocol overhead,
unconfirmed partial transfers and the whole-object API outside ranged calls.
There is no measurement of fabric utilization or communication interference.
Engine-only hits, token-weighted prefix hit, recomputation, P/D handoff, EP,
TTFT, ITL, occupancy and individual rank statistics require other sources.

## Clock and validation contract

Schema 1 rows contain the event, endpoint alias, successes, bytes, misses,
failures and busy responses. Counters are cumulative unsigned integers. The
reader differences consecutive complete snapshots per host. Nominal bins
use UTC epoch boundaries. Synchronize host clocks before recording. A static
cross-host offset cannot be detected reliably from these files.

Each host rate uses the sum of its **observed monotonic durations**. Boundary
samples include actual partial durations. The inspector shows observed UTC
bounds independently of the nominal selection. A sequence gap, skipped UTC
boundary or tick over a quarter-period late leaves a gap. Adjacent intervals
with unsafe boundaries are omitted. Missing bins contribute neither recorded
work nor elapsed time. Whole-run summaries include observed intervals only.
The reader ignores an unfinished last line and warns about missing stops,
missing aliases, gaps or missing overlap.

A malformed complete row, counter reset, missing baseline, repeated epoch,
non-increasing timestamp or wall-clock step larger than one tenth of the
period rejects the input. Separate restarts into different reports. Limits
are 32 files, 128 MiB combined and 200,000 aligned bins. Integers must be
exactly representable in the browser. The report embeds only validated
time series and escaped operator notes.
