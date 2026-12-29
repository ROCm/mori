# MoRI-IO prefill-to-decode counters for the UMBP dashboard

The optional FABRIC observer measures **sender-side session batch writes** from two ATOM prefill stages to four decode ranks. It is disabled by default. Build MoRI as usual and verify both prefill workers load the resulting MoRI-IO library. Rebuilding only the UMBP server leaves the workers unchanged.

## Set up the senders

Use this observer only with a dedicated GPU PAGE descriptor per worker, one sending engine per prefill process, and a fresh transfer UID per batch. Verify the mapping from worker identities and memory registrations. A descriptor ID alone cannot distinguish PAGE from another use. If other data shares a descriptor or another backend carries handoffs, this setup cannot measure the total handoff volume.

Create a fresh private directory on the prefill host, shared by the two sender processes and the query tool under one user. Use the same non-sensitive run ID as the UMBP captures (1–32 ASCII letters, digits, `-`, `_` or `.`, excluding `other`). Replace the example values in `peers` with the alias, ATOM host token, TP index, DP index, registered PCI bus ID and decimal PAGE descriptor ID in this order.

```sh
umask 077
capture=$(mktemp -d)
cat > "$capture/peers" <<'MAP'
example
PP0 writer 0 0 bus0 0
PP1 writer 0 0 bus1 0
DP0 reader 0 0 bus2 0
DP1 reader 0 1 bus3 0
DP2 reader 0 2 bus4 0
DP3 reader 0 3 bus5 0
MAP
```

Set `MORI_IO_PD_CAPTURE_DIR` to the absolute path in `$capture` **only for the two prefill workers**, before their first FABRIC session. The observer matches GPU descriptors and engine keys of the form `atom:ip:<host>+tp:<tp>+dp:<dp>+<8 lowercase hex digits>`. Each sender pins the first matching key per alias. A setup error disables collection. Use a new directory after a restart.

Keep this directory (0700) and its files (0600) private and unchanged until all readers and workers exit. Each worker maps one file of about 5.5 MiB, capped at 65,536 batches. The private files include host metadata, transfer UIDs and timestamps. Only the combined JSON is needed for rendering. It contains aliases, the run ID, times and aggregate counters. No prompt, key, address or KV content is exported.

## Query and render

From the repository root, build the C++17 reader from the same revision. One invocation reads **both** publishers on the prefill host. Use the resulting file with the matching `P0` and `D0` UMBP snapshots.

```sh
c++ -std=c++17 -O2 -I. tools/pd_query.cpp -o pd_query
./pd_query "$capture" example > "$capture/query.tmp" &&
  mv "$capture/query.tmp" "$capture/run.io.json" &&
  python3 tools/umbp_flow.py --expect P0 --expect D0 \
    --mori-io "$capture/run.io.json" -o replay.html P0.jsonl D0.jsonl
```

The query returns a complete snapshot. Replace earlier snapshots on success. It fails if either sender lacks coverage, a session is unmapped, identities conflict, timestamps fail validation, the file limit is exceeded or a slot is being published. Retry transient failures. Treat missing coverage as unknown. Remove the private files after the final query and process exit.

## Interpret the counters

- Submitted bytes sum the original segment sizes once per fully issued batch, including any state. Successful bytes count at first successful MoRI-IO host completion observation. Polling can delay observation. These are logical bytes, with no wire overhead or receiver-side confirmation.
- Each PP stage contributes its own payload. Two stage completions do not establish a completed request. Failures include rejected and partially submitted batches. Ambiguous submissions are reported separately. Pending counts are gauges at interval end.
- Only whole UTC seconds shared by both senders are exported, up to two hours. A quiet sender can hold back the tail. Host clocks are sampled against monotonic time at startup and every 64 batches with a 1 ms tolerance. Use device traces for fine-grained overlap.
- Reads, scalar writes, engine-level batches, UMBP traffic and expert collectives are outside this observer. It adds a pass over segment sizes, host timestamps and atomic updates when enabled. It adds no progress polling, device synchronization or per-batch file calls. Measure overhead on the target workload before comparing performance.

Run `python3 -B tests/cpp/io/check_pd_capture.py` with ROCm headers and the usual submodules for a CPU-only smoke test. It compiles the FABRIC backend, exercises host status callbacks with synthetic transfers and queries concurrent publishers. Set `PD_CAPTURE_FIXTURE` to a fresh filename to export a synthetic dashboard input.
