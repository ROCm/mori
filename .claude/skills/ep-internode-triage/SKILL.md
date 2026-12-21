---
name: ep-internode-triage
description: >-
  What is known about failures of the EPv2 internode dispatch/combine
  (dispatch_combine_v2 InterNodeV2 / InterNodeV2LL) across nodes: what an
  intermittent failure rate means and how many rounds decide it, what each
  MORI_EP_TEST_DIAG fingerprint says ("never written", an ordering race,
  arithmetic), how to find the first stage whose bytes are wrong (source rows,
  sender staging, wire, forwarder, reduction), the ordering facts of
  flag-after-data signalling, where hangs come from, and the retransmit stalls
  of a lossy fabric. The ep-kernel agent runs its triage mode on it. Read it
  directly when test or stress reports mismatches, a run hangs or returns NO
  RESULT, or a bench has rounds tens to hundreds of milliseconds slower than
  the rest. Harness: ep-internode-perf/harness.
---

# EP internode triage

Commands are `ep.py` subcommands (`tools/ep/harness/`, README
there).
Environment problems that only look like mori bugs (VMM peer memory pinned to
host, ROCm-version issues) are in the `known-issues` skill; rule those out
first when a whole box is slow or never starts.

## Is a failure new?

An intermittent mismatch means nothing until you know the old code's rate on
the same nodes in the same hour. Soak both in one invocation:

```bash
ep.py soak 1000 5 base:128:v2_ll new:128:v2_ll base:4096:v2_ll new:4096:v2_ll
```

Same rate on both: it predates the change (often the platform: ordering
facts below). Only the new tree fails: yours. Rates of one failure per few thousand rounds
need several thousand checked rounds per side before either conclusion; any
change of timing also changes how often an existing race fires, so a rate that
moves a little in either direction is not evidence on its own.

## Fingerprints

Run with `MORI_EP_TEST_DIAG=1` (`ep.py soak` sets it). Each rank prints, per failed
check, the rows that differ and their 128-element slices:

    # DIAG stress rank=17 round=350 bad_rows=1 segs=351:[16, 17]

- **Whole rows, slices marked `z` (all zero):** the output was never written --
  a pass skipped, a count of zero, an early exit, a wrong row index.
- **A few aligned slices holding old values** (128 bf16 = 256 B), often the
  same slice offsets in neighbouring rows, often only in rows routed through
  one remote node: data became visible after the flag that announced it, or
  was read before it arrived. An ordering race, not arithmetic.
- **Small errors spread over the row:** arithmetic -- accumulation order or
  dtype, a scale, a weight folded twice or not at all.
- **Half a vector iteration wrong** (lanes 32-63 of one 512-element step): a
  GPU-side read racing a write in the gather that produced it.

## The first wrong stage

Find the first stage whose bytes are wrong; everything after it is a victim.
On a failed check, dump the intermediate buffers with
`mori.tensor_utils.from_gpu_ptr(op.arena.local_ptr("<region>"), shape, dtype)`
and route each report to the rank that produced the data with
`dist.all_gather_object`:

1. Final output wrong, but the per-node partial from the local node right and
   one from a remote node wrong: the remote path.
2. The producing rank's own send staging row for that token: wrong there too,
   and byte-identical to what the receiver got -- the transport delivered
   faithfully; the error was made at the source (gather or its inputs).
3. The forwarder's receive buffer for that token, read *now*: correct now but
   wrong when the gather read it -- it arrived after the flag (late data).
4. The source rows the gather read, read now: if they are right now, the
   gather read them before their own data landed.

Read the buffers after the round, not during: the question is "did it change
after the consumer looked", which is what late visibility looks like.

## Ordering facts that decide these cases

- A completion flag WRITE posted after the data WRITEs on the same QP is
  delivered after them, but on some platforms (VMs behind an IOMMU, relaxed
  ordering on the PCIe path) the GPU can see the flag before the last data
  TLPs land. An RDMA atomic as the flag is immune: the NIC must read the
  target first, and that read cannot pass earlier posted writes. Mitigations,
  all with a cost: a per-token checksum checked and re-read by the consumer
  (3-6 us of dispatch), an RDMA READ as a fence before the flag, or turning
  relaxed ordering off on the platform.
- For the NIC to see GPU stores, the stores must be complete: `s_waitcnt
  vmcnt(0)` counts stores as well as loads on gfx9. A WQE posted with a
  system-release store needs nothing more.
- Uncached windows always go to memory, so they are safe to poll; polling
  cached memory with acquire loads invalidates L2 on every probe and slows
  every other block.
- Flags compared with `==` against a per-round epoch must use an epoch that
  every rank advances identically, or a rank with zero tokens desynchronises.

## Hangs

`NO RESULT` from `ep.py run` or `soak`: it prints each node's last log line;
read more with `ep.py exec <r> "tail -5 <EP_ROOT>/logs/<tag>_n<r>.log"` to
find which ranks stopped and in which phase. The run has already killed the
leftovers.
- Reproduce at the smallest token count and with `--routing skewed` /
  `--routing local`: zero-token ranks and nodes with nothing to send are where
  counters and epochs go wrong.
- Very small geometries (8 blocks) have deadlocked at EP32; keep sweeps at 32+
  blocks unless that is what you are testing.
- `QP creation failed: errno 22` after many op instances: endpoints are not
  being released between instances; run fewer instances per process.
- Before calling a hang yours, run the same command on the old tree: platform
  bootstrap failures (ranks stuck in accept) happen at a few percent on some
  boxes.

## Stalls

Isolated rounds tens to hundreds of milliseconds slow, in both variants, often
in pairs, are retransmit timeouts after packet loss (the RC timeout on some
NICs is ~67 ms). Confirm with the NIC's counters between runs (ionic:
`ethtool -S <if> | grep -i ack_timeout`), rerun, and do not average them in.
