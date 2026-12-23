# What moved internode latency, and what did not

Effect sizes are from EP32 (4 nodes x 8 MI355X, AINIC), hidden 3584, top-16,
28 experts per rank, fp8 dispatch, bf16 combine, v2_ll unless noted; "T" is
tokens per rank. They tell you the order of magnitude to expect, not what your
shape will get -- re-measure.

## Levers that paid off

**No hot atomics at kernel start.** At launch, every warp bumping a
per-destination counter and then meeting at a grid-wide barrier put thousands
of atomics on a few addresses; the sending warps' own memory operations slowed
5-10x and the first doorbell left ~10 us late. The receiver's slot counter
already equals the number of tokens it received, so senders only need a "done"
signal per PE, and arrival can be per block (`s_waitcnt` + `__syncthreads`)
instead of grid-wide. Dispatch T128: 91 -> 81 us.

**Send first, bookkeep later.** Post each chunk as soon as it is staged and do
routing-table work after the doorbells; the network time then overlaps it.
**One warp per received token**: read its indices once, one slot atomic per
destination PE. Together with whole-token 16 B forwarding: dispatch T128
118 -> 92 us.

**Spread one node's traffic over QPs.** One QP's bandwidth is the limit long
before the NIC's (here ~118 Gb/s for one QP, ~370 for eight). Split each node's
chunk into pieces on different QPs, piece i on QP (k + i) % numQp, each piece
followed by its own completion flag on the same QP.
- Combine, one piece per active QP, at least 8 tokens each: T64 107 -> 86,
  T512 320 -> 311 us.
- Dispatch, at most 2 pieces of at least 32 tokens: T1024 408 -> 350 us.
  Every extra WQE + flag costs ~3 us at these sizes, so small pieces lose
  (8-token pieces: T16 +6.5 us).
- A flag must follow its own data on the same QP. A flag carried by an RDMA
  atomic is not ordered behind earlier WRITEs under relaxed ordering; split
  only where the flag is a WRITE.

**Issue every load before using any.** A warp that loads, waits and stores in
small steps leaves the memory system idle.
- Staging copy: one warp per token, all its 16 B loads in one round (the old
  warp copy waited every 1 KB). Dispatch T128 77.4 -> 72.7, T2048 665 -> 648.
- Relay gather: compact the non-null sources to the front, keep 4 sources' 16 B
  loads in flight, then accumulate. Combine T128 116 -> 111, T1024 570 -> 550,
  T2048 1094 -> 1052; also on hidden 7168 / top-8 (T128 170 -> 163).
- Not for the intra-node gather: its XGMI reads then compete with the relay's
  and T512 got 3 us slower. Not for the final reduction either (below).

**Keep vectors in registers.** An array of `uint4` inside a struct was moved to
scratch/LDS and its loads serialised; an `ext_vector_type` array stays in VGPRs
(dispatch -1.1 us). `ep.py kcheck` shows the scratch before you run anything.

**Split work in whole vector steps, and rotate the start.** Hidden 3584 split
as 1024/1024/1024/512 rather than 2048/1536 and an empty part removes the
scalar tail. Starting each warp at a different node instead of all at node 0
spreads the first reads; with not counting padding as work and posting before
clearing flags, combine T4 84 -> 48, T32 92 -> 73 us.

**Skip passes the caller made redundant.** When the expert output is already in
`combine_in_view()` and no weights are folded, the sync copy has nothing to do
(-3 us per bucket); folding the sync barrier into the combine kernel removed a
launch (-0.4 to -2 us).

**Drop fences the hardware already provides.** A WQE posted with a
system-release store needs `s_waitcnt` before it, not an extra L2 write-back:
dispatch T4 43.9 -> 40.4 us.

**Don't write back L2 for memory that bypasses it.** The combine relay
published every item's staging stores with a system release, a `buffer_wbl2`
per item. The cco window is uncached by default, so those stores never sit in
L2; waiting for them is enough. Gated on the window type and gfx942/gfx950,
because on a cached window each XCD's L2 must be written back by its own
producer. Combine T128 -1.0, T512 -5.3, T1024 -2.4 us (v2 T1024 -5.3).

**Re-tune after every kernel change.** The best geometry moves. After the
relay change, combine T128 went 110.7 -> 106.4 us and T4096 2125 -> 2079 us
from table rows alone. After the relay fence change, giving the relay more of
the same grid (64 blocks, 56 of them relay, 8 warps) won from 256 tokens up:
combine T256 -3.2, T512 -2.6, T1024 -6.1, T2048 -13.3, T4096 -31.9 us. Small
token counts kept their rows.

## Tried and dropped (do not retry without a new reason)

- **Fusing kernels.** Staging folded into the dispatch kernel: +1.7 to +11 us
  (launch-time memory contention). All four combine kernels in one: idle blocks
  fight the RDMA warps for cache lines and the grid barrier's spinning slows
  in-flight transfers; fusing only the front saved 0.7 us. The kernel boundary
  (a few us) is usually cheaper than what fusion costs.
- **Finer pieces / more WQEs.** 16-token dispatch pieces: T1024 +23 us.
  Per-chunk flags in one doorbell: first data 20 us earlier, +3 us per WQE.
- **More QPs where the leg is not QP-bound.** Combine on 4 QPs: +2 to +3.5 us
  at T64-T512; one QP per peer for dispatch: +23 us.
- **Spreading a tail copy over every block** when only one block knows the
  layout, the others polling its ready flag with acquire loads: +7 to +80 us;
  acquire polling thrashes L2 (relaxed polling still +7 to +21).
- **Batching the final reduction's loads** (2 or 4 vector steps per lane): no
  change. It reads an uncached window and is bandwidth-bound; deleting it
  outright only bought 66 us at T4096.
- **Moving the intra-node gather after the relay:** +15 to +43 us; it was
  hidden under the relay.
- **A packed static gather for <= 8 sources:** slower at every T.
- **Re-splitting work at 1-8 tokens:** combine -1.8 us, dispatch +1.8 us.
- **More or wider combine work where the gather is the limit.** Larger
  combine grids (more blocks or warps): +1.4 to +20%. 4 or 8 pieces per chunk
  on 2 QPs: even or +2%. Nontemporal relay loads: even; nontemporal relay or
  forward stores: +1 to +3%. Snapshotting the chunk flags in LDS instead of an
  uncached read per item: even. Batching the intra-node gather's loads (2 or
  4 sources): even. At 512 tokens the combine without any network data still
  took 260 of 301 us: its peer reads (~46 MB per GPU at ~180 GB/s over XGMI)
  are the limit, and none of these moved them.
- **4 QPs for dispatch or combine at this shape:** +1.0 / +1.4% at T128, even
  at T512-T1024; neither leg is QP-bound once pieces spread a node's chunk.
- **Batching the intra-node dispatch's slot atomics:** that path is off the
  critical path (skipping it entirely left dispatch unchanged).

## Where the time went (example breakdown)

Dispatch T128 at ~80 us, from the end of the previous combine: launch +
staging ~10, post to doorbell ~8, network 38-44 (1.47 MB per GPU, ~35 GB/s),
forwarding tail ~17 (slot atomics on the destination's counter, XGMI stores),
sync ~5. Combine's marginal cost was ~0.5 us per token, about line rate, so its
remaining time is network. Produce the same table for your shape before
choosing what to change.
