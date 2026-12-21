---
name: ep-internode-perf
description: >-
  What is known about EPv2 internode dispatch/combine speed across nodes
  (dispatch_combine_v2 InterNodeV2 / InterNodeV2LL,
  src/ops/dispatch_combine_v2/ep_internode_kernel.hpp, their tuning tables):
  how a phase spends its time, the measurement rules that keep a multi-node
  A/B honest, how to break a phase down and what a ceiling experiment or a
  compile check tells you, the correctness cases that matter, how a tuning row
  is chosen, which levers moved latency and which did not (levers.md), and
  reference tools (tools/: the roofline model, XGMI probes). The ep-kernel
  agent runs its loop on it, with the harness in tools/ep/harness.
  Read it directly to judge an internode number or a tuning row. Wrong data, hangs and stalls:
  ep-internode-triage.
---

# EP internode: speed

The internode op runs each phase as a short sequence of kernels: dispatch is a
staging copy plus the network kernel (sends, receives, forwards to same-node
PEs, syncs); combine is an optional sync copy, the network kernel (intra-node
gather, relay gather to the remote nodes, barrier) and a final reduction. A
change anywhere can move time between them and between ranks, so every claim
is made on the phase totals, over all ranks, against the old code in the same
session. `levers.md` lists what has and has not paid off, with effect sizes;
the commands named here are `ep.py` subcommands
(`tools/ep/harness/`, README there) and the shared `ab.py`.

## Measurement rules

The agent's Rules hold; several nodes add these.

- **What the bench reports.** `--cmd bench` prints Best / Worst / Average; use
  Average, the mean over the timed rounds of every rank (20 warmup, 30 rounds,
  first dropped). Its CUDA events tile the loop, so a dispatch window runs from
  the end of the previous combine and includes launch gaps and the staging
  copy. Kernel-only timers (profiler traces, kineto) report less; never put
  the two side by side without saying which is which.
- **Why interleaving matters more here.** Small token counts are bimodal per
  run: a run settles in a fast or slow regime and stays there, so a block of
  runs of one variant measures the regime, not the code. Take the median of at
  least 3 runs, 5 where runs stall.
- **Judge the total.** A change can speed one leg by making ranks finish more
  unevenly; the next leg then waits for the stragglers. A finer relay split at
  1-8 tokens cut combine by 1.8 us and added 1.8 us to dispatch.
- **Stalls are not data.** A run whose total is more than 8% over the
  variant's fastest run is a stall -- a retransmit timeout after a lost packet
  (tens of ms on some NICs), another job -- and at large token counts it can
  add only ~10%. `ab.py` takes max - min as the noise, so one stall can turn
  a real gain into `inconclusive`: use 5 rounds, and `ep.py summary` to judge
  again with those rounds dropped. Rerun rather than trust a median of two
  runs, which with one stall is a mean.
- **Queue a campaign by starting it.** The lock is the agent's Rules; what
  bites here is the wait: do not hand-roll `until ! pgrep -f ab.py`, because
  the waiting script's own command line names the script and it waits forever.
  Variants are trees cloned from one built tree (`ep.py clone`) and share the
  host library, so a host-side change needs its own build.

## Breaking a phase down

- **Per-pass time and gaps:** `ep.py run --prof` runs one bench under rocprofv3 and
  prints each kernel's median/p90 and the gap between consecutive kernels.
  Kernels launched back to back show no gap, but even a pass with little work
  costs ~5 us on MI355X (staging copy, sync copy, final reduction at 128
  tokens); that is the price of splitting a pass out and the prize for
  removing one. The ~5 us gap at the head of each bench phase is not host
  launch: the host enqueues a round in ~40 us against ~180 us of GPU work.
  It is the timing event the bench records between phases: two kernels
  back to back on a full queue show no gap, and one `Event.record()` between
  them (timing or not) costs ~5 us of GPU idle. It is a measurement
  artefact; a model step without those events has none. To reproduce, run
  this under `rocprofv3 --kernel-trace --output-format csv` once per mode
  (`none`, `timing`, `plain`) and compare the gap between kernel A's end and
  kernel B's start; kernel A runs ~70 us, so the host stays ahead and the gap
  is GPU-side only (MI355X: 0 with no event, ~5 us with either kind):

  ```python
  import sys, torch
  mode = sys.argv[1]
  x = torch.ones(1 << 26, device="cuda")   # kernel A, ~70 us
  y = torch.ones(1 << 16, device="cuda")
  ev = [torch.cuda.Event(enable_timing=(mode == "timing")) for _ in range(200)]
  for i in range(200):
      x.add_(1.0)                          # kernel A
      if mode != "none":
          ev[i].record()
      y.mul_(1.0)                          # kernel B
  torch.cuda.synchronize()
  ```
- **Ceiling experiments** answer "how much is this stage worth" directly,
  including overlap effects a trace cannot show: wrap the stage in
  `#ifndef MORI_EXP_NO_<X>` and bench with
  `MORI_JIT_EXTRA_FLAGS=-DMORI_EXP_NO_<X> MORI_EP_BENCH_NO_CHECK=1` (the
  output is wrong on purpose; results come back marked `UNCHECKED`). The
  difference is the most any optimisation of that stage can buy; below ~2% of
  the phase, it is not worth a change. Removing the intra-node gather of
  combine, for instance, saved almost nothing: it was hidden under the relay.
- **Compile check before running.** `ep.py kcheck` reports registers, spills,
  scratch, LDS and the L2 write-back (`wbl2`) / invalidate (`inv`) count per
  kernel against the base repo. New scratch, or a VGPR jump that costs
  occupancy, is slower before anything runs. A system-scope fence in a
  per-item loop shows up as a `wbl2`: the relay's per-item release cost 1-5 us
  of combine at 32-1024 tokens on an uncached window that never needed it. A
  switch whose two settings give identical ISA (`KCHECK_ISA=1`) was silently not threaded
  through, and measuring it measures nothing.
- **Bytes over bandwidth.** Per GPU and phase, compute the bytes that cross the
  NIC and divide by what the NIC sustains at that QP count and message size
  (`ib_write_bw` between two nodes). If the marginal cost per token already
  matches line rate, the remaining time is network and kernel work will not
  move it; spread it over more QPs instead (levers.md). `tools/roofline.py`
  does this per token count: NIC and XGMI bytes (metadata included), the
  floor L0 + bytes / bandwidth, a fixed + bytes / BW fit, and the measured
  share. Keep the L0 term: bytes over bandwidth alone puts small token counts
  at a meaningless 2-3% of "floor".
- **In-kernel timestamps** (`wall_clock64()`, 100 MHz) split a kernel into
  send / wait / forward / sync. Write each warp's stamp to its own slot with a
  plain store and reduce min/max over the slots afterwards: an atomicMin/Max
  per warp on one address is a launch-time hot atomic and stretched every
  phase 2-4x. Record and report in one round out of several, not every round,
  and expect the instrumented bench numbers to be inflated anyway (device
  printf, scratch for the reduction); trust the phase order and differences,
  not the absolute times. Never synchronise the host every round for this: it
  removes the cross-node skew you are trying to see.
- **Fabric ceilings on one node:** `tools/xgmi_probe.hip` (all-to-all pull or push,
  uncached VMM / pinned / hipMalloc) and `tools/xgmi_gather_probe.hip` (the combine
  gather pattern: 3-4 random rows per token part, summed, written locally).
  On MI355X they reach ~400 GB/s per GPU for pull and push alike, and the
  gather pattern ~340 GB/s, so a combine that reads ~180 GB/s is not limited
  by the fabric. Pull and push cost the same on uncached memory: a push-based
  combine would not be faster.

## Correctness cases (before any A/B counts)

`ep.py gate <tree> full` runs this list (`quick` the five marked cases); keep
cases for a branch's own features (a new flag, a new output) in a cases file
passed with `--cases`.

`--cmd test --rounds 3`, both kernel types the change can reach:
- `v2_ll` at 1, 4, 32, 128, 512 tokens and the largest count you claim; `v2` at
  1024 and 4096; `auto` across its switch point (`--auto-ll-max-tokens`).
- `--routing skewed` and `--routing local` (zero-token ranks, all-local tokens).
- bf16 and fp8 dispatch; a hidden size that takes the vector path and one that
  takes the fallback; combine weights on and off.
- `--cmd stress --stress-check-interval 1 --rounds 1000` at a small and a large
  token count.
After each: no `NO RESULT` (hang), no leftover ranks (`ep.py run` clears its
own). A failure rate only means something next to the old tree's rate on the
same nodes in the same session (`ep.py soak` runs both in one invocation;
ep-internode-triage).

## Tuning tables

Rows live in `python/mori/ops/dispatch_combine_v2/tuning_configs/` keyed by
experts, top-k, phase, dtype, hidden and tokens; geometry is
`block,rdma,warp,active_qps` (README.md there). For a new shape or platform use
the test's own `--cmd tuning`. Sweep it with `ab.py` arms that set
`MORI_EP_COMB_GEOM` / `MORI_EP_DISP_GEOM`, under the agent's step 10 rules.

Judge a dispatch candidate on dispatch + combine: dispatch geometry decides
when the following combine can start.

## Tools

`tools/roofline.py` (bytes, the L0 + bytes / bandwidth floor, the fit) and the
XGMI probes (`tools/xgmi_probe.hip`, `tools/xgmi_gather_probe.hip`). The
harness is `tools/ep/harness/ep.py`: trees, runs (`--prof` breakdown,
`--nic` NIC counter deltas), the gate, the soak and the compile check.
