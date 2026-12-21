---
name: ep-intranode-perf
description: >-
  What is known about EPv2 intranode dispatch/combine speed and correctness on
  one 8-GPU gfx942/gfx950 node (dispatch_combine_v2, HIP and FlyDSL backends):
  where a call spends its time, the measurement rules and why each exists, the
  test_op.py checks that catch the bugs kernel changes make and how such checks
  go vacuous, how the tuning tables compose and how a row is chosen, which
  levers moved latency and which did not (levers.md). The ep-kernel agent runs
  its loop on it, with the harness in tools/ep/harness. Read it
  directly to judge an intranode number, a tuning row or a test. Multi-node:
  ep-internode-perf. HIP backend structure: ep-intranode-hip-features. Not
  gfx1250 / gfx125x.
---

# EP intranode: speed and correctness

## Where the time goes

One EP op is a dispatch kernel and a combine kernel per call, on 8 GPUs that
reach each other over XGMI. The combine is a gather (each rank pulls its
tokens' expert rows), or a scatter (each rank writes the rows it computed into
a landing row on the token's rank, one barrier, then a local sum; quantized
formats and the unquantized scatter). Optional local
kernels (`local_expert_count`, the StdMoE converts) only touch this rank's
rows.

- **Every phase ends at a cross-rank barrier**, so a phase costs what its
  slowest rank costs, and a descheduled host thread becomes kernel time on
  every rank.
- **Two regimes.** Below ~512 tokens a rank, a phase is latency-bound: time is
  flat across grids, and more blocks only lengthen the barrier and the launch.
  From ~512 it is throughput-bound and falls with more blocks. A tuning table
  splits at that boundary.
- **The scatter has a floor** (two stages and a barrier) that no geometry
  moves; a quantized wire pays only once bytes dominate.
- **Local kernels are not communication**: the comm kernels' grids leave most
  CUs idle for them.
- **Backends are independent.** FlyDSL is the default on gfx942/gfx950; pick
  one with `MORI_V2_KERNEL_BACKEND` or `cfg.kernel_backend`. A result never
  carries over between backends, archs or device models.

`levers.md` has the effect sizes behind these statements.

## Measurement rules

The agent's Rules hold; one box adds these.

- **Graph mode, in-graph timing.** `bench_ep.py MODES=graph` (`ep.py run`'s default)
  replays a captured dispatch+combine and times each kernel inside the graph.
  It is the number to quote; eager numbers add launch and host gaps.
- **Pin ranks.** `ep.py run` starts every rank pinned to physical cores on its
  GPU's NUMA node (`EP_PIN=1`). Every phase waits for the slowest
  rank, so a descheduled host thread becomes kernel time on all ranks; on a
  busy shared box unpinned runs had millisecond outliers in graph mode.
- **The geometry knobs are `DBN/DWPB/CBN/CWPB`**, and the unset leg falls back
  to the single-shot default (dispatch 64x16, combine 80x4). Read only the leg
  you swept. (That an override drops the whole schedule is the agent's Rules.)
- **bench_ep checks what it can.** It verifies the gather against an identity
  expert; the scatter combines run unchecked (`"verified": "none"`, `UNCHECKED`
  in `ep.py run`'s summary) -- their correctness comes from `test_op.py`.
  `bench_ep.py` defaults to `COMB_MODE=push` (the gfx125x path): set
  `COMB_MODE=pull` (gather) or `scatter`, and `BACKENDS`.

## Correctness checks

`test_op.py` knobs (environment; one run can hold several SWEEP points).
`ep.py gate` runs a fixed set of them on both backends.

| knob | does |
|---|---|
| `MORI_V2_KERNEL_BACKEND` | backend under test |
| `DTYPE`, `COMBINE`, `QUANT`, `INSCALE` | dtype, gather/scatter, combine quant type, input magnitude (200 and 0.001 hit both ends of a scale rule) |
| `SPREAD=n` | scales each 32-element group by 2^u, u in [-n, n]: a scale applied to the wrong group fails |
| `MAXRECV` | recv cap: drops past it; checks `total_recv = min(demand, cap)`, kept slots vs reverse maps, combine and weight fold over kept PEs |
| `REPLAY` | zeroes the received rows, replays the handle, requires every row, weight, id and scale back |
| `FRESH` | copies received rows and the reverse map in-stream right behind dispatch; they must equal the post-barrier views |
| `REROUTE=n` | n more rounds of new routing per point, `local_expert_count` read straight after dispatch |
| `RAGGED`, `NOSELF`, `TOPK`, `HIDDEN`, `SCALE_DIM`, `STDMOE`, `SWEEP` | ragged ranks (some send nothing), no self-routing, topk 9, a partial last vector step (hidden 2304), per-token scales, StdMoE |

Result lines are `# OP-<check> ct=<n>: PASS|FAIL`; a quantized combine also
prints `rel_l2` and fails above 5% (fp8) or 15% (fp4). The pytest suite
(`test_dispatch_combine_v2_intranode.py`) runs its cases in one launch;
`test_routing_snapshot.py`, `test_graph_capture.py` and `test_op_lifecycle.py`
cover handles, capture and plan cleanup.

Traps in writing these checks:
- **Expectations from the kernel's own output prove nothing.** Without a cap,
  compute U[t] (unique destination PEs) and LEC from the expert ids, and check
  `total_recv` against the demand from every rank's routing; decode the dest
  map only under a cap.
- **Reading arena views after `comm.barrier()` in a loop races the next
  dispatch** of a faster rank. Snapshot before the barrier.
- **A check that passes on the old code shows nothing.** Run it on the code
  before the change, or break the kernel on purpose (read group 0's scale
  everywhere, skip the replay writes) and watch it fail.
- **fp4 needs an L2 bound**, not `allclose`.

## Tuning tables

HIP (`hip_tuning_configs.py`), composed per call by `lookup()`:
- dispatch half: the `IntraNodeV2` CSV (`tuning_configs/<arch>_<model>_IntraNodeV2_ep8.csv`)
  first, else `_DISPATCH_TABLE`;
- combine half: the CSV for an unquantized gather, `_SCATTER_COMBINE_TABLE`
  for a scatter (quantized or not), else `_COMBINE_TABLE`, else the
  single-shot default;
- a row is `(world, hidden, topk, experts_per_rank | None) -> ((max_tok | None,
  block, warp), ...)`, ascending; `None` experts means "measured not to matter".

FlyDSL (`tuning_configs.py`): a per-model single-shot default plus per-shape
`(max_tok, disp_block, disp_warp, comb_block, comb_warp)` schedules per dtype;
`_QUANT_COMBINE` gives the quantized scatter its own combine buckets. The
unquantized FlyDSL scatter takes one geometry for every call.

Sweep it with `ab.py` arms that set `CBN`/`CWPB` or `DBN`/`DWPB` (the first
arm without), under the agent's step 10 rules. The op read the row when
`cfg.schedule`, or `hip_tuning_configs.lookup(...)` on the box, says so.
