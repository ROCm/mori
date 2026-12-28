---
name: kernel-roofline-model
description: >-
  Math model for GPU kernel performance on AMD Instinct GPUs, for any kernel op (GEMM, fused compute-communication
  GEMM + AllReduce / ReduceScatter / All-to-All, MoE dispatch / combine, ...): multi-resource roofline from measured ceilings,
  the op as a loop nest (nodes, loops, dependency edges, handoffs, coupling) scheduled to a critical path, a tree
  breakdown (exposed vs hidden), the op's curve, directions enumerated as rewrites (shrink, pipeline, fuse) with
  "up to" gains and break-even conditions, and a ledger of predictions and unknowns that an optimisation agent's
  results are scored against. Holds the measured facts of each architecture (arch/: gfx950, gfx942, gfx1250), every
  one with an ID, a scope, a source and a label, plus the corrections log and the quantities still in conflict: cite
  a fact ID rather than quoting a number from memory. Use to model or predict kernel time, explain where the time
  goes, rank levers, find the headroom or the roofline, decide what to measure next, look up or add a measured
  number for an AMD Instinct GPU, or plan and score an optimisation round with a kernel agent (cco-fusion, or any
  agent that writes the formats below).
---

# Kernel roofline model

## The model (`model.py`; measured ceilings `R` and costs `COST` per architecture: `arch/<arch>.py`): a loop nest
```
Node   a leaf (work per resource, or t measured) or a composite (children + edges); `loop`, `body`, `unknown`
Loop   n items complete in waves of `par` (1 = continuously), one wave after another
Edge   src -> dst between siblings: map "all" (wait for all of src) | "same" (chunk i waits for chunk i) |
       f(i) (any order, e.g. the last tile of chunk i); handoff t (once), t_item (per chunk), hbm bytes, skew
couple {(a, b): (k_a, k_b)} on the parent: while a and b overlap (shared CUs), every wave but the first is k slower
       map "prev": wave i waits src wave i - 1 (loop-carried; scheduled per wave). Loop(whole=True): a tile is atomic
       on its worker, a partial last wave costs a full one. waves_shared composite (phases on the SAME waves, e.g. a
       tile's ticket / prologue / K loop / epilogue): they never overlap; lat = leading latency an earlier issue hides
       (hoist), lat_inner = per-step latency only a deeper prefetch inside the node hides
capacity  caps {vgpr, lds, waves, queues, ...: limit} on a composite (per shape); use = what a node occupies;
       over = measured cost of an overflow (spill reloads, lost occupancy). Space, not rate: never in the roofline
prices {probe: {"us", "over"}} = single-removal probes on a node (marginal, never summed)

RES    P_r(a) = min(a * p_unit, P_sat)               LEAF  T = max_r W_r / P_r(a) / eta + waves * alpha
SCHED  each composite schedules its children's waves by the edges; T = max(critical path, max_r load_r)
OP     T = T_fix + T_root        BOUND  max_r load_r        TILE  t = n_rt L_rt + bytes n_conc / P_hbm + q
```
Two nodes, map "same", c chunks reduce to PIPE `M (1-1/c) + S/c`; "all" maps to a sum. Every question is answered
one way: change the structure, re-schedule, compare. Closed forms for intuition (checked in `check.py`): **D1** a
node behind a c-chunk pipeline pays 1/c (`sensitivity()` gives it for any structure); **D2** shortening the critical
node by D pays `(1-1/c) min(D, T_k - M2) + D/c`; **D4** a trade (critical L -> L', other +tau) pays iff
`tau < L - L'/c - (1-1/c) G`; **D7** only bytes on the binding resource move the bound.

## Use (a worked example in `examples/`: read it when you build the first tree of a new op)
1. Describe the op as a loop nest: a node per kernel or phase, its work, its loop (tiles, chunks), the edges
   (what waits for what, at which grain, with which handoff); calibrate each node once from a same-config trace.
2. `op()`, `bound()`, `breakdown()`: model vs measured, the bound, the tree with exposed / hidden per node.
3. `headroom()` enumerates the rewrites, each "up to" a gain with its condition and the node's sensitivity:
   **shrink** a leaf to its roofline / a transport to the physical ceiling; **?** a sensitive leaf with no
   measured ceiling (measure its unknown first); **pipeline** an "all" edge (`pipeline()`: map "same", c chunks,
   down the chain) with the break-even slowdown k* of the node that now overlaps; **hoist** a loop-carried edge
   (`hoist()`: the next iteration starts early; on shared waves it hides only `lat`); **prefetch deeper** inside a
   node (its `lat_inner`); **fuse** two leaves across a handoff (`fuse()`); **capacity**: remove a priced overflow;
   each probe price on its own; a probe that also changes an overflow is **confounded** (prices nothing: price the
   overflow first); a node whose capacity is full gets "adds to it risks an overflow - measure first" on every lever. Other rewrites by hand: change a loop's n (chunks), an edge's map (order).
4. A concrete candidate: the agent counts the changed region (`counts.json`), `delta_tau` turns counts into a
   node-time range. `evaluate(root, R, {node: (lo, hi)}, noise, on=U)` returns the gain range and verdict.
   Build only on `clear gain`; reject `clear loss`. For `TOO CLOSE: measure U first`, measure U.
   After a kept change, re-derive (sensitivities move).
5. `curve()`: knees where the most exposed node changes - the shape to verify (slopes and knees over totals).
6. Price a cost only by a probe that removes it alone (its marginal worth), never by its share of a decomposition,
   and never assume it is hidden: whether other waves hide a stall depends on the shape (occupancy, free registers,
   buffering). Costs that are ~0 alone can be large together, and the same stall can be hidden at one tile size and
   fully exposed at another: price per shape.
7. Roofline at every level: a leaf's work lists every level its bytes pass (HBM, L2 -> CU, LDS read, LDS write) next
   to the math, each a measured ceiling in `R`; the bound is the max. A gap above the bound that a synthetic clone
   with the same opcode mix (loads, waits, barriers, MFMAs) also shows is coupling of the mix - structural, not a
   lever.

## What the model is for
**Direction, not magnitude.** Its job is to say where to look, what to measure first, which rewrite to try next and
when to stop. A gain is a band used only to rank and to decide "build" vs "measure first" (TOO CLOSE); it is not a
promise. Judge the model by its direction hit rate (`directions.jsonl`), not by how close a point estimate landed:
directions can hold while about half of the magnitude predictions are falsified.
**Stop** when the binding resource is a measured ceiling and every remaining gap item of the critical node is
priced alone and is below noise, needs a numerics or algorithm change, is a dependency floor, or was measured closed.

## Bookkeeping: what the model does not know (the task's `ledger/`)
A task's ledger is one directory: `predictions.jsonl`, `unknowns.jsonl`, `directions.jsonl` and
`results/round<N>.json`. `model.py score` reads `unknowns.jsonl` and `directions.jsonl` from the directory of the
predictions file it is given.
1. Every number is `measured`, `fitted: <data>` or `open`. A fitted number is evidence only on data it was not
   fitted on. Each fitted or open input is a line in `unknowns.jsonl` (what, range, status, used_by, measure).
2. Every prediction in `predictions.jsonl` lists `depends_on` (unknown ids; `[]` only if none). `model.py score`:
   in band + all measured = CONFIRMED; in band + any open = MATCHED (not proof); out of band = FALSIFIED.
3. Every `fog()` item and every miss becomes an unknown; it closes only by its own measurement.
4. Measure next: the open unknown behind the biggest direction (a "?" row or an overlap's k).
5. Every round adds one line to `directions.jsonl`: {"round", "direction", "kind": "build" | "measure", "outcome":
   "hit" | "miss" | "open", "evidence"}. A build is a hit if it is kept (faster, correct); a measurement is a hit if it
   decided the next direction. `model.py score` prints the hit rate.

## Loop with a kernel agent (cco-fusion, or any agent that writes these formats)
The model decides where to look; the agent changes code and measures. Neither does the other's part.
- Model, before any run: state -> breakdown -> headroom -> unknowns -> predictions with `depends_on`, and the
  candidate or probe to run (a probe removes one cost alone, to price it).
- Agent: builds or probes with its own checks (ISA, correctness, interleaved rounds, clean machine), and returns
  `results.json`, plus `counts.json` per arm when a code region changed.
- Model, after: `python3 model.py score <ledger>/predictions.jsonl <ledger>/results/round<N>.json --expect <id>`.
  Repeat `--expect` for each ID registered for the round; omit it only when scoring the whole ledger. The scorer exits
  nonzero for an incomplete round (`MISSING` or `UNSCORED`) or a falsified prediction. A falsified prediction becomes an
  unknown; add a model term only with a named mechanism and its own measurement.
- Rounds repeat (before -> agent -> after) until the Stop rule above. All state is in the ledger and the agent's
  own records, so a fresh agent resumes from them; the agent that holds this skill plays the model's part too, and
  registers each round's predictions before its first run.
Formats (the whole interface; any agent that writes them can join):
- `counts.json` (from the arm's ISA): `{"kernel", "arch", "region", "per_tile": {"n_rt", "bytes_hbm", "n_lds"},
  "isa": {...}}`.
- `results.json`: `[{"id", "machine", "stack", "measured": {<quantity>: value}, "clean_fast", "bit_exact"}]`, one
  entry per prediction it scores: `id` is that prediction's id and `<quantity>` its quantity (else UNSCORED, with why).
- prediction: `{"id", "quantity", "predicted", "band": [lo, hi], "arch", "depends_on", "falsified_if"}`;
  unknown: `{"id", "what", "range", "status", "used_by", "measure"}`.

## How far to trust it
Trust: the regime and its switches, lever ranking, break-even signs, composition of measured node times, slopes and
knees, coupled overlap with a measured k, totals of a calibrated op across sizes. Do not trust: a code change's
internal cost before a prototype and a trace; how a saving scales to other shapes until measured there; overlap of
nodes that share CUs with k = 1 (uncoupled; measure k); ceilings that are not per link or per unit; a match a
uniform scale factor could produce. Each op keeps its own evidence (model vs its measurements, documented misses),
as `examples/gemm_ar.py` does.

## Measurement rules
Graph replay for time, traces for the split; same-config inputs only. Shared GPUs: only runs with no other job on
the GPUs - outlier removal misses systematic contamination. Report per machine;
compare deltas; add a trace per arm instead of fitting several factors to a few totals.

## Facts: where every number comes from (`arch/`)
One record per architecture, and it is the only one: a design, a bound, a diagnosis or a review cites a fact ID
(`G950-SYNC-02`), never a number quoted from memory or from an agent's prose. `arch/<arch>.py` holds the machine-readable
ceilings and costs, each naming the fact it comes from; `arch/<arch>.md` holds the facts themselves and what a number
does not say.

| Label | Means |
|---|---|
| `measured` | Benchmarked, with the shape, dtype, ranks, node and commit stated in the source |
| `source-reported` | Stated by code, a comment or a document in this repository, not re-measured here |
| `inferred` | Derived from other facts or from reading code; not measured |
| `unverified` | Stated somewhere (an agent prompt, a PR description) with no source in this repository |

- **A fact does not transfer** across architectures, and often not across models or shapes. On DeepSeek-V4-Pro
  fusing is most of gemm_ar's gain; on V4.1-Flash it is the smallest of three effects (`G950-GAR-03`, `G950-GAR-05`).
- **Each fact states** its value, its scope (shape, dtype, ranks, node, commit, date where known), its source as
  `path:line` at a named commit, and its label. IDs are `G<arch digits>-<GROUP>-<NN>`; take the next one in the group.
- **A number that is not here** is either measured in the current task, with its run record, or labelled `inferred`.
  A fact from a task under way is added once the verifier has measured it, not from development runs.
- **Changing a fact:** never edit a value in place silently. Add an entry to `arch/corrections.md` with the old value,
  the new value and the evidence, then update the fact.
- **Two sources that disagree** go in `arch/open-conflicts.md` with the measurement that would settle them, and a bound
  that rests on one gives both values until it is made. A claim with no source in this repository lives there too and
  is used in nothing.
- **Sources in run records.** A source under `tools/kernel-loop/cases/`, `tools/cco/harness/probes/` or
  `tools/cco/harness/experiments/` (or on a named branch or commit) is a run record kept outside this repository (the path is where it was
  made, not this tree's `tools/harness/`): it says where the number was measured, and you cannot open it here. Facts measured in evaluation cases
  (`G950-SDMA-07`, `G950-SYNC-05`, `G950-GAR-08`, `-10` .. `-12`, `G950-DEC-*`, `G942-SDMA-04`, `G942-DEC-*`) are
  kept with those cases, not in these files; a number that depends on one is `inferred` here until you measure it.
- **Searching for a fact that is not here:** a negative result names the terms and the paths searched, and the commit.

## Files
`model.py` the model and `python3 model.py score` (a task's ledger vs results) · `arch/<arch>.py` (`gfx950`, `gfx942`) what is measured on that architecture, each value with its
source: the ceilings `R` (rates, the roofline), `COST` (fixed time per event in us: a node's `alpha`, an edge's
handoff, a probe's price), coupling factors, and `CAPS` (capacity); `None` = not measured · `arch/<arch>.md` that
architecture's facts, each with an ID, a scope and a source, and what the hardware does that a number does not say
(topology, caches and memory order, transports, ISA differences) · `arch/corrections.md` every change to a fact ·
`arch/open-conflicts.md` the quantities two records disagree on and the claims with no source · `arch/gfx1250.md`
nothing measured yet, and why gfx950 does not carry over · `check.py`
the model's self-test on toy trees, every rule vs its closed form, no op data (exit 1 on failure; run after any change
to `model.py`). The ledger (predictions, results, unknowns, directions) lives with each task, not in the skill.
`examples/` (read on demand, not needed to use the model): `gemm_ar.py` - one op end to end: the shape as a loop nest,
calibration from one trace, breakdown and directions, the tree before and after an optimisation (arms `fp8`, `c1r1`),
and its evidence section (model vs that op's measurements, documented misses). `python3 examples/gemm_ar.py`.
