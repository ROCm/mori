# EP harness

`ep.py` builds EPv2 dispatch/combine trees and launches the runs on one 8-GPU
box (intranode) or a cluster (internode); the shared `tools/harness/cco` times
them (`ab.py`) and checks the GPUs (`preflight.py`). One machine file
(`machines.example.env`, named by `EP_MACHINES`) holds every machine detail.
Every run, build, clone and sync takes `EP_LOCK`, so campaigns started from
several shells interleave and never overlap: queue one by starting it.

## What is known, and where

This directory holds the tools. What they have measured is in one skill,
`.claude/skills/ep-knowledge/`, a file per topic — the `ep-kernel` agent
routes to them by scope and mode, and a person can read one directly:

| File | Read it when |
|---|---|
| `intranode.md` | judging a number, a tuning row or a `test_op.py` check on one 8-GPU box |
| `internode.md` | the same across nodes: phases, the breakdown, the wire bound, `levers-internode.md`, `tools/` |
| `triage.md` | wrong data, a hang or `NO RESULT`, or rounds far slower than the rest |
| `hip-features.md` | adding or reviewing a feature in the HIP intranode backend |

## Steps the ep-kernel agent names

| step | command |
|---|---|
| free | `ep.py status` (the shared `preflight.py` on every node) |
| build | `ep.py build <worktree> <tree>`: copies changed files by content (never by mtime), compiles for `EP_ARCH` |
| variant | `ep.py clone base exp1`, then `ep.py sync <worktree> exp1` (device-side changes; src/ and include/ also land in `_jit-sources`) |
| compile check | `ep.py kcheck <repo> <tu.hip>` with `KCHECK_BASE=<base repo>`, `KCHECK_ISA=1` to diff a switch's two settings; `ep.py kcheck --example` prints a TU |
| quick gate | `ep.py gate <tree> quick` |
| full gate | `ep.py gate <tree> full`, and on one box `ep.py gate <tree> suite` |
| soak | `ep.py soak <rounds> <loops> base:128:v2_ll exp1:128:v2_ll ...` (several nodes) |
| A/B | `ab.py --key m --arm base="ep.py run --tokens ... base '' bench" --arm new="ep.py run --tokens ... exp1 '' bench"` |
| ceiling | an A/B arm with `MORI_JIT_EXTRA_FLAGS=-DMORI_EXP_NO_<X>`; one box also `CHECK=0`; several nodes also `MORI_EP_BENCH_NO_CHECK=1`, which main's internode test does not have yet (`ep.py` refuses the run) |
| breakdown | `ep.py run --prof ...` (per kernel and gaps); `--nic` for NIC counter deltas |
| sweep | `ab.py` arms that differ in geometry env (one box `CBN`/`CWPB`/`DBN`/`DWPB`; several `MORI_EP_COMB_GEOM`/`MORI_EP_DISP_GEOM`) |
| row | edit the tuning table and bench again without overrides |
| stalls | `ep.py summary <ab.py --out dir>` re-judges with rounds over 1.08x the arm's fastest dropped; a candidate with more stalled rounds cannot be kept |

## `ep.py run`

`ep.py run [--tokens 4,128] [--prof] [--nic] <tree> "<K=V ...>" bench|test|stress|pytest [args]`

- **One box.** `bench` runs `bench_ep.py` in graph mode and passes its JSON
  table through. `test` runs `test_op.py`. The shape comes from `EP_SHAPE`
  (env knobs); `--tokens` sets `SWEEP`.
- **Several nodes.** `bench`/`test`/`stress` run
  `test_dispatch_combine_v2_internode.py --cmd <kind>` on every node with
  `EP_SHAPE` (test arguments) and `args`. `--tokens` launches once per count.
  Each launch prints one `RESULT_JSON` line:
  - bench: `m`, `pair_us`, `dispatch_us`, `combine_us`, `unchecked`;
  - test: `pass`, `fail`;
  - stress: `stress`.
- **Every run** gets its own `PYTHONPATH` and `MORI_JIT_CACHE_DIR`.
  `MORI_JIT_EXTRA_FLAGS` may list flags separated by commas.
- **Output and exit.** The last line is a summary: `T=.. D=.. C=..`,
  `pass= fail= [rel_l2<=]`, a STRESS or pytest line, `LAUNCH FAILED` with per-node
  exit codes, or `NO RESULT` with log tails. A run exits 0 only when all nodes and
  the checks pass. `soak` reports all cases and exits nonzero if any fail or have no result.
  DIAG fingerprints print as `# n<r> ...`.
- **Timeouts.** A SIGTERM from `ab.py` clears only the active launch's ranks on its nodes.
- **Re-scoring.** `summary` requires a completed A/B output directory with no duplicate arm/round records.

## Examples

```bash
export EP_MACHINES=~/machines/mi355x.env
E=tools/harness/ep/ep.py A=tools/harness/cco
$E status && $E build ~/mori-wt base && $E clone base exp1
$E sync ~/mori-wt exp1                       # after a kernel edit
$E gate exp1 quick
$A/ab.py --rounds 3 --key m --select mode=graph --out runs/exp1 \
  --arm base="$E run --tokens 32,128,512,4096 base 'BACKENDS=hip COMB_MODE=pull' bench" \
  --arm new="$E run --tokens 32,128,512,4096 exp1 'BACKENDS=hip COMB_MODE=pull' bench"
$E run exp1 "MORI_V2_KERNEL_BACKEND=hip MAXRECV=1024 REPLAY=1" test

export EP_MACHINES=~/machines/cluster4.env    # several nodes
$A/ab.py --rounds 5 --key m --out runs/ll \
  --arm base="$E run --tokens 4,128 base '' bench --kernel-type v2_ll" \
  --arm new="$E run --tokens 4,128 exp1 '' bench --kernel-type v2_ll"
$E summary runs/ll
$E soak 500 3 base:128:v2_ll exp1:128:v2_ll
```
