---
name: kernel-agent-report
description: >-
  Keep a kernel agent's task report as a markdown file that follows the
  agent's own workflow while it works and closes with a conclusion: the
  verdict, where the next attempt should start, what not to retry, what is
  still open, and the insights the task produced. Use at the start of any
  kernel task with several steps or GPU runs (cco-fusion, ep-kernel) and keep
  it current to the end. Not for the design itself, nor for the agent's own
  records (goal, decisions, manifest), which the report links to.
---

# Kernel agent report

A subagent runs detached; its report is how a person follows it and how the
next attempt starts. The report follows your agent's workflow and adds no
steps, checks or verdicts of its own. It is worth what its **Conclusion**
says to do next and what it teaches.

**Where:** the path the prompt names; else `report.md` in your agent's
records directory, if it keeps one; else `.claude/agent-report/<op>-<topic>.md`
in the checkout you work in (git ignores it), with saved run output beside it
in `<op>-<topic>/`. One file per task; reuse it if the task is resumed.

**Give the path while you run.** Create the report before the first step,
then print its absolute path and how to follow it:

```
Report: /abs/path/.claude/agent-report/gemm_ar-m2048.md
Follow: watch -n 10 cat /abs/path/.claude/agent-report/gemm_ar-m2048.md
```

Repeat the `Report:` line at the start of every reply to the person. A
subagent's output may not be seen until it ends, so whoever launches one
picks the path, names it in the prompt, and gives the person the two lines
at launch.

## Follow your agent's workflow

Take the report's structure from your agent's definition:

- **Stages** are the workflow's steps, by the agent's names and in its order,
  for the mode you run in (`cco-fusion`: its seven steps; `ep-kernel`: the
  steps of `optimize`, `port`, `verify` or `triage`).
- A step range the workflow repeats (one hypothesis per pass) is not new
  stages: each pass is a row in **Results**, and the stage line says which
  pass is running.
- **Contract**: the task's inputs as the agent defines them. If the agent
  writes them to a file (`goal.md`), link it, do not copy it.
- **Results**: a row per candidate, and per point when the measurement judges
  each point on its own (`ab.py --key m`). The verdict is in the words of the
  agent's decision step or tool (`keep`, `reject`, `slower`, `more-rounds`, `mixed`;
  `accept`, `slower`, `fails-correctness`). A mode with no candidates puts
  what it measures there instead (triage: the failure rate per tree).
- **Evidence**: the agent's own run records (its `runs/`, an `ab.py --out`
  directory) are the evidence; link them.

```markdown
---
op: <op>
arch: <arch>
topic: <the objective in a line>
agent: <agent>
mode: <the agent's mode, if it has modes>
status: running
outcome:
started: 2026-11-19T10:00Z
updated: 2026-11-19T10:40Z
---
# <the question the task answers>

## Now
<what runs or is awaited: the command, its log, round 2/5>

## Contract
<the agent's inputs, or a link to the file it wrote them to>

## Stages
1. [x] <step 1, the agent's name for it>
   - <the deciding number first, one line> [evidence](<link>)
2. [>] <step 2>
3. [ ] <step 3>

## Results
| candidate | point | against the baseline | verdict | evidence |
|---|---|---|---|---|

## Log
- 10:40Z <event, its number> [evidence](<link>)

## Conclusion
```

The header is YAML: `updated` is the time of the last rewrite, so an old
value shows a stalled agent; `status` is `running`, `blocked`, `done` or
`abandoned`; `outcome` is set when the task ends, as the agent's final
verdict for the mode (cco-fusion `keep` or `reject`; ep-kernel verify
`accept`, triage the failure class), or `none`. Stages are marked `[ ]` not
started, `[>]` in progress (one at a time), `[x]` done, `[!]` blocked, `[-]`
skipped (say why for the last two), each with a one-line summary, the
deciding number first. Log lines start `- HH:MMZ`, from `date -u +%H:%MZ`,
newest last.

## The Conclusion

Write it when the task ends, `done` or `abandoned`; an abandoned task needs
it most. Every part must point somewhere:

- **Verdict**: one sentence with the number and its evidence.
- **Start here next time**: at most three items, ranked. Each is an action the
  next attempt can run: what to do, why (with evidence), the gain expected or
  the question it settles, and where to start from (branch, switches,
  command). Never "look into performance": name the op, shape or mechanism.
  If the task was abandoned, the first item is what blocked it.
- **Do not retry**: each dead end with its number, its premise, and the
  condition under which retrying would make sense.
- **Open questions**: each with the measurement that would answer it.
- **Insights**: what the results mean beyond this task, at the level of the
  mechanism: why a candidate won or lost. Say whether each is measured or
  inferred, and which rule of your agent's design it supports or
  contradicts. Raise a contradiction to the person: it may change the agent.
- **Learned**: the new measured facts, each with its number and evidence,
  written here in the report; then also copy them into the lasting record
  your agent names (cco-fusion: the op's `README.md`; ep-kernel: back to the
  caller, for its knowledge skill).

When the task ends, finish your reply to the person with the Conclusion and
the report's path.

A cco-fusion task that compared fused-sdma with split-sdma for gemm_ar at
M=2048 (numbers illustrative):

```markdown
## Conclusion

### Verdict
Neither candidate beats split-sdma at M=2048: A is 1.2% slower and B within
the 1.0% noise, over 5 rounds; the bound was 4.0%. Nothing is kept.

### Start here next time
1. Take the bound at M=4096 and M=8192 before any design: at M=2048 the grid
   is one workgroup round and the bound only 4.0%. Where the bound clears the
   noise by 2x, rerun A there: branch abc1234, switch A on,
   `bench_gemm_ar.py --mode fused-sdma -m 4096`.
2. Keep split-sdma below that M, and fit the crossover on M=2048..8192.

### Do not retry
- B, one chunk per destination: +0.3%, within the noise [ab](gemm_ar-m2048/ab/runs.jsonl).
  Premise: a single workgroup round. Retry only with two rounds or more.

### Open questions
- Is A's +1.2% its smaller tile's GEMM time or its extra puts? A gemm-only run
  of A's tile settles it.

### Insights
- At one workgroup round fusion has almost nothing to hide the transfer
  behind: the bound (4.0%) is all it could win, and both candidates spent
  about that on their own overhead. Supports cco-fusion's "Fuse only when the other side
  can hide the transfer" rule (at least two workgroup rounds). Measured: the bound, A and B.
- Buying a second round with a smaller tile costs GEMM efficiency, and at
  this M the trade lost. Inferred: A's gemm-only time was not measured.

### Learned
- gemm_ar M=2048, 8 ranks, gfx950: split-sdma 302.0 us, gemm-only 290.0 us
  [bound](gemm_ar-m2048/bound.log); fused A +1.2%, B +0.3% against split over
  5 rounds, noise 1.0% [ab](gemm_ar-m2048/ab/runs.jsonl). Copied into
  gemm_ar's README.
```

## Evidence

A measured number links to the file it was read from, relative to the
report: the agent's run records, or output saved with `| tee` into the
report's directory. A claim with no file behind it says `(inferred)`. The
evidence stays on this machine, so the Conclusion's numbers are written out,
not only linked.

## Update on every change of state

Rewrite the report, and its `updated` time, the moment its state changes:

| event | what changes |
|---|---|
| a step starts | its mark to `[>]`; **Now** says what it does |
| a run starts | **Now**: the command, its log, what it waits for |
| a round or result lands | **Now**: progress (round 3/5); **Log**: the number |
| a candidate is decided | **Results**: its row and verdict; **Log** |
| a step ends | its mark to `[x]` and its one-line summary |
| blocked, or back to the caller | `[!]`, `status: blocked`, **Now** says why |
| the task ends | `status`, `outcome`, the Conclusion |

A long run must not hide its rounds: run anything over 5 minutes in the
background, its output in the evidence directory, and wait in steps of at
most 10 minutes, recording each new round as it lands:

```bash
nohup CMD > LOG 2>&1 & echo $!     # once; note the PID
timeout 600 tail --pid=PID -f /dev/null; echo $?; tail -n 3 LOG
```

`124` means it still runs, `0` that it ended. Every run has a time limit,
so a stuck one ends by itself:

- the shared harness's `ab.py` limits each of its runs (`--timeout`); for
  `ep.py run` arms the timeout also clears the ranks on other nodes, which
  killing it yourself can leave holding GPUs. Read its progress from
  `OUT/runs.jsonl`, a line per run;
- any other command runs under `timeout -k 15 <seconds>`.

A run still alive past its limit: mark it blocked and return.
