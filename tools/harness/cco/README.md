# tools/harness/cco

The measurement core: scripts that make a number trustworthy or refuse it, used by every
kernel agent working on mori's fused ops and on EP (`tools/harness/ep` builds the EP trees
and launches the runs; these time and judge them). They need nothing beyond bash, Python 3
and the benches already in the repository.

**Two architectures:** gfx950 (MI355X) and gfx942 (MI300X, MI308X). `preflight.py --arch`
takes the architecture, and the facts come from that architecture's file in the
`kernel-roofline-model` skill.

## The measurement core

| step | script | what it guarantees |
|---|---|---|
| GPU hygiene, before any run | `preflight.py` | the GPUs are the expected architecture and no other process holds memory on them (`--gpus` narrows this to the ones the run uses); for SDMA work, mori was built with SDMA and `MORI_ENABLE_SDMA=1` |
| one run | `run.sh` | the run passes only on exit 0, at least one result, and no failed result; a timeout kills only this run's process group |
| measure and decide | `ab.py` | rounds interleaved with a rotated start, results paired by arm, round and point, and a verdict per point |
| the band and the words | `verdict.py` | one noise band and one verdict table for every tool that times arms |
| (read by `ab.py`) | `results.py` | reads the results of any of mori's bench formats |
| correctness across runs | `bitexact.py` | the per-rank output hashes (`OUTHASH <tag> rank=<r> <hex>`) of every run equal the reference run's |
| after a kernel change | `isa_check.py` | the rules on a `*_final_isa.s` (no spill, no cache op in a loop, the K loop against a communication-off build); `--counts` also writes the per-tile `counts.json` the `kernel-roofline-model` skill prices a change with |

### The bench formats

| bench | prints | a failed result |
|---|---|---|
| fused ops and cco (`benchmark/cco/flydsl/*`) | `RESULT_JSON {...}` lines | `"validated": false` |
| EP v2 (`tests/python/ops/dispatch_combine_v2/bench_ep.py`) | one `{"name": ..., "rows": [...]}` line, a row per mode and token count | a row with `err_msg` |
| EP v1 and the nightly (`tests/python/perf_report.py`) | `{"category", "params", "metrics"}` records to `MORI_PERF_OUT` | — |

`run.sh` sets `MORI_PERF_OUT` to `LOG.perf.jsonl` for every run, so a bench that records
perf data is read without changes.

### The verdict

The first arm is the baseline; lower is better. Per round and point,
`candidate / baseline - 1`, then:

| verdict | when |
|---|---|
| `keep` | median gain exceeds the noise, and faster in every round |
| `more-rounds` | faster everywhere, but by under twice the noise, with fewer than 5 rounds |
| `reject` | within the noise: no measured difference |
| `slower` | slower by more than the noise |
| `inconclusive` | faster in some rounds and not others, or fewer than 3 rounds |
| `incomplete` | a run failed: fix it first; `ab.py` exits 1 |

Noise is max(1%, the spread across rounds of either arm), where spread is
(max - min) / median. A GPU node does not hold still below the 1% floor, so no tool calls
a smaller difference real.

`reject` and `slower` both mean the candidate is not kept; only `slower` is a regression,
which a check that the default path did not change must fail on. A candidate that wins at
some sizes and loses at others is kept behind a threshold, or not at all; the verdict per
point is what decides it.

An EP run reports a verdict per point and a line per candidate, for example
(numbers made up for the example, output real):

```
         point          arm     median  spread  verdict
          m=64         base     100.00   2.0%  baseline
          m=64          new      90.00   2.2%  keep: -10.0%, faster in every round, noise 2.2%
        m=2048         base     900.00   0.8%  baseline
        m=2048          new     950.00   0.2%  slower: +5.6% (noise 1.0%)
new: mixed: keep at m=64; slower at m=2048
```

### Examples

```bash
H=tools/harness/cco

# fused op, one result per run
MORI_ENABLE_SDMA=1 $H/preflight.py --arch gfx950 --gpus 0-7
$H/ab.py --rounds 3 --out runs/gemm_ag-c4 \
  --arm split="torchrun --nproc_per_node=8 benchmark/cco/flydsl/gemm_ag/bench_gemm_ag.py --mode split-sdma -m 4096" \
  --arm c4="torchrun --nproc_per_node=8 benchmark/cco/flydsl/gemm_ag/bench_gemm_ag.py --mode fused-sdma -m 4096 --chunks 4"

# EP v2: a point per token count, graph timings only
$H/ab.py --rounds 3 --out runs/ep-change --key m --select mode=graph \
  --arm base="torchrun --nproc_per_node=8 tests/python/ops/dispatch_combine_v2/bench_ep.py" \
  --arm new="MY_SWITCH=1 torchrun --nproc_per_node=8 tests/python/ops/dispatch_combine_v2/bench_ep.py"

# EP v1: perf records, dispatch + combine latency
$H/preflight.py --arch gfx942 --no-sdma
$H/ab.py --rounds 3 --out runs/ep1 --key max_tokens --metric dispatch_lat_us+combine_lat_us \
  --arm base="..." --arm new="..."
```

### Notes

- **Metric**: `--metric FIELD` or `FIELD+FIELD`; by default `max_rank_time_us`, else `us`
  (both the max over ranks in the cco benches), else `pair_us` (EP v2: dispatch + combine).
- **Several results per run**: `--select [ARM:]KEY=VALUE` keeps the matching ones and
  `--key FIELD` names the points; after both, each point must have exactly one result, or
  the run is counted as failed with the reason.
- **Multi-node EP**: the arm command is whatever launches the job across the nodes;
  `run.sh` judges its exit code and output, and its timeout kills the local process group
  that launched it.
- **preflight** reads the SDMA build flag that `setup.py` bakes into
  `mori/cco/device/_build_flags.py`, not the `BUILD_CCO_SDMA` variable, which changes only
  the device JIT. Run it in the job's environment; `--no-sdma` skips the SDMA checks for
  EP v1 and RDMA-only work.
- **Records**: use a new or empty `--out` for each campaign. Every run is a line in `OUT/runs.jsonl`
  with its values, reason and log; each log is `OUT/r<round>-<arm>.log`. A reported point missing from
  any other arm or round makes the campaign incomplete and exits nonzero.

## The ISA and bound tools

| File | Run by | Purpose |
|---|---|---|
| `isa_check.py` | the cco-fusion agent, after every kernel change | the ISA check on a FlyDSL `*_final_isa.s`; `--counts` also writes the roofline model's `counts.json` |
| `bound_latency.py` | the cco-fusion agent, at the bound step | decode-size bounds and the hardware floor `T_hw` |

Each script's docstring has its options and what it guarantees.

```bash
python3 tools/harness/cco/isa_check.py <dump> [--baseline <previous same-path or comm-off dump>] [--json report.json] \
    [--counts counts.json]
python3 tools/harness/cco/bound_latency.py <probe.json> [--out-md bounds.md]
```
