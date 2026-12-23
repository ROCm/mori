#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Interleaved A/B of benchmark commands, ending in a keep / reject verdict.

    ab.py --rounds 3 --out runs/ab-c4 \\
        --arm split='torchrun ... bench_gemm_ag.py --mode split-sdma ...' \\
        --arm c4='torchrun ... bench_gemm_ag.py --mode fused-sdma --chunks 4 ...'

    ab.py --rounds 3 --out runs/ep-unroll --key m --select base:mode=graph \\
        --arm base='torchrun ... bench_ep.py' --arm unroll4='UNROLL=4 torchrun ... bench_ep.py'

The first arm is the baseline. Each round runs every arm once through run.sh,
the starting arm rotated per round, so drift does not favour one arm. Results
are read by results.py, so a fused-op bench, the EP v2 bench and a bench that
writes MORI_PERF_OUT all work.

- --select ARM:KEY=VALUE keeps the matching results of an arm (a bench that
  prints a row per mode). Give it without ARM: to apply to every arm.
- --key FIELD splits a run into points, e.g. --key m for the EP bench's token
  counts: each point is compared and judged on its own. Without --key a run
  must leave exactly one result.
- --metric is a result field, or fields joined by +, e.g.
  dispatch_lat_us+combine_lat_us. Default: max_rank_time_us, else us (the max
  over ranks in mori's cco benches), else pair_us (EP: dispatch + combine).
  Lower is better.

Results are paired by arm, round and point, never by position. The noise band and
the verdict are verdict.py's, shared by every harness tool that times arms, so one pair
of numbers cannot be a regression here and a tie there: keep a candidate only if it
is faster by more than max(1%, the spread across rounds of both arms) and faster
in every round; with a margin under twice that and fewer than 5 rounds, run 5;
within it, reject; slower by more than it, `slower`, so a regression never reads
as "no change". Any failed run makes the verdict `incomplete` and the exit code 1.
Every run is a line in OUT/runs.jsonl with its values and log, and the verdict per
point is OUT/summary.json.
"""

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("max_rank_time_us", "us", "pair_us")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


results = _sibling("results")
_verdict = _sibling("verdict")
spread, verdict = _verdict.spread, _verdict.verdict
NOISE_FLOOR = _verdict.NOISE_FLOOR


def parse_arms(specs):
    arms = {}
    for s in specs:
        name, sep, cmd = s.partition("=")
        if not sep or not name or not cmd:
            raise SystemExit(f"ab.py: --arm wants NAME='COMMAND', got {s!r}")
        if name in arms:
            raise SystemExit(f"ab.py: arm {name!r} given twice")
        arms[name] = cmd
    if len(arms) < 2:
        raise SystemExit("ab.py: give a baseline arm and at least one candidate")
    return arms


def parse_selects(specs, arms):
    sel = {a: {} for a in arms}
    for s in specs:
        head, sep, val = s.rpartition("=")
        arm, colon, key = head.rpartition(":")
        if not sep or not key or (colon and arm not in sel):
            raise SystemExit(f"ab.py: --select wants [ARM:]KEY=VALUE, got {s!r}")
        for a in [arm] if colon else arms:
            sel[a][key] = val
    return sel


def value(rec, metric):
    """The record's metric, or None; a + b sums fields."""
    keys = metric.split("+") if metric else None
    if keys:
        vals = [rec.get(k.strip()) for k in keys]
        return (
            float(sum(vals)) if all(isinstance(v, (int, float)) for v in vals) else None
        )
    for k in METRICS:
        if isinstance(rec.get(k), (int, float)):
            return float(rec[k])
    return None


def points(records, select, keys, metric):
    """{point: value} for one run, or a reason it cannot be read."""
    kept = [r for r in records if all(str(r.get(k)) == v for k, v in select.items())]
    out = {}
    for r in kept:
        p = tuple(str(r.get(k)) for k in keys)
        if p in out:
            return (
                None,
                f"two results for point {dict(zip(keys, p)) or 'the run'}; add --select or --key",
            )
        v = value(r, metric)
        if v is None:
            return (
                None,
                f"no numeric {metric or '/'.join(METRICS)} in {dict(zip(keys, p)) or 'the result'}",
            )
        out[p] = v
    if not out:
        return None, f"no result matches {select or 'the run'}"
    return out, ""


def run_once(cmd, log, timeout):
    p = subprocess.run(
        [
            str(HERE / "run.sh"),
            "--timeout",
            str(timeout),
            "--log",
            str(log),
            "--",
            "bash",
            "-c",
            cmd,
        ],
        capture_output=True,
        text=True,
    )
    return (
        p.returncode == 0,
        (p.stdout.strip().splitlines() or ["RUN FAIL no output"])[-1],
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        help="NAME='COMMAND'; the first is the baseline",
    )
    ap.add_argument(
        "--select",
        action="append",
        default=[],
        help="[ARM:]KEY=VALUE, keep matching results",
    )
    ap.add_argument(
        "--key",
        action="append",
        default=[],
        help="result field that names a point, e.g. m",
    )
    ap.add_argument("--metric", help="field, or fields joined by +; lower is better")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per run")
    ap.add_argument("--out", type=Path, default=Path("runs/ab"))
    ap.add_argument(
        "--json", action="store_true", help="also print the summary as JSON"
    )
    a = ap.parse_args(argv)
    if a.rounds < 1:
        ap.error("--rounds must be positive")
    arms = parse_arms(a.arm)
    sel = parse_selects(a.select, arms)
    names = list(arms)
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        ap.error(f"output directory is not empty: {a.out}; choose a new --out")
    per = {
        n: {} for n in names
    }  # arm -> round -> {point: value}, or None when the run failed
    with open(a.out / "runs.jsonl", "x") as jl:
        for r in range(1, a.rounds + 1):
            k = (r - 1) % len(names)
            for n in names[k:] + names[:k]:
                log = a.out / f"r{r}-{n}.log"
                ok, line = run_once(arms[n], log, a.timeout)
                vals, why = (None, line)
                if ok:
                    vals, why = points(
                        results.read(log, f"{log}.perf.jsonl"), sel[n], a.key, a.metric
                    )
                per[n][r] = vals
                rec = {
                    "round": r,
                    "arm": n,
                    "ok": vals is not None,
                    "detail": why,
                    "log": str(log),
                }
                rec["values"] = {"/".join(p) or "-": v for p, v in (vals or {}).items()}
                jl.write(json.dumps(rec) + "\n")
                jl.flush()
                shown = ", ".join(f"{v:.2f}" for v in (vals or {}).values())
                print(
                    f"round {r} {n:>12}: {shown if vals else 'FAILED (' + why + ')'}",
                    flush=True,
                )

    base = names[0]

    def order(p):  # numeric fields sort as numbers: m=64 before m=2048
        return tuple(
            (
                (0, float(x), "")
                if x.replace(".", "", 1).lstrip("-").isdigit()
                else (1, 0.0, x)
            )
            for x in p
        )

    pts = sorted(
        {p for rs in per.values() for vs in rs.values() if vs for p in vs}, key=order
    )
    if not pts:
        print("\nno run could be read; the reasons are above and in runs.jsonl")
    summary = {"baseline": base, "keys": a.key, "points": {}}
    if pts:
        print(f"\n{'point':>14} {'arm':>12} {'median':>10} {'spread':>7}  verdict")
    for p in pts:
        label = ",".join(f"{k}={v}" for k, v in zip(a.key, p)) or "-"
        summary["points"][label] = {}
        series = {
            n: {r: (vs.get(p) if vs is not None else None) for r, vs in per[n].items()}
            for n in names
        }
        for n in names:
            got = [v for v in series[n].values() if v is not None]
            if n == base:
                v, why, info = "baseline", "", {}
            else:
                v, why, info = verdict(series[base], series[n])
            med = statistics.median(got) if got else None
            summary["points"][label][n] = {
                "median": med,
                "spread": spread(got) if got else None,
                "verdict": v,
                "reason": why,
                **info,
            }
            stat = f"{med:>10.2f} {spread(got):>6.1%}" if got else f"{'-':>10} {'-':>7}"
            print(f"{label:>14} {n:>12} {stat}  {v}{': ' + why if why else ''}")
    if len(pts) > 1:
        for n in names[1:]:
            vs = {lab: d[n]["verdict"] for lab, d in summary["points"].items()}
            kinds = sorted(set(vs.values()))
            print(
                f"{n}: "
                + (
                    f"{kinds[0]} at every point"
                    if len(kinds) == 1
                    else "mixed: "
                    + "; ".join(
                        f"{k} at {', '.join(lab for lab, x in vs.items() if x == k)}"
                        for k in kinds
                    )
                )
            )
    # OUT/summary.json beside the logs: a verifier reads the verdicts from a file rather
    # than by parsing stdout.
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if a.json:
        print(json.dumps(summary, indent=1))
    failed = any(
        vs is None or len(vs) != len(pts) for rs in per.values() for vs in rs.values()
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
