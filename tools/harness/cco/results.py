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
"""Read a benchmark run's results, whichever of mori's formats it printed.

    results.py LOG [--perf FILE] [--count]

Three formats, each read into flat records with an `ok` field:

- `RESULT_JSON {...}` lines: the cco and fused-op benches. Not ok when
  `"validated": false`.
- `{"name": ..., "rows": [...]}` lines: aiter's JSON table, printed by the EP v2
  bench (`bench_ep.py`), one row per point. Not ok when a row has `err_msg`.
- a JSONL file of `{"category", "params", "metrics"}` records written to
  `MORI_PERF_OUT` (`tests/python/perf_report.py`, the EP v1 bench and the
  nightly). `params` and `metrics` are merged into one record.

--count prints `<records> <failed>`; otherwise one JSON record per line.
"""

import argparse
import json
import sys
from pathlib import Path


def _lines(path):
    p = Path(path)
    return p.read_text(errors="replace").splitlines() if p.is_file() else []


def read(log, perf=None):
    out = []
    for ln in _lines(log):
        if ln.startswith("RESULT_JSON "):
            try:
                r = json.loads(ln[len("RESULT_JSON ") :])
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(dict(r, ok=r.get("validated") is not False))
        elif ln.startswith("{") and '"rows"' in ln:
            try:
                t = json.loads(ln)
            except ValueError:
                continue
            for row in t.get("rows", []) if isinstance(t, dict) else []:
                if isinstance(row, dict):
                    out.append(dict(row, ok=not row.get("err_msg")))
    for ln in _lines(perf) if perf else []:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and "metrics" in r:
            out.append(
                {
                    **r.get("params", {}),
                    **r["metrics"],
                    "category": r.get("category"),
                    "ok": True,
                }
            )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--perf", help="the MORI_PERF_OUT file of the run")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args(argv)
    recs = read(a.log, a.perf)
    if a.count:
        print(len(recs), sum(not r["ok"] for r in recs))
    else:
        for r in recs:
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
