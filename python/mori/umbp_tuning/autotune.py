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
"""Record and compare UMBP profiles and recommend pool rules with optimize.tune."""

from __future__ import annotations

import json
import re
import time
from typing import Callable, Iterable, Mapping, Sequence

from . import catalog as _catalog
from . import state
from .rules import IDLE_BUCKETS

_SERIES = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


# ---------------------------------------------------------------------------------------- a profile
def parse_page(text: str) -> dict:
    """A Prometheus page as {series: value}, the series as written (`name{label="v",...}`)."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        key, _, value = line.rpartition(" ")
        try:
            out[key.strip()] = float(value)
        except ValueError:
            continue
    return out


def record(
    read_state: Callable[[], str],
    read_page: Callable[[], str] | None,
    seconds: float,
    every_s: float,
    write: Callable[[str], object],
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], object] = time.sleep,
) -> int:
    """A profile, one line a sample ({"t", "state", "page"}), for `seconds`, one every `every_s`.
    read_state: the store's rule state as JSON text; read_page: its metrics page as text, or None.
    Returns the number of samples written. A failed read skips that sample."""
    n, until = 0, clock() + seconds
    while True:
        t = clock()
        try:
            st = json.loads(read_state())
            page = parse_page(read_page()) if read_page is not None else {}
        except Exception:  # noqa: BLE001 - the store did not answer this once
            st = None
        if st is not None:
            write(json.dumps({"t": t, "state": st, "page": page}) + "\n")
            n += 1
        if clock() + every_s > until:
            return n
        sleep(max(0.0, t + every_s - clock()))


def load(path: str, page_path: str | None = None) -> list:
    """The samples of a profile file, oldest first. Two layouts are read: one line a sample
    ({"t", "state", "page"}, what record() writes), and a log of states alone ({"t", "d"} a line)
    with, where `page_path` is given, a log of pages of the same shape beside it (each state
    takes the page read nearest to it)."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if rows and "state" in rows[0]:
        return sorted(rows, key=lambda r: r["t"])
    pages = (
        sorted(
            (json.loads(line) for line in open(page_path) if line.strip()),
            key=lambda r: r["t"],
        )
        if page_path
        else []
    )
    out = []
    for r in sorted(rows, key=lambda r: r["t"]):
        page = min(pages, key=lambda q: abs(q["t"] - r["t"]))["d"] if pages else {}
        out.append({"t": r["t"], "state": r["d"], "page": page})
    return out


# ------------------------------------------------------------------------------- a window's values
def _page_value(page: Mapping[str, float], key: str):
    """The value of catalog series `key` on a page whose series may carry more labels (a node's
    name): the sum of those that have every label of `key`; None where there is none."""
    name, _, rest = key.partition("{")
    want = dict(_SERIES.findall(rest))
    found = None
    for series, value in page.items():
        n, _, labels = series.partition("{")
        if n != name:
            continue
        have = dict(_SERIES.findall(labels))
        if all(have.get(k) == v for k, v in want.items()):
            found = (found or 0.0) + value
    return found


def window(cat, first: Mapping, last: Mapping) -> tuple:
    """(values, seconds): the catalogue's metrics over the window between two samples of a
    profile, as its `how` says (catalog.Metric). A rate whose counter is in neither sample is 0;
    one whose counter went down is None (the store restarted: the window cannot tell).
    """
    seconds = float(last["t"] - first["t"])
    flat = [{n: v for n, _, v in state.flat(s["state"])} for s in (first, last)]

    def raw(m, i):
        if m.source == _catalog.STATE:
            return flat[i].get(m.raw)
        return _page_value((first, last)[i]["page"], m.raw)

    def raw_den(m, i):
        if m.source == _catalog.STATE:
            return flat[i].get(m.den)
        return _page_value((first, last)[i]["page"], m.den)

    values: dict = {}
    for m in cat.metrics:
        if m.how == "last":
            values[m.name] = raw(m, 1)
        elif m.how == "rate":
            a, b = raw(m, 0) or 0.0, raw(m, 1)
            if b is None:
                values[m.name] = 0.0
            else:
                values[m.name] = (b - a) / seconds if b >= a and seconds > 0 else None
        elif m.how == "ratio":
            a, b = raw(m, 0) or 0.0, raw(m, 1)
            da, db = raw_den(m, 0) or 0.0, raw_den(m, 1)
            ok = b is not None and db is not None and db > da
            values[m.name] = (b - a) / (db - da) if ok else None
    for m in cat.metrics:  # the derived ones, once what they read is there
        if m.how == "fn":
            needs = [values.get(n) for n in m.needs]
            values[m.name] = None if None in needs else m.fn(values)
    return values, seconds


def pressured(samples: Sequence[Mapping], tiers: Sequence[str]) -> tuple | None:
    """(first, last) of the part of a profile in which the top tier was evicting: from the first
    sample that has it at its low watermark to the last sample. None where it never was (nothing
    was evicted: the counts say nothing of what the store would lose), or where the page tells
    no fill (then: the whole profile from its first class on)."""
    top = tiers[0]
    for i, s in enumerate(samples):
        used = _page_value(
            s["page"],
            _catalog.series("mori_umbp_client_capacity_used_bytes", tier=top),
        )
        cap = _page_value(
            s["page"],
            _catalog.series("mori_umbp_client_capacity_total_bytes", tier=top),
        )
        if used is None or not cap:
            if s["state"].get("pools") and not any(x["page"] for x in samples):
                return (s, samples[-1]) if s is not samples[-1] else None
            continue
        low = (state.marks(s["state"]).get(top) or (None, 0.9))[1]
        if used / cap >= low - 0.01:
            return (s, samples[-1]) if s is not samples[-1] else None
    return None


# ----------------------------------------------------------------------------------------- tune
def tune(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    **options,
) -> dict:
    """Recommend pool rules for a recorded profile. See optimize.tune for options."""
    from . import optimize

    return optimize.tune(samples, chain=chain, tiers=tiers, **options)


# -------------------------------------------------------------------------------------- compare
def outcome(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
) -> dict:
    """What the store did over the evicting part of a profile, a second: the keys it gave back
    (`reuses_per_s`), the puts of keys it had dropped (`lost_per_s`, where it counts them), the
    bytes put and stored, the bytes written to the SSD's device, and how long it lasted.
    """
    facts = state.facts(samples[-1]["state"], chain=chain, tiers=tiers)
    media = tuple(facts["umbp.tiers"])
    span = pressured(samples, media) if media else None
    if span is None:
        return {}
    first, last = span
    v, seconds = window(_catalog.catalog(facts), first, last)
    classes = [f"umbp.{p}.{t}" for p, tags in facts["umbp.pools"].items() for t in tags]

    def total(name):
        return sum(v.get(f"{c}.{name}") or 0.0 for c in classes)

    put = total("admitted_bytes_per_s")
    caps = [v.get(f"umbp.{t}.capacity_bytes") for t in media]
    return {
        "seconds": seconds,
        "reuses_per_s": sum(
            total(f"reuse_by_idle_per_s.{i}") for i in range(IDLE_BUCKETS)
        ),
        "lost_per_s": total("lost_per_s"),
        "stored_bytes_per_s": put,
        "declined_bytes_per_s": total("declined_bytes_per_s"),
        "ssd_write_bytes_per_s": v.get(_catalog.SSD_WRITE),
        "store_lasts_s": sum(caps) / put if put and None not in caps else None,
    }


def compare(before: Sequence[Mapping], after: Sequence[Mapping], **kw) -> dict:
    """outcome() of two profiles and after over before of each figure (None where either is
    missing or the first is 0)."""
    a, b = outcome(before, **kw), outcome(after, **kw)
    return {
        "before": a,
        "after": b,
        "ratio": {
            k: (b[k] / a[k] if a.get(k) and b.get(k) is not None else None)
            for k in a
            if k in b and k != "seconds"
        },
    }


def ops(tables: Mapping[str, Mapping]) -> Iterable[str]:
    """The writes of a tune() result, one JSON object a line, as `mori umbp apply` reads them."""
    for pool, table in tables.items():
        yield json.dumps({"pool": pool, "table": table})
