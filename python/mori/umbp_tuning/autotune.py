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
"""A rule table from a recorded profile of a store: profile, tune, apply, profile again, compare.

A profile is the store read every few seconds over a window under the table to improve on: its
rule state (get_pool_rules_state) and its metrics page (`mori umbp profile`). tune() reads the
part of it in which the top tier was evicting, and works out one table from the store's own
counts, with no model of the store and no replay:

  shed     A key is worth storing where it is asked for again before the store has turned over.
           How long a key has to last is the idle time by which DEMAND of the keys that were asked
           for again had been asked (reuse_by_idle, and lost_by_idle where the store counts the
           keys it had dropped by then). How long the store lasts is its capacity, all tiers,
           over the bytes put to it a second. Where it lasts less, the classes whose bytes earn
           least (reuses over bytes put: proposals.ranking) are no longer stored, lowest first,
           until what is still put lasts long enough. Never a chain class (a gap in a chain loses
           what follows it), and never a class that earns more a byte than the store does on
           average: where those are all that is left the store is too small, and the table says
           how long it will last.
  counted  proposals.counted(): retain_s and demote-off for the classes its counts single out.

Weights are left alone: under the table to improve on the counts say what a class earns, not what
would be lost from the top tier under the new table. Profile again under the new table and tune
again for the next step; compare() says what the store did under each.

The result names every count it rests on (`why`), so a table is never written blindly.
"""

from __future__ import annotations

import json
import re
import time
from typing import Callable, Iterable, Mapping, Sequence

from . import catalog as _catalog
from . import proposals, rules, state, writes
from .rules import IDLE_BUCKETS

# The share of the times a key was asked for again that the store should last for.
DEMAND = 0.9
POLICY = "autotune"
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
    read_state: the store's rule state as JSON text; read_page: its metrics page as text, or None
    (a profile without the page tells no capacity: tune() then needs `capacity`). Returns the
    samples written; a read that fails is left out."""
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


def _demand(first: Mapping, last: Mapping, share: float) -> tuple:
    """(seconds, asked): the idle time by which `share` of the keys that were asked for again in
    the window had been asked, and how many were: the reuses of stored keys (reuse_by_idle) and,
    where the store counts them, the puts of keys it had dropped (lost_by_idle). The upper edge
    of the bucket; twice the last edge for the open one. (None, 0) where no key was."""
    edges = list(last["state"].get("idle_bucket_upper_s") or ())
    edges = edges + [2 * edges[-1]] if edges else []
    counts = [0.0] * IDLE_BUCKETS
    for sign, sample in ((-1, first), (1, last)):
        for entry in sample["state"].get("pools", {}).values():
            for c in entry.get("classes", {}).values():
                for field in ("reuse_by_idle", "lost_by_idle"):
                    for i, n in enumerate((c.get(field) or ())[:IDLE_BUCKETS]):
                        counts[i] += sign * n
    asked = sum(max(0.0, n) for n in counts)
    if not asked or not edges:
        return None, 0.0
    got = 0.0
    for i, n in enumerate(counts):
        got += max(0.0, n)
        if got >= share * asked:
            return float(edges[min(i, len(edges) - 1)]), asked
    return float(edges[-1]), asked


# ----------------------------------------------------------------------------------------- tune
def tune(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    demand: float = DEMAND,
    protect: Sequence[str] = (),
    capacity: Mapping[str, float] | None = None,
    policy: str = POLICY,
) -> dict:
    """The table the profile `samples` speaks for (the module's head), as
    {"values": {umbp.<pool>.<tag>.<field>: value}, "tables": {pool: the table to write, whole},
     "why": the counts it rests on, "text": the same in sentences}.
    `values` is empty where the profile gives no reason to change the table in force: `text` says
    why (the store was not evicting, no key was asked for again, the store lasts long enough).

    chain     pools whose classes hold the blocks of prefix chains: never shed
    tiers     the deployment's media, top first, where the caller knows them (state.facts)
    demand    the share of the keys asked for again that the store should last for
    protect   classes (`umbp.<pool>.<tag>`) that keep their rule whatever they earn
    capacity  tier -> bytes, for a profile without the metrics page
    """
    if len(samples) < 2:
        return _nothing("the profile has fewer than two samples")
    st = samples[-1]["state"]
    facts = state.facts(st, chain=chain, tiers=tiers)
    media = tuple(facts["umbp.tiers"])
    if not media:
        return _nothing("the store has stored nothing yet")
    span = pressured(samples, media)
    if span is None:
        return _nothing(
            f"tier {media[0]} was never at its eviction watermark in the profile: nothing was "
            "evicted, so the counts do not say what a rule would save"
        )
    first, last = span
    cat = _catalog.catalog(facts)
    p, _ = state.read(st, chain)
    v, seconds = window(cat, first, last)
    pools = facts["umbp.pools"]
    by_tier = bool(facts["umbp.counts_reads_by_tier"])
    rows, _ = proposals.ranking(
        v, seconds, p, pools, media, protect, facts["umbp.rule_defaults"], by_tier
    )
    cap = {t: (capacity or {}).get(t, v.get(f"umbp.{t}.capacity_bytes")) for t in media}
    why = {
        "window_s": seconds,
        "window_from_s": first["t"] - samples[0]["t"],
        "classes": {
            r["c"]: {
                "put_gb": r["put"] / 1e9,
                "reuses": r["reuse"],
                "reuses_per_gb": r["yield"] * 1e9,
                "read_below": r["under"],
            }
            for r in rows
        },
    }
    if not rows:
        return _nothing("no class had 20 puts in the window", why)
    put = sum(r["put"] for r in rows) / seconds
    earned = sum(r["reuse"] for r in rows) / sum(r["put"] for r in rows)
    need, asked = _demand(first, last, demand)
    why.update(
        put_bytes_per_s=put, demand_idle_s=need, asked_again=asked, capacity_bytes=cap
    )
    values, text = {}, []
    if None in cap.values() or not put:
        text.append(
            "the profile does not tell every tier's capacity (no metrics page, no `capacity`): "
            "how long the store lasts is unknown, and no class is shed"
        )
    elif need is None:
        text.append("no key was asked for again in the window: no class is shed")
    else:
        whole = sum(cap.values())
        lasts = whole / put
        why.update(store_lasts_s=lasts)
        text.append(
            f"{demand:.0%} of the {asked:.0f} keys asked for again had been idle {need:.0f} s "
            f"or less; the store ({whole / 1e9:.0f} GB) takes {put / 1e6:.0f} MB/s and lasts "
            f"{lasts:.0f} s"
        )
        if lasts >= need:
            text.append("the store lasts long enough: no class is shed")
        else:
            over = (
                (1.0 - lasts / need) * put * seconds
            )  # the bytes of the window too many
            shed, gone = [], 0.0
            for r in sorted(rows, key=lambda r: r["yield"]):
                if gone >= over:
                    break
                if r["pool"] in chain or r["yield"] >= earned:
                    continue
                shed.append(r)
                gone += r["put"]
            # a pool must keep a class that reaches the lower tier (rules.structural): the
            # class that earns most of those shed comes back until the table can be written
            while shed:
                trial = {**p, **{f"{r['c']}.admit": False for r in shed}}
                if not rules.structural(
                    trial, pools, chain, media, facts["umbp.watermarks"]
                ):
                    break
                gone -= shed.pop()["put"]
            values.update({f"{r['c']}.admit": False for r in shed})
            after = whole / (put - gone / seconds) if put > gone / seconds else None
            why.update(
                shed=[r["c"] for r in shed],
                shed_share=gone / (put * seconds),
                store_lasts_after_s=after,
            )
            for r in shed:
                text.append(
                    f"{r['c']} is no longer stored: {r['put'] / 1e9:.1f} GB put in the window, "
                    f"{r['reuse']:.0f} reuses ({r['yield'] * 1e9:.2f} a GB; the store's average "
                    f"{earned * 1e9:.2f})"
                )
            text.append(
                f"with {gone / (put * seconds):.0%} of the bytes no longer put the store lasts "
                + (f"{after:.0f} s" if after is not None else "as long as it is kept")
                + (
                    ""
                    if after is None or after >= need
                    else f": still under {need:.0f} s, with nothing left to shed but chain "
                    "classes and classes that earn more than the average (a larger store, or "
                    "fewer sessions, is what is missing)"
                )
            )
    # what the counts single out beside it, on the table with the shed classes already off
    found = proposals.counted(
        v,
        seconds,
        {**p, **values},
        pools,
        chain,
        media,
        lambda q: rules.structural(q, pools, chain, media, facts["umbp.watermarks"]),
        by_tier,
    )
    if found:
        more = {
            k: x
            for k, x in found[0]["values"].items()
            if values.get(k.rsplit(".", 1)[0] + ".admit", True)
        }
        values.update(more)
        why["counted"] = {k: found[0]["why"].get(k.rsplit(".", 1)[0]) for k in more}
        text += [
            f"{k} = {x} (the counts of proposals.counted)" for k, x in more.items()
        ]
    values = {k: x for k, x in values.items() if p.get(k) != x}
    tables = {
        pool: table
        for pool, vals in writes.by_pool(values).items()
        for table in [writes.table_write(st, pool, vals, policy, chain)]
        if table is not None
    }
    return {"values": values, "tables": tables, "why": why, "text": text}


def _nothing(reason: str, why: Mapping | None = None) -> dict:
    return {"values": {}, "tables": {}, "why": dict(why or {}), "text": [reason]}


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
