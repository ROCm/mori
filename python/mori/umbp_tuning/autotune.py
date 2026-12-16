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

  space    The store's space is what is short, so a class is judged by what the space it holds
           brings. The price of space is what the last second the store holds a key brings (the
           bytes of the keys asked for again at that idle time, a second of idle time) over the
           bytes that second takes (what the store held, over the seconds a key stays): what a
           little more space would bring. Holding a class's keys from one idle time to the next
           takes the bytes it held (live, averaged over the window) over the time its keys stay,
           a second, and brings the keys asked for again at that idle time: its reads
           (reuse_by_idle). A key put again after the store dropped it (lost_by_idle) was asked
           for only in a chain pool, where it was computed again for want of it; a checkpoint is
           written again whenever its prompt is computed again, read or not. A class keeps
           its keys up to the idle time where that adds most over CUT of the price; where no
           idle time pays, it is cut:
             - put by the caller: no longer stored (admit off)
             - re-tagged into the class: first out of the top tier and not written below
               (weight at its maximum, demote off)
           and a class that pays only while it is fresh is dropped from then on instead of being
           written below (retain_s), or, where it pays within the top tier's turnover, not
           written below and taken out of that tier sooner (demote off and a weight).
           Bytes put are no measure of it: a class whose keys leave early (re-tagged, replaced)
           holds little for what it puts, and one that is never asked for again holds space
           whatever it puts. Nor is the store's average: keys read again within a second raise
           it and say nothing of what a second of holding is worth.
           Never a chain class (a gap in a chain loses what follows it) and never a class in
           `protect`: counts do not tell that a key of one class is needed to use a key of
           another (a resume point without which a prefix cannot be continued); the caller does.
  short    A store that had dropped a good part of the chain keys it was asked for again is short
           of space, and the price above says nothing of the seconds the store does not reach:
           where keys are asked for again long after they were dropped, its last second brings
           nothing and three times as long would bring most of them. There the classes that are
           left are weighed whole, the ones that give back least for a byte first: a class is
           cut for as long as the chain keys put again that the longer stay would have held
           are more than the reads the cut classes lose. The result says how long a key stays
           with the table, and whether the store is still too small for what is asked of it.
  counted  proposals.counted(): retain_s and demote-off for the classes its counts single out.

One step a profile: the price is read under the table in force, so profile again under the new
table and tune again for the next step; compare() says what the store did under each.

The result names every count it rests on (`why`), so a table is never written blindly.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Callable, Iterable, Mapping, Sequence

from . import catalog as _catalog
from . import proposals, rules, state, writes
from .rules import IDLE_BUCKETS

# The share of the times a key was asked for again that the store should last for (reported).
DEMAND = 0.9
# The share of the price of space a second of holding a class has to bring for the class to be
# held that second: under 1, since the price is read under the table in force and from one
# bucket of idle times, and a class near it is no finding.
CUT = 0.5
# A class is not judged on fewer keys than this in the window, nor where it held less than
# SMALL of what the store held (there is nothing to gain from it).
FEW = 20
SMALL = 0.005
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


# ----------------------------------------------------------------------------------------- tune
def space(samples: Sequence[Mapping], chain: Sequence[str] = ()) -> dict:
    """What each class held and gave back over the samples of a window, from the states alone:
    {umbp.<pool>.<tag>: {"pool", "held" (bytes, the mean of its live bytes), "held_by_tier",
     "key_bytes" (the mean size of a key it held), "asks" (keys asked for again by idle bucket:
     the ones given back, and for a class of a `chain` pool the ones put again after the store
     had dropped them, where it counts them), "given" (keys given back), "gone" (keys put
     again after a drop; "gone_by_idle" by idle bucket), "arrived"
     (keys declared in the class, put or re-tagged), "put" (keys put), "stays" (seconds a key
     stays, as the store reports it; None where it does not)}}. Classes that held nothing are
    left out."""
    first, last = samples[0]["state"], samples[-1]["state"]
    out = {}
    for pool, entry in last.get("pools", {}).items():
        for tag, c in entry.get("classes", {}).items():
            was = first.get("pools", {}).get(pool, {}).get("classes", {}).get(tag, {})
            held, keys = {}, 0.0
            for s in samples:
                live = (
                    s["state"].get("pools", {}).get(pool, {}).get("classes", {})
                ).get(tag, {}).get("live") or {}
                for tier, x in live.items():
                    held[tier] = held.get(tier, 0.0) + x.get("bytes", 0) / len(samples)
                    keys += x.get("keys", 0) / len(samples)
            if not sum(held.values()) > 0:
                continue

            def d(field, c=c, was=was):
                return max(0.0, (c.get(field) or 0) - (was.get(field) or 0))

            def by_idle(field, c=c, was=was):
                a, b = was.get(field) or (), c.get(field) or ()
                return [
                    max(0.0, (b[i] if i < len(b) else 0) - (a[i] if i < len(a) else 0))
                    for i in range(IDLE_BUCKETS)
                ]

            given, gone = by_idle("reuse_by_idle"), by_idle("lost_by_idle")
            put = d("admitted")
            out[f"umbp.{pool}.{tag}"] = {
                "pool": pool,
                "held": sum(held.values()),
                "held_by_tier": held,
                "key_bytes": sum(held.values()) / keys if keys else 0.0,
                # A key of a prefix chain that is put again was computed again: it was asked
                # for.  A key of any other class is put again whenever its prompt is computed
                # again, read or not: only its reads say it was asked for.
                "asks": (
                    [a + b for a, b in zip(given, gone)] if pool in chain else given
                ),
                "given": sum(given),
                "gone": sum(gone),
                "gone_by_idle": gone,
                "arrived": d("declared") if "declared" in c else put,
                "put": put,
                "stays": c.get("mean_residency_s") or None,
            }
    return out


def _hold(
    row: Mapping,
    price: float,
    seconds: float,
    edges: Sequence[float],
    stays: float,
    counts_lost: bool,
):
    """(idle seconds, net): the idle time up to which holding the class's keys adds most over
    `price` (bytes asked for again a second for each byte held), and what it adds there (bytes
    a second); (0, 0) where no idle time adds anything. Holding from one bucket edge to the next
    takes held / stays bytes for each second between them. A store that does not count the keys
    it had dropped has seen no key idle longer than its keys stay: the bucket that time falls in
    is charged up to there, and the ones after it bring nothing and cost nothing."""
    per_s = row["held"] / stays
    best, net, lo = (0.0, 0.0), 0.0, 0.0
    for i, asked in enumerate(row["asks"]):
        hi = float(edges[min(i, len(edges) - 1)])
        to = hi if counts_lost else min(hi, max(stays, lo))
        net += asked * row["key_bytes"] / seconds - price * per_s * (to - lo)
        lo = hi
        if net > best[1]:
            best = (hi, net)
    return best


def tune(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    demand: float = DEMAND,
    protect: Sequence[str] = (),
    capacity: Mapping[str, float] | None = None,
    policy: str = POLICY,
    cut: float = CUT,
) -> dict:
    """The table the profile `samples` speaks for (the module's head), as
    {"values": {umbp.<pool>.<tag>.<field>: value}, "tables": {pool: the table to write, whole},
     "why": the counts it rests on, "text": the same in sentences}.
    `values` is empty where the profile gives no reason to change the table in force: `text` says
    why (the store was not evicting, nothing was given back, every class pays for its space).

    chain     pools whose classes hold the blocks of prefix chains: never cut
    tiers     the deployment's media, top first, where the caller knows them (state.facts)
    demand    the share of the keys asked for again whose idle time is reported
    protect   classes (`umbp.<pool>.<tag>`) that keep their rule whatever they give back: the
              ones a key of another class cannot be used without
    capacity  tier -> bytes, for a profile without the metrics page
    cut       the share of the price of space a second of holding a class has to bring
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
    part = samples[next(i for i, s in enumerate(samples) if s is first) :]
    cat = _catalog.catalog(facts)
    p, _ = state.read(st, chain)
    v, seconds = window(cat, first, last)
    pools = facts["umbp.pools"]
    by_tier = bool(facts["umbp.counts_reads_by_tier"])
    cap = {t: (capacity or {}).get(t, v.get(f"umbp.{t}.capacity_bytes")) for t in media}
    rows = space(part, chain)
    held = sum(r["held"] for r in rows.values())
    given = sum(r["given"] * r["key_bytes"] for r in rows.values()) / seconds
    why = {
        "window_s": seconds,
        "window_from_s": first["t"] - samples[0]["t"],
        "held_bytes": held,
        "given_bytes_per_s": given,
        "capacity_bytes": cap,
        "classes": {},
    }
    if not held:
        return _nothing("the state tells no live bytes of any class", why)
    # A store in full thrash gives no key back at all; the chain keys put again after a drop are
    # what was asked of it then.
    if not given and not any(r["gone"] for r in rows.values() if r["pool"] in chain):
        return _nothing(
            "no key was asked for again in the window: no class is judged", why
        )
    edges = list(st.get("idle_bucket_upper_s") or ())
    edges = edges + [2 * edges[-1]] if edges else [1.0]
    # the idle time by which `demand` of the keys asked for again had been asked
    by_idle = [sum(r["asks"][i] for r in rows.values()) for i in range(IDLE_BUCKETS)]
    asked, need, got = sum(by_idle), None, 0.0
    for i, n in enumerate(by_idle):
        got += n
        if asked and got >= demand * asked:
            need = float(edges[min(i, len(edges) - 1)])
            break
    put = sum(
        v.get(f"umbp.{pool}.{t}.admitted_bytes_per_s") or 0.0
        for pool, tags in pools.items()
        for t in tags
    )
    whole = sum(cap.values()) if None not in cap.values() else None
    lasts = whole / put if whole and put else None
    # the time the top tier turns over in: by its own writes, else by what is put to the store
    turn = v.get(f"umbp.{media[0]}.turnover_s") or (
        cap[media[0]] / put if put and cap.get(media[0]) else None
    )
    # how long a key stays: by what is put to the store, else as the classes report it
    told = [r for r in rows.values() if r["stays"]]
    life = lasts or (
        sum(r["held"] * r["stays"] for r in told) / sum(r["held"] for r in told)
        if told
        else None
    )
    if not life:
        return _nothing(
            "the profile does not tell how long a key stays (no capacity and no residency)",
            why,
        )
    # The price of space: what the last second the store holds a key brings, over the bytes
    # that second takes. Keys asked for again at that idle time, a second of idle time: those
    # of the bucket the store's life falls in (a store that does not count the keys it had
    # dropped by then has counted only the part of the bucket it reached).
    at = next((i for i, e in enumerate(edges) if e >= life), len(edges) - 1)
    lo = edges[at - 1] if at else 0.0
    counts_lost = any(
        "lost_by_idle" in c
        for entry in st.get("pools", {}).values()
        for c in entry.get("classes", {}).values()
    )
    reach = (edges[at] - lo) if counts_lost else max(min(life, edges[at]) - lo, 1.0)
    there = sum(r["asks"][at] * r["key_bytes"] for r in rows.values()) / seconds / reach
    price = there / (held / life)
    why.update(
        price_per_s=price,
        average_per_s=given / held,
        demand_idle_s=need,
        asked_again=asked,
        put_bytes_per_s=put,
        store_lasts_s=lasts,
        life_s=life,
    )
    text = [
        f"the store held {held / 1e9:.0f} GB and gave back {given / 1e6:.0f} MB/s of keys asked "
        "for again ("
        + (
            f"a held byte once in {held / given:.0f} s"
            if given
            else "none of what it held"
        )
        + f"); a key stays {life:.0f} s, and the "
        f"last of those seconds brings {there / 1e3:.1f} kB/s for the {held / life / 1e6:.0f} MB "
        "it takes"
        + (f": a byte once in {1 / price:.0f} s, the price of space" if price else "")
    ]
    if need is not None and lasts is not None:
        text.append(
            f"{demand:.0%} of the {asked:.0f} keys asked for again had been idle {need:.0f} s "
            f"or less; the store ({whole / 1e9:.0f} GB) takes {put / 1e6:.0f} MB/s and lasts "
            f"{lasts:.0f} s"
        )

    def whole(c, r):
        """(values, how, bytes freed): the class is cut whole."""
        if r["put"] >= r["arrived"] / 2:
            return {f"{c}.admit": False}, "it is no longer stored", r["held"]
        return (
            {f"{c}.demote": False, f"{c}.weight": rules.W_MAX},
            "its keys are re-tagged into it, so it leaves the top tier first and is not "
            "written below",
            r["held"] - r["held_by_tier"].get(media[0], 0.0) / rules.W_MAX,
        )

    def said(c, r, back):
        return (
            f"{c} held {r['held'] / 1e9:.1f} GB ({r['held'] / held:.0%} of what the store held) "
            f"and gave back {r['given'] * r['key_bytes'] / 1e9:.1f} GB in the window"
            + (f", a byte once in {1 / back:.0f} s" if back else "")
        )

    found = (
        {}
    )  # class -> what the class gives back for a byte, its values, a sentence, bytes freed
    judged_classes = {}  # class -> what it gives back for a byte held (1/s)
    for c, r in rows.items():
        stays = r["stays"] or lasts
        back = r["given"] * r["key_bytes"] / seconds / r["held"]
        hold, net = (None, None)
        judged = (
            r["pool"] not in chain
            and c not in protect
            and r["arrived"] >= FEW
            and r["held"] >= SMALL * held
            and p.get(f"{c}.admit", True)
            and stays
        )
        if judged:
            hold, net = _hold(r, cut * price, seconds, edges, stays, counts_lost)
            judged_classes[c] = back
        why["classes"][c] = {
            "held_gb": r["held"] / 1e9,
            "held_share": r["held"] / held,
            "given_gb": r["given"] * r["key_bytes"] / 1e9,
            "byte_back_every_s": 1 / back if back else None,
            "stays_s": stays,
            "hold_s": hold,
        }
        if not judged or hold >= stays:
            continue
        what = said(c, r, back)
        if hold == 0:
            vals, how, freed = whole(c, r)
            what += f": no idle time pays for its space, {how}"
        elif len(media) > 1 and turn and hold <= turn:
            # a key of weight w leaves a tier at 1/w of the idle time the others leave it at
            weight = min(rules.W_MAX, float(2 ** math.floor(math.log2(turn / hold))))
            vals = {f"{c}.demote": False, f"{c}.weight": weight}
            what += (
                f": it pays for its space up to {hold:.0f} s idle, within the {turn:.0f} s the "
                f"top tier turns over in, so it is not written below"
                + (
                    f" and leaves that tier {weight:.0f} times as soon"
                    if weight > 1
                    else ""
                )
            )
            freed = r["held"] - r["held_by_tier"].get(media[0], 0.0) / weight
        elif len(media) > 1 and hold in rules.RETAIN:
            vals = {f"{c}.retain_s": int(hold)}
            what += (
                f": it pays for its space up to {hold:.0f} s idle, and is dropped instead of "
                "written below from then on"
            )
            freed = r["held"] * (1 - hold / stays)
        else:
            continue
        found[c] = {
            "back": back,
            "vals": vals,
            "what": what,
            "freed": freed,
            "whole": hold == 0,
        }

    # A store that had dropped a good part of the chain keys it was asked for again is short of
    # space, and the price above, what its LAST second brings, says nothing of the seconds it
    # does not reach: where keys are asked for again long after the store has dropped them, one
    # more second brings nothing and three times as long brings most of them. There the classes
    # are weighed whole against the chain keys their space would have kept: the ones that give
    # back least for a byte first, for as long as the chain keys put again that a longer stay
    # would have held are more than the reads the cut classes lose.
    links = [r for r in rows.values() if r["pool"] in chain]
    chain_asked = sum(r["given"] + r["gone"] for r in links)
    lost_share = (
        sum(r["gone"] for r in links) / chain_asked
        if counts_lost and chain_asked
        else None
    )
    why.update(lost_share=lost_share)
    if lost_share is not None and lost_share >= proposals.LOSING:

        def regained(to_s):
            """Bytes a second of chain keys put again after a drop that had been idle no
            longer than `to_s`: the ones a store whose keys stayed that long would have had.
            A bucket's are taken as spread evenly over the part of it past `life` (the ones
            idle less were still there)."""
            total, lo = 0.0, 0.0
            for i, hi in enumerate(edges):
                start = max(lo, life)
                if hi > start and to_s > start:
                    part = (min(hi, to_s) - start) / (hi - start)
                    total += part * sum(
                        r["gone_by_idle"][i] * r["key_bytes"] for r in links
                    )
                lo = hi
            return total / seconds

        def stay(freed):
            return life * held / (held - freed)

        freed = sum(f["freed"] for f in found.values())
        rest = sorted(
            (c for c in judged_classes if not found.get(c, {}).get("whole")),
            key=lambda c: judged_classes[c],
        )
        best, reads = (0.0, 0, freed), 0.0
        base = regained(stay(freed)) if freed < held else 0.0
        for k, c in enumerate(rest, 1):
            freed += whole(c, rows[c])[2] - found.get(c, {}).get("freed", 0.0)
            reads += rows[c]["given"] * rows[c]["key_bytes"] / seconds
            if freed >= held:
                break
            net = regained(stay(freed)) - base - reads
            if net > best[0]:
                best = (net, k, freed)
        for c in rest[: best[1]]:
            vals, how, freed = whole(c, rows[c])
            found[c] = {
                "back": judged_classes[c],
                "vals": vals,
                "what": said(c, rows[c], judged_classes[c])
                + ": the store is short of space, and the chain keys this space would have "
                f"kept are more than its reads; {how}",
                "freed": freed,
                "whole": True,
            }
        if best[1]:
            why.update(short_cut=rest[: best[1]], short_net_bytes_per_s=best[0])

    # a pool must keep a class that reaches the lower tier (rules.structural): of the classes
    # cut, the one that gives back most keeps its rule until the table can be written
    cuts = sorted(found.items(), key=lambda x: x[1]["back"])
    values: dict = {}
    while cuts:
        values = {k: x for _, f in cuts for k, x in f["vals"].items()}
        if not rules.structural(
            {**p, **values}, pools, chain, media, facts["umbp.watermarks"]
        ):
            break
        cuts.pop()
        values = {}
    freed = sum(f["freed"] for _, f in cuts)
    text += [f["what"] for _, f in cuts]
    if cuts:
        why.update(cut=[c for c, _ in cuts], freed_share=freed / held)
        text.append(
            f"the table gives up {freed / 1e9:.0f} GB of the {held / 1e9:.0f} GB held: the "
            f"rest has about {held / (held - freed):.1f} times the space"
            if freed < held
            else "these classes held all there was"
        )
    else:
        text.append(
            f"every class that is judged brings at least {cut:.0%} of that price for as long "
            "as its keys stay: no class is cut"
        )
    if lost_share is not None and lost_share >= proposals.LOSING:
        # with what the table gives up a key stays longer: the chain keys asked for again that
        # had been idle longer still are the ones no table of these classes keeps
        after = life * held / (held - freed) if freed < held else float("inf")
        still, lo = 0.0, 0.0
        for i, hi in enumerate(edges):
            start = max(lo, life)
            if hi > start:
                part = max(0.0, (hi - max(start, after)) / (hi - start))
                still += part * sum(r["gone_by_idle"][i] for r in links)
            else:  # dropped sooner than a key stays: no longer stay brings these back
                still += sum(r["gone_by_idle"][i] for r in links)
            lo = hi
        beyond = still / chain_asked
        why.update(stays_after_s=after, lost_share_after=beyond)
        text.append(
            f"{lost_share:.0%} of the chain keys asked for again had been dropped by then (a "
            f"key stays {life:.0f} s); with what the table gives up a key stays about "
            f"{after:.0f} s"
            + (
                f", and {beyond:.0%} of them had been idle longer than that: the store is too "
                "small for what is asked of it, and a larger store or fewer sessions is what "
                "is missing"
                if beyond >= proposals.LOSING
                else ""
            )
        )
    # what the counts single out beside it, on the table with the cut classes already off
    more = proposals.counted(
        v,
        seconds,
        {**p, **values},
        pools,
        chain,
        media,
        lambda q: rules.structural(q, pools, chain, media, facts["umbp.watermarks"]),
        by_tier,
    )
    if more:
        cut_classes = {c for c, _ in cuts}
        extra = {
            k: x
            for k, x in more[0]["values"].items()
            if k.rsplit(".", 1)[0] not in cut_classes
            and k.rsplit(".", 1)[0] not in protect
        }
        values.update(extra)
        why["counted"] = {k: more[0]["why"].get(k.rsplit(".", 1)[0]) for k in extra}
        text += [
            f"{k} = {x} (the counts of proposals.counted)" for k, x in extra.items()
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
