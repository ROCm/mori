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
"""Rule changes that the state's own counters put forward, with no model and no replay.

Each proposal is {"values": {...}, "why": {...}}: values to set on the table in force, named
`umbp.<pool>.<tag>.<field>`, and the counts that speak for them. They are candidates to try, not
tables to write blindly: the caller decides whether and how to test one.

The inputs are the values of one window of time: rates per second named as catalog.catalog()
declares its metrics (`umbp.<pool>.<tag>.admitted_per_s` and so on), and the window's length.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

from .rules import (
    HINTS_DENSE_ONLY,
    HINTS_DENSITY,
    HINTS_LOSING,
    IDLE_BUCKETS,
    RETAIN,
    RULE,
    W_MAX,
    W_MIN,
)

# A class is put forward by its counts when its keys are next to never read once they have left
# the top tier: were the reads UNREAD of the keys or more, counts as low as the window's would be
# seen with probability UNREAD_P at most (reads taken as Poisson: few counts put nothing forward).
UNREAD, UNREAD_P = 0.04, 0.05
# ...and only while the store is losing keys it is asked for again: of the keys admitted over the
# window, this share or more had been dropped before (the state's `lost`). Where next to none is
# lost there is nothing to gain by keeping a class off the lower tier. 0: whatever is lost.
LOSING = 0.10
DENSE_SINGLES = 3  # the lowest-yield classes put forward one at a time as well (dense)
DENSE_S = 900.0  # the shortest window the classes are ranked on by what their bytes earn (dense)


def few(k: float, n: float) -> float:
    """P(X <= k) for X ~ Poisson(UNREAD x n): how likely k reads or fewer of n keys are when
    UNREAD of them are read. The sum runs over the terms within 12 standard deviations of the
    mean only (what is left out is under 1e-30), so a count in the millions costs a few
    thousand terms and not one a read."""
    lam = UNREAD * n
    if not lam > 0:
        return 1.0
    top = math.floor(k + 1e-6)
    spread = 12.0 * math.sqrt(lam) + 12.0
    if top >= lam + spread:
        return 1.0
    return sum(
        (
            math.exp(i * math.log(lam) - lam - math.lgamma(i + 1))
            for i in range(max(0, math.floor(lam - spread)), top + 1)
        ),
        0.0,
    )


def _untold(values: Mapping[str, float], c: str, tiers: Sequence[str]) -> bool:
    """A count of class c that a finding rests on is in the window as None: the window cannot
    tell it (a counter that was reset, one sample only). Such a class gets no finding: read as
    0 it would look never reused or never put to. A name that is absent is a rate of 0.
    """
    names = (
        "admitted_per_s",
        "admitted_bytes_per_s",
        "demoted_per_s",
        "demoted_bytes_per_s",
        *(f"reuse_by_idle_per_s.{i}" for i in range(IDLE_BUCKETS)),
        *(f"reads_per_s.{x}" for x in tiers[1:]),
    )
    return any(values.get(f"{c}.{x}", 0.0) is None for x in names)


def counted(
    values: Mapping[str, float],
    seconds: float,
    p: Mapping[str, object],
    pools: Mapping[str, Sequence[str]],
    chain: Sequence[str],
    tiers: Sequence[str],
    structural: Callable[[Mapping[str, object]], list],
    reads_by_tier: bool = True,
) -> list:
    """Two findings, each of a class whose rule in force still sends it down (demote on, retain_s
    0) and that is no chain class:

    retain_s  a class with puts of its own whose keys are next to never reused after idling T s or
              more (reuse_by_idle from T on, over admitted): retain_s = T, the largest step at most
              half the top tier's turnover. Keys leave that tier about one turnover old, so such a
              step drops those never read and a longer one none.
    demote    a class with no puts of its own (keys re-tagged into it), whose demoted keys are next
              to never read from a lower tier (reads below the top, over demoted): demote = False.

    The first proposal holds every class found, the others one class each, the one that sends
    most bytes down first. None while the store loses next to no key it is asked for again.
    """
    if len(tiers) < 2:
        return []
    top = tiers[0]
    s, turn, found = seconds, values.get(f"umbp.{top}.turnover_s") or 0.0, []
    puts, lost = (
        sum(
            values.get(f"umbp.{pool}.{t}.{x}_per_s")
            or 0.0  # None: the window cannot tell
            for pool, tags in pools.items()
            for t in tags
        )
        for x in ("admitted", "lost")
    )
    if not puts > 0 or lost < p.get(HINTS_LOSING, LOSING) * puts:
        return []
    step = max(
        (x for x in RETAIN if 0 < x <= turn / 2),
        default=RETAIN[0] if RETAIN[0] < turn else None,
    )
    for pool, tags in pools.items():
        for t in tags:
            c = f"umbp.{pool}.{t}"

            def n(name, c=c):
                return s * (values.get(f"{c}.{name}") or 0.0)

            if (
                pool in chain
                or p.get(f"{c}.retain_s", 0)
                or not p.get(f"{c}.demote", True)
                or not p.get(f"{c}.admit", True)
                or _untold(values, c, tiers)
            ):
                continue
            # bucket i holds idle times over 2^(i-1) s
            late = sum(
                n(f"reuse_by_idle_per_s.{i}")
                for i in range(IDLE_BUCKETS)
                if step and 2 ** (i - 1) >= step
            )
            below = sum(n(f"reads_per_s.{x}") for x in tiers[1:])
            if (
                step
                and n("admitted_per_s") > 0
                and few(late, n("admitted_per_s")) <= UNREAD_P
            ):
                found.append(
                    (
                        n("demoted_bytes_per_s"),
                        {f"{c}.retain_s": step},
                        {
                            "admitted": n("admitted_per_s"),
                            "idle_s": step,
                            "reused_later": late,
                            "limit": UNREAD,
                            "p": few(late, n("admitted_per_s")),
                        },
                    )
                )
            elif (
                reads_by_tier  # else "never read below" would be a counter that is not there
                and not n("admitted_per_s") > 0
                and n("demoted_per_s") > 0
                and few(below, n("demoted_per_s")) <= UNREAD_P
            ):
                found.append(
                    (
                        n("demoted_bytes_per_s"),
                        {f"{c}.demote": False},
                        {
                            "demoted": n("demoted_per_s"),
                            "read_below": below,
                            "limit": UNREAD,
                            "p": few(below, n("demoted_per_s")),
                        },
                    )
                )
    found.sort(key=lambda x: -x[0])
    # with every class: the window's length, and the share of the puts that were of keys dropped before
    told = {"seconds": s, "lost": lost / puts}
    one = [
        {"values": v, "why": {next(iter(v)).rsplit(".", 1)[0]: {**why, **told}}}
        for _, v, why in found
    ]
    whole = {
        "values": {k: x for h in one for k, x in h["values"].items()},
        "why": {k: x for h in one for k, x in h["why"].items()},
    }
    return [
        h
        for h in ([whole] if len(one) > 1 else []) + one
        if not structural({**p, **h["values"]})
    ]


def ranking(
    values: Mapping[str, float],
    seconds: float,
    p: Mapping[str, object],
    pools: Mapping[str, Sequence[str]],
    tiers: Sequence[str],
    protect: Sequence[str] = (),
    defaults: Mapping[str, Mapping[str, object]] | None = None,
    reads_by_tier: bool = True,
) -> tuple:
    """What each class's bytes earned over the window, whatever its tag means: (rows, off).

    rows  one per class that is stored now, has 20 puts or more in the window, is not in `protect`
          and whose counts the window can tell: {"c": umbp.<pool>.<tag>, "pool", "put" (bytes
          stored), "down" (bytes demoted), "reuse" (reuses of its keys, every idle time), "under"
          (reads from the lower tiers), "yield" (reuse over put), "below" (under over down; None
          where there is nothing demoted or the store does not count reads by tier)}
    off   pool -> the values that put its classes' rules back to the pool's defaults (the classes
          whose rule in force differs from them and that are not protected)
    """
    s = seconds
    rows, off = [], {}
    for pool, tags in pools.items():
        for t in tags:
            c = f"umbp.{pool}.{t}"

            def n(name, c=c):
                return s * (values.get(f"{c}.{name}") or 0.0)

            base = {**RULE, **((defaults or {}).get(pool) or {})}
            moved = {
                f: p.get(f"{c}.{f}")
                for f in RULE
                if f"{c}.{f}" in p and p.get(f"{c}.{f}") != base[f]
            }
            # a protected class keeps its rule in every proposal
            if moved and c not in protect:
                off.setdefault(pool, {}).update({f"{c}.{f}": base[f] for f in moved})
            if (
                not p.get(f"{c}.admit", True)
                or n("admitted_per_s") < 20
                or c in protect
                or _untold(values, c, tiers)
            ):
                continue
            put, down = n("admitted_bytes_per_s"), n("demoted_bytes_per_s")
            reuse = sum(n(f"reuse_by_idle_per_s.{i}") for i in range(IDLE_BUCKETS))
            under = sum(n(f"reads_per_s.{z}") for z in tiers[1:])
            rows.append(
                {
                    "c": c,
                    "pool": pool,
                    "put": put,
                    "down": down,
                    "reuse": reuse,
                    "under": under,
                    "yield": reuse / put if put > 0 else 0.0,
                    # no ranking by reads below where the store does not count them by tier
                    "below": under / down if down > 0 and reads_by_tier else None,
                }
            )
    return rows, off


def dense(
    values: Mapping[str, float],
    seconds: float,
    p: Mapping[str, object],
    pools: Mapping[str, Sequence[str]],
    chain: Sequence[str],
    tiers: Sequence[str],
    structural: Callable[[Mapping[str, object]], list],
    protect: Sequence[str] = (),
    no_admit: bool = False,
    least_s: float = DENSE_S,
    defaults: Mapping[str, Mapping[str, object]] | None = None,
    reads_by_tier: bool = True,
) -> list:
    """Rule changes by what a class's bytes earn over the window, whatever its tag means.
    p[HINTS_DENSITY] is x, the share of the bytes put that one change may touch. Two rankings of
    the classes that are stored now:

    yield   reuses of its keys (reuse_by_idle, every idle time) over the bytes put to it
    below   reads of it from the lower tiers over the bytes demoted

    The changes, each on the table in force and each a candidate:
      low below, up to x, 2x and 3x of the bytes demoted  never down: demote off (a chain class:
                                                          retain_s at its first step)
      low yield, up to x and 2x of the bytes put          weight x 4 (they leave the top tier first)
                                                          not stored: admit off (not a chain class)
      high yield, up to x of the bytes put                weight / 4 (they stay longest)
      read from a lower tier, the half that brings most   promote on the first read
      the DENSE_SINGLES lowest-yield classes              not stored, each alone

    A class with fewer than 20 puts in the window is not ranked, and nothing is put forward on a
    window under `least_s`: a key is reused minutes after its put, so a short window reads every
    class as never reused. `protect`: classes never ranked and never put back to their
    defaults (`umbp.<pool>.<tag>`); `no_admit`: never put "not stored" forward. A negative
    p[HINTS_DENSITY] is its size as the share, and puts "the pool back to its defaults" forward
    besides: `defaults` (pool -> rule) is each pool's table default, what a class without a
    rule of its own has; the built-in RULE for a pool it does not name."""
    # the share is the density's size; its sign only adds "back to the defaults" (below)
    s, x = seconds, abs(float(p[HINTS_DENSITY]))
    if s < least_s:
        return []
    rows, off = ranking(
        values, seconds, p, pools, tiers, protect, defaults, reads_by_tier
    )
    if not rows:
        return []

    def first(order, size, share):
        """The classes of `order` whose `size` adds up to `share` of the whole, one at the least."""
        whole, got, out = sum(r[size] for r in order), 0.0, []
        for r in order:
            if out and got + r[size] > share * whole:
                break
            out.append(r)
            got += r[size]
        return out

    def told(rs):
        return {
            r["c"]: {
                "seconds": s,
                "put_gb": r["put"] / 1e9,
                "demoted_gb": r["down"] / 1e9,
                "reuses": r["reuse"],
                "read_below": r["under"],
                "reuses_per_gb": r["yield"] * 1e9,
            }
            for r in rs
        }

    low, high = sorted(rows, key=lambda r: r["yield"]), sorted(
        rows, key=lambda r: -r["yield"]
    )
    goes = sorted(
        (
            r
            for r in rows
            if r["down"] > 0
            and r["below"] is not None
            and (r["pool"] in chain or p.get(f"{r['c']}.demote", True))
            and not p.get(f"{r['c']}.retain_s", 0)
        ),
        key=lambda r: r["below"],
    )
    out = []

    def add(rs, new):
        if new and {**p, **new} != dict(p):
            out.append({"values": new, "why": told(rs)})

    # "never down" also at three times the share: a store that writes two to three times its
    # budget has no table inside it one share away
    for share in (x, 2 * x, 3 * x):
        if len(tiers) > 1 and goes:
            rs = first(goes, "down", share)
            add(
                rs,
                {
                    **{f"{r['c']}.demote": False for r in rs if r["pool"] not in chain},
                    **{
                        f"{r['c']}.retain_s": RETAIN[0]
                        for r in rs
                        if r["pool"] in chain
                    },
                },
            )
    for share in (x, 2 * x):
        rs = first(low, "put", share)
        add(
            rs,
            {
                f"{r['c']}.weight": min(W_MAX, p.get(f"{r['c']}.weight", 1.0) * 4.0)
                for r in rs
            },
        )
        rs = [r for r in rs if r["pool"] not in chain]
        if not no_admit:
            add(rs, {f"{r['c']}.admit": False for r in rs})
    rs = first(high, "put", x)
    add(
        rs,
        {
            f"{r['c']}.weight": max(W_MIN, p.get(f"{r['c']}.weight", 1.0) / 4.0)
            for r in rs
        },
    )
    up = sorted(
        (
            r
            for r in rows
            if r["under"] > 0 and p.get(f"{r['c']}.promote", "tier") != "on_read"
        ),
        key=lambda r: -r["under"],
    )
    rs = up[: max(1, len(up) // 2)]
    add(rs, {f"{r['c']}.promote": "on_read" for r in rs})
    # the lowest-yield classes that are no chain class, one at a time: a set of several stands or
    # falls by its worst member
    for r in (
        [] if no_admit else [r for r in low if r["pool"] not in chain][:DENSE_SINGLES]
    ):
        add([r], {f"{r['c']}.admit": False})
    # a negative density also puts "the whole pool back to its defaults" forward; off otherwise:
    # on a noisy load a window reads it better now and then, and it takes kept rules away
    if p.get(HINTS_DENSITY, 0) < 0:
        for pool, back in off.items():
            add([], back)
    seen, kept = [], []
    for h in out:
        whole = {**{k: v for k, v in p.items() if k.startswith("umbp.")}, **h["values"]}
        if h["values"] not in seen and not structural(whole):
            seen.append(h["values"])
            kept.append(h)
    return kept


def proposals(
    values: Mapping[str, float],
    seconds: float,
    p: Mapping[str, object],
    pools: Mapping[str, Sequence[str]],
    chain: Sequence[str],
    tiers: Sequence[str],
    structural: Callable[[Mapping[str, object]], list],
    protect: Sequence[str] = (),
    no_admit: bool = False,
    least_s: float = DENSE_S,
    defaults: Mapping[str, Mapping[str, object]] | None = None,
    reads_by_tier: bool = True,
) -> list:
    """counted(), then dense() where p[HINTS_DENSITY] is given (p[HINTS_DENSE_ONLY]: dense alone)."""
    out = (
        []
        if p.get(HINTS_DENSE_ONLY)
        else counted(values, seconds, p, pools, chain, tiers, structural, reads_by_tier)
    )
    if p.get(HINTS_DENSITY):
        out = out + dense(
            values,
            seconds,
            p,
            pools,
            chain,
            tiers,
            structural,
            protect,
            no_admit,
            least_s,
            defaults,
            reads_by_tier,
        )
    return out
