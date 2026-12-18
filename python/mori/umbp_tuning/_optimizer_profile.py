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
"""Profile validation, storage pressure and SSD write estimates for the optimizer."""

from __future__ import annotations

import math
import numbers
from typing import Mapping, Sequence

from . import catalog, state
from .autotune import _page_value


def real(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def unsound(samples: Sequence[Mapping]) -> str | None:
    """Why nothing can be read from `samples`, or None: times that do not go up from one sample
    to the next, a value on a metrics page that is no number, a count that is negative.
    """
    times = [x.get("t") for x in samples]
    if not all(map(real, times)) or any(y <= x for x, y in zip(times, times[1:])):
        return "the samples' times do not go up from one to the next"
    for x in samples:
        for series, value in (x.get("page") or {}).items():
            if not real(value):
                return f"a value on the metrics page is no number ({series.partition('{')[0]})"
            if value < 0 and series.partition("{")[0].endswith("_total"):
                return f"a count on the metrics page is negative ({series.partition('{')[0]})"
    return None


def in_force(st: dict) -> dict:
    """What the store is set to do, without who set it or when: every pool's default rule and
    rules, every backend's watermark pair. A table written again as it was has a new version
    and the same answer here."""
    return {
        "tables": {
            pool: {k: (e.get("table") or {}).get(k) for k in ("default", "rules")}
            for pool, e in st.get("pools", {}).items()
        },
        "pairs": {
            b: (x.get("high"), x.get("low"))
            for b, x in (st.get("eviction_watermarks") or {}).items()
        },
    }


def moved(a: dict, b: dict) -> bool:
    """Whether what is in force differs between two states of one store, for the pools and
    the backends both of them tell (a pool appears with its first class)."""
    x, y = in_force(a), in_force(b)
    return any(
        y[kind][name] != was
        for kind in ("tables", "pairs")
        for name, was in x[kind].items()
        if name in y[kind]
    )


WRITE_BUDGET = (
    "umbp.ssd_write_budget_tb_per_day"  # catalog()'s fact: the operator's allowance
)
WRITE_SPENT = (
    "umbp.ssd_write_spent_bytes"  # written in the day before the profile's first sample
)
WRITE_LEFT = "umbp.ssd_write_left_s"  # seconds of the day left after its last sample
WRITE_OTHERS = (
    "umbp.ssd_write_other_bytes_per_s"  # other writers of the drive, from now on
)
WRITE_OTHERS_SPENT = (
    "umbp.ssd_write_other_spent_bytes"  # theirs in the day, through the last sample
)
DAY = 86400.0
_WRITE_FACTS = (WRITE_BUDGET, WRITE_SPENT, WRITE_LEFT, WRITE_OTHERS, WRITE_OTHERS_SPENT)


def bad_fact(facts: Mapping):
    """The first fact of the SSD's day that cannot be (negative, no number, more than a day
    left), or None."""
    return next(
        (
            name
            for name in _WRITE_FACTS
            if name in facts
            and not (
                isinstance(facts[name], numbers.Real)
                and not isinstance(facts[name], bool)
                and 0 <= facts[name] < float("inf")
                and (name != WRITE_LEFT or facts[name] <= DAY)
            )
        ),
        None,
    )


def class_age(row: Mapping, seconds: float) -> float:
    """Estimate class age from arrivals before and during the window."""
    if row.get("before") and row.get("arrived"):
        return row["before"] * seconds / row["arrived"]
    return 0.0 if row.get("arrived") and not row.get("there") else float("inf")


def ssd_account(samples, media, facts) -> tuple:
    """(the day's account of the SSD's writes, None) or (None, why it is not known), from a
    profile and what its caller tells of the day (`facts`, checked by the caller for values
    that cannot be). The account: `seconds` of the profile, the device's `rate` in it, the
    seconds `left` of the day, the `other` writers' rate from now on and `theirs` so far
    (`shared`: the allowance is the drive's), what the store wrote of the day in the profile
    as a pair (`low`, `high`: equal unless the day began between two samples), `prior` (spent
    before the profile, the others' included) and `future` (rate + other)."""
    first, last = samples[0], samples[-1]
    key = catalog.series("mori_umbp_backend_medium_bytes_total", event="device_write")

    def count(page):
        try:
            return _page_value(page, key)
        except TypeError:  # a series whose value is no number
            return float("nan")

    times = [x.get("t") for x in samples]
    counts = [count(x["page"]) for x in samples]
    a, b = counts[0], counts[-1]
    if not all(map(real, times)) or any(y <= x for x, y in zip(times, times[1:])):
        return None, "the samples' times do not go up from one to the next"
    seconds = float(last["t"] - first["t"])
    if None in counts or len(media) < 2:
        return (
            None,
            "the page does not tell the bytes written to the SSD (device_write)",
        )
    if not all(real(c) and c >= 0 for c in counts):
        return None, (
            "a count of the bytes written to the SSD (device_write) is no count (negative, "
            "or not a number)"
        )
    # every pair of neighbours, not the two ends: a store that started again in between has
    # written more than its last count less its first
    if any(y < x for x, y in zip(counts, counts[1:])):
        return None, (
            "the bytes written to the SSD went down between two samples (the store, or its "
            "count, started again)"
        )
    # every epoch that is told, also across a sample that does not tell its own
    if len({x["state"].get("started_unix_s") for x in samples} - {None}) > 1:
        return None, "the store started again within the profile"
    if WRITE_SPENT not in facts:
        return None, (
            f"what the store had spent of the day before the profile was not given "
            f"({WRITE_SPENT}; 0 says the day starts with the profile)"
        )
    shared = WRITE_OTHERS in facts or WRITE_OTHERS_SPENT in facts
    if shared and not (WRITE_OTHERS in facts and WRITE_OTHERS_SPENT in facts):
        missing = WRITE_OTHERS_SPENT if WRITE_OTHERS in facts else WRITE_OTHERS
        return None, (
            "the allowance is the drive's, and of its other writers "
            + (
                "what they have written in the day so far"
                if missing == WRITE_OTHERS_SPENT
                else "what they write from now on"
            )
            + f" was not given ({missing})"
        )
    rate = (b - a) / seconds
    left = float(facts.get(WRITE_LEFT, max(0.0, DAY - seconds)))
    other = float(facts.get(WRITE_OTHERS, 0.0))
    theirs = float(facts.get(WRITE_OTHERS_SPENT, 0.0))
    low = high = b - a
    age = DAY - left  # how old the day is at the last sample
    if age < seconds - 1e-9:  # it began inside the profile: only its own bytes count
        if float(facts[WRITE_SPENT]) > 0:
            return None, (
                f"a spend before the profile was given ({WRITE_SPENT}) for a day that began "
                "inside it"
            )
        back = [last["t"] - x["t"] for x in samples]  # seconds before the last sample
        at = next(i for i, d in enumerate(back) if d <= age + 1e-9)
        low = b - counts[at]
        # no sample on the day's start: what the interval before it wrote is the day's in part
        high = low if back[at] >= age - 1e-9 else b - counts[at - 1]
    return {
        "seconds": seconds,
        "rate": rate,
        "left": left,
        "other": other,
        "theirs": theirs,
        "shared": shared,
        "low": low,
        "high": high,
        "prior": float(facts[WRITE_SPENT]) + theirs,
        "future": rate + other,
    }, None


def ssd_credit(samples, lowest, seconds, rate, moved) -> tuple:
    """Return a savings estimator, its uncertainty and the measured move write rate.

    Only complete, monotone counters can justify a lower bound on savings.
    Missing counters or failed moves still permit an estimate for scoring.
    """

    def over_profile(name, **labels):
        k = catalog.series(name, **labels)
        try:
            vals = [_page_value(x["page"], k) for x in samples]
        except TypeError:
            return None, "is no number on a page"
        if any(v is None for v in vals):
            return None, "is not on every sample's page"
        if not all(real(v) and v >= 0 for v in vals):
            return None, "is no count on a page"
        if any(y < x for x, y in zip(vals, vals[1:])):
            return None, "went down between two samples"
        return vals[-1] - vals[0], None

    by_moves, moves_why = over_profile(
        "mori_umbp_client_tier_move_write_bytes_total", medium=lowest
    )
    failed, failed_why = over_profile(
        "mori_umbp_client_tier_transitions_total", outcome="failed"
    )
    wrote = None if by_moves is None else by_moves / seconds
    if wrote is not None and wrote > rate * (1 + 1e-9):
        # more than the device took cannot be: the count is not one of what was written
        wrote, moves_why = None, (
            f"says {wrote / 1e6:.0f} MB/s where the device took {rate / 1e6:.0f} MB/s"
        )
    over_count = 0.0  # what the moves wrote beyond what the classes count
    if wrote is None:
        unsure = f"what the moves wrote to it is not available (the count {moves_why})"
    elif failed is None:
        unsure = f"whether a move failed is not available (the count {failed_why})"
    elif failed != 0:
        unsure = (
            f"{failed:.0f} moves failed in the profile, and what they wrote is no "
            "class's count"
        )
    elif wrote > moved * (1 + 1e-9):
        over_count = wrote - moved
        unsure = (
            f"the moves wrote {over_count / 1e6:.2f} MB/s more than the classes count, so "
            "a class's moves may have written more than it counts"
        )
    else:
        unsure = None
    most_moved = rate if wrote is None else wrote
    share = min(most_moved, moved) / moved if moved > 0 else 0.0

    def saves(x):
        """(at least, if every class's moves write the same share of their count, at most),
        bytes a second, for classes that count `x` a second as moved down."""
        if moved <= 0:
            return 0.0, 0.0, 0.0
        if unsure is not None:
            return 0.0, x * share, min(most_moved, x + over_count)
        return max(0.0, min(x, wrote - (moved - x))), x * share, min(wrote, x)

    return saves, unsure, wrote


def pressure(part: Sequence[Mapping], media: Sequence[str]) -> dict:
    """Map each tier to True, False or None when pressure cannot be determined.

    Start the window when the lowest tier reaches its low watermark, allowing
    one percentage point of slack. A tier needs to be at its mark in at least
    90% of those samples. For the last tier of a multi-tier store, the eviction
    counters must also show that the store lost keys to make room.
    """

    def fill(s, tier):
        used = _page_value(
            s["page"],
            catalog.series("mori_umbp_client_capacity_used_bytes", tier=tier),
        )
        cap = _page_value(
            s["page"],
            catalog.series("mori_umbp_client_capacity_total_bytes", tier=tier),
        )
        return None if used is None or not cap else used / cap

    def moved(samples, name, **labels):
        key = catalog.series(name, **labels)
        a, b = (_page_value(s["page"], key) for s in (samples[0], samples[-1]))
        return None if a is None or b is None else b - a

    def evicted(samples, tier):
        # The backend counts caller deletes too. Subtract completed moves
        # from queued evictions and leave room for moves still in flight
        # at either end of the measurement window.
        mine = moved(
            samples, "mori_umbp_backend_ops_total", tier=tier, op="evict", status="ok"
        )
        took = moved(samples, "mori_umbp_client_local_evict_total", event="key")
        above = [
            moved(
                samples, "mori_umbp_backend_ops_total", tier=t, op="evict", status="ok"
            )
            for t in media[:-1]
        ]
        if mine is None or took is None or None in above:
            return None
        rest = min(mine, took - sum(above))
        if rest <= 0:
            return 0.0
        return None if rest <= 2 * in_flight(samples) else rest

    def in_flight(samples):
        """The most keys that can be on their way down at one sample: what the tiers above the
        lowest hold over their low marks at most (all they have above it), in keys of the size
        they hold."""
        keys = 0.0
        for t in media[:-1]:
            cap = _page_value(
                samples[-1]["page"],
                catalog.series("mori_umbp_client_capacity_total_bytes", tier=t),
            )
            low = (state.marks(samples[-1]["state"]).get(t) or (None, 0.9))[1]
            held = [
                x
                for p_ in samples[-1]["state"].get("pools", {}).values()
                for c in p_.get("classes", {}).values()
                for name, x in (c.get("live") or {}).items()
                if name == t and x.get("keys")
            ]
            size = (
                sum(x["bytes"] for x in held) / sum(x["keys"] for x in held)
                if held
                else None
            )
            if not cap or not size:
                return float("inf")  # not told: nothing can be told apart from a move
            keys += math.ceil((1 - low) * cap / size - 1e-9)
        return keys

    def at_mark(s, tier):
        used = fill(s, tier)
        low = (state.marks(s["state"]).get(tier) or (None, 0.9))[1]
        return None if used is None else used >= low - 0.01

    if len(media) > 1:
        at = [at_mark(s, media[-1]) for s in part]
        if None not in at and any(at):
            part = part[at.index(True) :]

    def short(tier):
        at = [at_mark(s, tier) for s in part]
        if None in at:
            return None
        if not any(at):
            return False
        if sum(at) < 0.9 * len(at):
            return None
        if len(media) == 1 or tier != media[-1]:
            return True
        lost = evicted(part, tier)
        if lost is None or (len(part) < 2 and lost > 0):
            return None
        return lost > 0

    return {tier: short(tier) for tier in media}
