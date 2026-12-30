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
"""Read a single UMBP store's counters and bound its SSD write savings."""

from __future__ import annotations

import math
import numbers
from typing import Mapping, Sequence

from . import rules, state, writes
from .autotune import _SERIES

WRITE_BUDGET = "umbp.ssd_write_budget_tb_per_day"
WRITE_SPENT = "umbp.ssd_write_spent_bytes"
WRITE_LEFT = "umbp.ssd_write_left_s"
WRITE_OTHERS = "umbp.ssd_write_other_bytes_per_s"
WRITE_OTHERS_SPENT = "umbp.ssd_write_other_spent_bytes"
DAY = 86400


def real(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def bad_fact(facts: Mapping):
    for name in (
        WRITE_BUDGET,
        WRITE_SPENT,
        WRITE_LEFT,
        WRITE_OTHERS,
        WRITE_OTHERS_SPENT,
    ):
        if name in facts:
            x = facts[name]
            if not real(x) or x < 0 or (name == WRITE_LEFT and x > DAY):
                return name
    return None


def in_force(st: dict) -> dict:
    """Effective settings, excluding version numbers and policy names."""
    return {
        "tables": {
            p: {k: (entry.get("table") or {}).get(k) for k in ("default", "rules")}
            for p, entry in st.get("pools", {}).items()
        },
        "pairs": {
            b: (wm.get("high"), wm.get("low"))
            for b, wm in (st.get("eviction_watermarks") or {}).items()
        },
    }


def moved(a: dict, b: dict) -> bool:
    """A pool can first appear when its first key arrives."""
    old, new = in_force(a), in_force(b)
    return any(
        old[k][n] != new[k][n] for k in old for n in old[k].keys() & new[k].keys()
    )


def _valid(values, counter=True):
    return all(real(x) and x >= 0 for x in values) and (
        not counter or all(a <= b for a, b in zip(values, values[1:]))
    )


def _diff(values):
    return [b - a for a, b in zip(values, values[1:])]


def _steps(records, field):
    """Absent before class creation means zero. A missing counter is unknown."""
    values = [0 if row is None else row.get(field) for row in records]
    return _diff(values) if _valid(values) else None


def _vector(records, field):
    """Difference by histogram bucket or tier, checking each counter independently."""
    rows = [r[field] for r in records if r is not None and field in r]
    if not rows or len(rows) != sum(r is not None for r in records):
        return None
    histogram = field.endswith("_by_idle")
    if histogram:
        if any(
            not isinstance(v, (list, tuple)) or len(v) != rules.IDLE_BUCKETS
            for v in rows
        ):
            return None
        rows = [dict(enumerate(v)) for v in rows]
    if not all(isinstance(v, Mapping) for v in rows):
        return None
    out = {}
    for key in set().union(*rows):
        values = [v.get(key, 0) for v in rows]
        if not _valid(values):
            return None
        out[key] = values[-1] - (values[0] if records[0] is not None else 0)
    return [out[i] for i in range(rules.IDLE_BUCKETS)] if histogram else out


def histories(samples, *, rates=True):
    """Only class lifetimes can span changes to policy, never rate estimates."""
    times = [s["t"] for s in samples]
    if (
        len(times) < 2
        or not all(map(real, times))
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Need at least two samples with increasing timestamps")
    states = [s["state"] for s in samples]
    if len({st.get("started_unix_s") for st in states}) != 1:
        raise ValueError("Store restarted during the profile")
    if rates and any(moved(a, b) for a, b in zip(states, states[1:])):
        raise ValueError("Rules or watermarks changed during the profile")
    rows = {}
    for i, st in enumerate(states):
        for pool, entry in st["pools"].items():
            for tag, row in entry["classes"].items():
                name = f"umbp.{pool}.{tag}"
                if name not in rows:
                    if not writes.rule_name(f"{name}.admit"):
                        raise ValueError(f"Invalid class name {name}")
                    rows[name] = [None] * i
                series = rows[name]
                if len(series) != i or not isinstance(row, Mapping):
                    raise ValueError(f"{name} has an incomplete history")
                series.append(row)
    if not rows or any(len(h) != len(samples) for h in rows.values()):
        raise ValueError("No classes or a class disappeared during the profile")
    return rows


def first_seen(samples, name, records):
    """First positive declaration observed on this boot, even if traffic stops."""
    count = "declared" if any(r and "declared" in r for r in records) else "admitted"
    if _steps(records, count) is None:
        return None
    for s, row in zip(samples, records):
        if row and row[count]:
            start = s.get("_first_seen", {}).get(name, s["t"])
            return start if real(start) and start <= s["t"] else None
    return None


def _carry(samples):
    """Keep only each class's first observation on the new window's first sample."""
    try:
        rows = histories(samples, rates=False)
    except (AttributeError, KeyError, TypeError, ValueError):
        return samples[-1]  # No history across an invalid interval.
    seen = {}
    for name, records in rows.items():
        start = first_seen(samples, name, records)
        if start is not None:
            seen[name] = start
    return dict(samples[-1], _first_seen=seen)


def generation(st: dict) -> tuple:
    return st.get("started_unix_s"), state.revision(st)


def append_sample(samples, sample):
    """Reset the rate window on a rule change. Class counters survive it."""
    if samples:
        boot, revision = generation(samples[-1]["state"])
        new_boot, new_revision = generation(sample["state"])
        if boot != new_boot or revision != new_revision:
            if boot is not None and boot == new_boot and revision < new_revision:
                sample = _carry([*samples, sample])
            samples.clear()
        elif len(samples) == samples.maxlen:
            samples[1] = _carry((samples[0], samples[1]))
    samples.append(sample)


def class_stats(records, fields, seconds, media):
    """Read rates in bytes/s. A class with no reads can still have reinsertions."""

    def delta(key):
        steps = _steps(records, key)
        return None if steps is None else sum(steps)

    held, keys = {}, 0
    for row in records:
        if row is None:
            continue
        for tier, v in row["live"].items():
            n, b = v["keys"], v["bytes"]
            if not _valid((n, b), counter=False) or (b and not n):
                raise ValueError("Invalid live keys or bytes")
            held[tier] = held.get(tier, 0) + b / len(records)
            keys += n
    size = sum(held.values()) * len(records) / keys if keys else 0
    reuse = _vector(records, "reuse_by_idle")
    lost = _vector(records, "lost_by_idle")
    by_tier = _vector(records, "reads_by_tier")
    accesses = sum(reuse) if reuse is not None else None
    if "read_bytes" in fields:
        total, reads, touches = delta("read_bytes"), delta("reads"), delta("touches")
        if total is None or (
            "reads" in fields and (reads is None or bool(reads) != bool(total))
        ):
            raise ValueError("Missing or inconsistent read_bytes and reads")
        # With zero hits, estimate the bytes of reinserted keys from live keys.
        # Missing read counts still leave the size of a measured read unknown.
        if reads:
            size = total / reads
        elif reads is None:
            size = None
        split = _vector(records, "read_bytes_by_tier")
        if (
            split is not None
            and "reads_by_tier" in fields
            and (
                by_tier is None
                or any(
                    bool(by_tier.get(t)) != bool(split.get(t))
                    for t in set(split) | set(by_tier)
                )
            )
        ):
            split = None
        if ("touches" in fields and touches is None) or (
            reads is not None
            and accesses is not None
            and (
                accesses < reads or touches is not None and accesses != reads + touches
            )
        ):
            reuse = None
    else:
        if accesses is None or (accesses and not size):
            raise ValueError("Need reuse_by_idle and a mean key size to estimate reads")
        total = accesses * size
        split = None if by_tier is None else {t: n * size for t, n in by_tier.items()}
    if split is not None and (
        sum(split.values()) > total
        or any(t not in media and n for t, n in split.items())
    ):
        split = None
    shape = None
    if reuse is not None and (accesses or not total):
        shape = [total / seconds * v / (accesses or 1) for v in reuse]
    put, moved_bytes = delta("admitted_bytes"), delta("demoted_bytes")
    stay = records[-1].get("mean_residency_s")
    return {
        "held": held,
        "stay": stay if real(stay) and stay > 0 else None,
        "put": None if put is None else put / seconds,
        "moved": None if moved_bytes is None else moved_bytes / seconds,
        "read": total / seconds,
        "reads_by_idle": shape,
        "asked": reuse,
        "reads_by_tier": (
            None if split is None else {t: v / seconds for t, v in split.items()}
        ),
        "tier_untold": (total - sum((split or {}).values())) / seconds,
        "gone_by_idle": [v * size / seconds for v in lost] if lost and size else None,
    }


def metrics(samples):
    """Index by full label set. Check continuity before summing across backends."""
    series = {}
    for i, sample in enumerate(samples):
        for key, value in sample["page"].items():
            name, _, raw = key.partition("{")
            labels = frozenset(_SERIES.findall(raw))
            group = series.setdefault(name, {})
            if labels not in group:
                group[labels] = [None] * len(samples)
            values = group[labels]
            values[i] = value if values[i] is None else float("nan")

    def read(name, **labels):
        matches = [v for k, v in series.get(name, {}).items() if labels.items() <= k]
        if not matches:
            return None
        if not all(_valid(v, counter=name.endswith("_total")) for v in matches):
            raise ValueError(f"Incomplete or reset series for {name} {labels}")
        return list(map(sum, zip(*matches)))

    return read


def pressure(samples: Sequence[Mapping], media: Sequence[str], metric=None) -> dict:
    """Require sustained occupancy and real evictions to predict recovered reads."""
    metric = metric or metrics(samples)
    marks = state.marks(samples[-1]["state"])
    unknown = dict.fromkeys(media)
    try:
        full = {}
        margin = 0
        for t in media:
            used = metric("mori_umbp_client_capacity_used_bytes", tier=t)
            cap = metric("mori_umbp_client_capacity_total_bytes", tier=t)
            if not used or not cap or any(not c or u > c for u, c in zip(used, cap)):
                return unknown
            low = marks.get(t, (None, 0.9))[1]
            full[t] = [u / c >= low - 0.01 for u, c in zip(used, cap)]
            if t != media[-1]:
                # Allow for evictions in flight at both ends of the window.
                live = [
                    row["live"][t]
                    for p in samples[-1]["state"]["pools"].values()
                    for row in p["classes"].values()
                    if t in row["live"]
                ]
                size = sum(v["bytes"] for v in live) / (
                    sum(v["keys"] for v in live) or 1
                )
                margin += (
                    math.ceil((1 - low) * cap[-1] / size - 1e-9) if size else math.inf
                )
        bottom = media[-1]
        start = full[bottom].index(True) if len(media) > 1 and any(full[bottom]) else 0
        result = {}
        for t, flags in full.items():
            hits = sum(flags[start:])
            result[t] = None if 0 < hits < 0.9 * len(flags[start:]) else bool(hits)
        if len(media) > 1 and result[bottom]:
            # Backend evictions include deletes. Cross-check against local reclamation.
            local = metric("mori_umbp_client_local_evict_total", event="key")
            evicted = [
                metric("mori_umbp_backend_ops_total", tier=t, op="evict", status="ok")
                for t in media
            ]
            if not local or None in evicted:
                result[bottom] = None
            else:
                *above, last = [v[-1] - v[start] for v in evicted]
                lost = min(last, local[-1] - local[start] - sum(above))
                result[bottom] = None if 0 < lost <= 2 * margin else lost > 0
        return result
    except ValueError:
        return unknown


def ssd_account(samples, media, facts, metric):
    """Account for writes already spent and the remaining time in the day."""
    if bad := bad_fact(facts):
        raise ValueError(f"Invalid {bad}")
    if WRITE_SPENT not in facts:
        raise ValueError(f"Missing {WRITE_SPENT}")
    if (WRITE_OTHERS in facts) != (WRITE_OTHERS_SPENT in facts):
        raise ValueError("Other writers require both a write rate and prior spend")
    counts = metric("mori_umbp_backend_medium_bytes_total", event="device_write")
    if not counts or media[-1] != "SSD" or len(media) < 2:
        raise ValueError("Missing SSD device_write counters")
    elapsed = samples[-1]["t"] - samples[0]["t"]
    left = facts.get(WRITE_LEFT, max(0, DAY - elapsed))
    low = high = counts[-1] - counts[0]
    rate = high / elapsed
    if DAY - left < elapsed:
        if facts[WRITE_SPENT]:
            raise ValueError(
                "Prior spend supplied for a day starting inside the profile"
            )
        # If the window spans midnight, the crossing interval may belong to either day.
        start = samples[-1]["t"] - (DAY - left)
        i = next(i for i, s in enumerate(samples) if s["t"] >= start)
        low = counts[-1] - counts[i]
        high = counts[-1] - counts[i - 1] if samples[i]["t"] > start else low
    return {
        "rate": rate,
        "left": left,
        "low": low,
        "high": high,
        "prior": facts[WRITE_SPENT] + facts.get(WRITE_OTHERS_SPENT, 0),
        "future": rate + facts.get(WRITE_OTHERS, 0),
    }


def ssd_credit(rows, metric, seconds):
    """Attribute actual move writes only when all intervals reconcile.

    Class counters count whole pages. Give the other classes their entire
    page allowance before crediting any savings to a policy.
    Older stores may omit the aggregate count of successful moves. In that
    case attribution assumes the recorded classes account for every move.
    """

    def changes(name, **labels):
        v = metric(name, **labels)
        return None if v is None else _diff(v)

    written = changes("mori_umbp_backend_medium_bytes_total", event="device_write")
    moved_bytes = changes("mori_umbp_client_tier_move_write_bytes_total", medium="SSD")
    failed = changes("mori_umbp_client_tier_transitions_total", outcome="failed")
    succeeded = changes("mori_umbp_client_tier_transitions_total", outcome="succeeded")
    if moved_bytes is None or failed is None or any(failed):
        raise ValueError("Move write counters missing or moves failed")
    moves = [0] * len(written)
    for field, metric_name in (("demoted", "offloaded"), ("promoted", "promoted")):
        payload = changes(f"mori_umbp_client_tier_{metric_name}_bytes_total")
        if field == "promoted" and not any(
            field in r or "promoted_bytes" in r for h in rows.values() for r in h if r
        ):
            if any(payload or ()):
                raise ValueError("Unattributed promotion")
            continue
        keys, amounts = [0] * len(written), {}
        for name, records in rows.items():
            counts, sizes = _steps(records, field), _steps(records, field + "_bytes")
            if (
                counts is None
                or sizes is None
                or any(bool(k) != bool(b) or k > b for k, b in zip(counts, sizes))
            ):
                raise ValueError(f"Incomplete {field} counters for {name}")
            keys = [a + b for a, b in zip(keys, counts)]
            amounts[name] = sizes
        totals = list(map(sum, zip(*amounts.values())))
        if payload is not None and any(
            not k <= p <= b for k, p, b in zip(keys, payload, totals)
        ):
            raise ValueError(f"Inconsistent {field} payload")
        if field == "promoted" and any(keys) and payload is None:
            raise ValueError("Missing promoted bytes")
        moves = [a + b for a, b in zip(moves, keys)]
        if field == "demoted":
            demoted, capacity = amounts, totals
    if succeeded is not None and succeeded != moves:
        raise ValueError("Successful moves disagree with class counts")
    if any(m > min(w, b) for m, w, b in zip(moved_bytes, written, capacity)):
        raise ValueError("SSD moves exceed device or class writes")

    def savings(stopped):
        low = mid = high = 0
        for i, (wrote, total) in enumerate(zip(moved_bytes, capacity)):
            cut = sum(demoted[name][i] for name in stopped)
            low += max(0, wrote - (total - cut))
            mid += wrote * cut / total if total else 0
            high += min(wrote, cut)
        return low / seconds, mid / seconds, high / seconds

    note = (
        None
        if succeeded is not None
        else "Assumes all SSD moves belong to recorded classes."
    )
    return savings, note
