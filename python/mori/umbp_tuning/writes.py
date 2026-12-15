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
"""Turning a few changed values into what a store is sent: a whole table for a pool, or the
watermark pairs to set. The store takes a table or a pair whole or not at all, and replaces a
table without comparing versions, so the checks a single writer needs are made here."""

from __future__ import annotations

from typing import Mapping, Sequence

from .rules import MARK_STEP, RULE
from .state import marks, read


def by_pool(values: Mapping[str, object]) -> dict:
    """pool -> its rule values of `values` (`umbp.<pool>.<tag>.<field>`), watermarks left out:
    one table_write() and one write a pool, for a change that spans pools."""
    out: dict = {}
    for name, v in values.items():
        parts = name.split(".")
        if len(parts) == 4 and parts[1] != "watermarks":
            out.setdefault(parts[1], {})[name] = v
    return out


def table_write(
    st: dict,
    pool: str,
    values: Mapping[str, object],
    policy: str,
    chain: Sequence[str] = (),
):
    """The table to send for `values` (`umbp.<pool>.<tag>.<field>` -> value, all of one pool), or
    None when every one of them is in force already. Rules of the classes that are not written
    stay as they are; `policy` is the free text the table carries (who wrote it). A value of
    another pool raises ValueError: a table is one pool's, and values of several go through
    by_pool() first."""
    foreign = sorted(n for n in values if n.split(".")[1:2] != [pool])
    if foreign:
        raise ValueError(f"not values of pool {pool!r}: {', '.join(foreign)}")
    table = st["pools"][pool].get("table") or {}
    in_force = read(st, chain)[0]
    if all(in_force.get(n) == v for n, v in values.items()):
        return None
    default = {**RULE, **(table.get("default") or {})}
    rules = {t: {**default, **r} for t, r in (table.get("rules") or {}).items()}
    for name, v in values.items():
        tag, fld = name.split(".")[2:]
        rules.setdefault(tag, dict(default))[fld] = int(v) if fld == "retain_s" else v
    return {"policy": policy, "default": default, "rules": rules}


def marks_plan(st: dict, values: Mapping[str, float]):
    """(error, tier -> [high, low] to set) for `values` (`umbp.watermarks.<tier>.<high|low>`).
    A watermark may drop by at most MARK_STEP in one write: a drop evicts at once."""
    old, want = marks(st), {}
    for name, v in values.items():
        tier, which = name.split(".")[2:]
        if tier not in old:
            return f"tier {tier}: its backends' watermarks disagree or are missing", {}
        want.setdefault(tier, list(old[tier]))[which == "low"] = v
    for tier, pair in want.items():
        if any(o - n > MARK_STEP + 1e-9 for o, n in zip(old[tier], pair)):
            return (
                f"invalid: tier {tier}: a watermark may drop by at most {MARK_STEP} in one write",
                {},
            )
    return "", {t: pair for t, pair in want.items() if tuple(pair) != tuple(old[t])}
