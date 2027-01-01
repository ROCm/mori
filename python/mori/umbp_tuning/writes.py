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

from .rules import FIELD, MARK_STEP, RULE
from .state import marks, read


def rule_name(name: str):
    """(pool, tag, field) of `umbp.<pool>.<tag>.<field>` where it names a rule field of a class
    (a tag that is a number, a field of RULE); None for anything else: a watermark, a shape's
    parameter (`umbp.<pool>.shape.<axis>`, to be expanded into weights first), a metric.
    """
    parts = name.split(".")
    if len(parts) != 4 or parts[0] != "umbp" or not parts[2].isdigit():
        return None
    return (parts[1], parts[2], parts[3]) if parts[3] in RULE else None


def class_name(name: str) -> str:
    """The library's name of a class (`umbp.<pool>.<tag>`) for that or for the settings
    document's (`<pool>.<tag>`). The two are told apart by their parts, so `umbp.20` is the
    class 20 of a pool named `umbp`.
    """
    return name if name.count(".") == 2 else "umbp." + name


def by_pool(values: Mapping[str, object]) -> dict:
    """pool -> its rule values of `values` (`umbp.<pool>.<tag>.<field>`): one table_write() and
    one write a pool, for a change that spans pools. Watermarks are left out (marks_plan takes
    them); a name that is neither raises ValueError, a shape's parameter among them: expand it
    into weights first (catalog's Shape.expand)."""
    out: dict = {}
    for name, v in values.items():
        rule = rule_name(name)
        if rule is not None:
            out.setdefault(rule[0], {})[name] = v
        elif not name.startswith("umbp.watermarks."):
            raise ValueError(f"not a rule field of a class: {name}")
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
    another pool raises ValueError, and so does a name that is no rule field of a class (a
    shape's parameter, to be expanded first): a table is one pool's rules, and values of
    several pools go through by_pool() first."""
    foreign = sorted(n for n in values if (rule_name(n) or ("",))[0] != pool)
    if foreign:
        raise ValueError(
            f"not rule fields of pool {pool!r}'s classes: {', '.join(foreign)}"
        )
    table = st["pools"][pool].get("table") or {}
    if table.get("split"):
        raise ValueError(
            f"Cannot replace split tables for {pool!r} from a combined state"
        )
    in_force = read(st, chain)[0]
    if all(in_force.get(n) == v for n, v in values.items()):
        return None
    default = {**RULE, **(table.get("default") or {})}
    rules = {t: {**default, **r} for t, r in (table.get("rules") or {}).items()}
    for name, v in values.items():
        tag, fld = name.split(".")[2:]
        whole = FIELD[fld].kind == "ladder"  # its steps are whole numbers
        rules.setdefault(tag, dict(default))[fld] = int(v) if whole else v
    return {"policy": policy, "default": default, "rules": rules}


def marks_plan(st: dict, values: Mapping[str, float], start: dict | None = None):
    """(error, tier -> [high, low] to set) for `values` (`umbp.watermarks.<tier>.<high|low>`).
    A watermark may drop by at most MARK_STEP in one write: a drop evicts at once. `start`: the
    state as the store started (state.at_start); a drop that ends no lower than the value the
    store started with is taken whatever its size: that pair is the operator's own."""
    old, want, began = marks(st), {}, marks(start) if start else {}
    for name, v in values.items():
        tier, which = name.split(".")[2:]
        if tier not in old:
            return f"tier {tier}: its backends' watermarks disagree or are missing", {}
        want.setdefault(tier, list(old[tier]))[which == "low"] = v
    for tier, pair in want.items():
        floor = began.get(tier, (None, None))
        if any(
            o - n > MARK_STEP + 1e-9 and (s is None or n < s - 1e-9)
            for o, n, s in zip(old[tier], pair, floor)
        ):
            return (
                f"invalid: tier {tier}: a watermark may drop by at most {MARK_STEP} in one write",
                {},
            )
    return "", {t: pair for t, pair in want.items() if tuple(pair) != tuple(old[t])}
