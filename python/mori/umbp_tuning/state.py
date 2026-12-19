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
"""Reading the pool-rules state (GetPoolRulesState): the tiers, the tables in force as flat
values, the counters as series, several stores' states as one, and what the library has to know
of a store to tune it (facts(), Facts)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .rules import FIELD, MEDIA, RULE, structural


def marks(st: dict) -> dict:
    """tier -> (high, low) in force, for the tiers whose backends agree (the state lists the
    watermarks per backend; a store without run-time watermarks lists none)."""
    by: dict = {}
    for wm in (st.get("eviction_watermarks") or {}).values():
        by.setdefault(wm.get("tier"), set()).add((wm.get("high"), wm.get("low")))
    return {t: next(iter(pairs)) for t, pairs in by.items() if len(pairs) == 1}


def at_start(st: dict):
    """The state with the tables and watermark pairs the store started with in the place of the
    ones in force (each pool's `table_at_start`, each backend's `at_start`): read() and marks()
    of it give the values at start. None where the store does not tell them."""
    pools, pairs = st.get("pools", {}), st.get("eviction_watermarks") or {}
    if any("table_at_start" not in e for e in pools.values()) or any(
        "at_start" not in w for w in pairs.values()
    ):
        return None
    return {
        **st,
        "pools": {p: {**e, "table": e["table_at_start"]} for p, e in pools.items()},
        "eviction_watermarks": {b: {**w, **w["at_start"]} for b, w in pairs.items()},
    }


def revision(st: dict) -> int:
    """A number that every accepted change of a rule table or of a watermark pair makes larger,
    by whoever made it: the sum of the versions the store counts (a table's, a backend's pair's).
    It starts again when the store does (started_unix_s)."""
    tables = (e.get("table") or {} for e in st.get("pools", {}).values())
    pairs = (st.get("eviction_watermarks") or {}).values()
    return sum(int(x.get("version", 0)) for x in (*tables, *pairs))


def tiers(st: dict) -> tuple:
    """The media this store has, top first: those with watermarks or with live keys of a class.
    A state that lists no watermarks shows a tier only once a key is on it: facts(tiers=) takes
    the deployment's word then."""
    classes = [
        c for e in st.get("pools", {}).values() for c in e.get("classes", {}).values()
    ]
    seen = set(marks(st)) | {t for c in classes for t in c.get("live", {})}
    return tuple(t for t in MEDIA if t in seen)


_tiers_of = tiers  # facts() has an argument of the name


def fault(st: dict):
    """The state's runtime_params["fault.ssd"] as a number; None on a store without it."""
    v = (st.get("runtime_params") or {}).get("fault.ssd")
    v = v.get("value") if isinstance(v, dict) else v
    return float(v) if isinstance(v, (int, float)) else None


def pools(st: dict) -> dict:
    """pool -> its class tags, shortest first then by value ("2" before "10")."""
    return {
        p: tuple(sorted(e.get("classes", {}), key=lambda t: (len(t), t)))
        for p, e in st.get("pools", {}).items()
    }


def flat(st: dict) -> list:
    """The state's counters as series (name, {}, value), named <pool>.<class>.<field>[.<tier>...];
    a list (reuse_by_idle, lost_by_idle) is one series per position, <field>.<i>.
    `<pool>.<class>.puts` is added where the state counts refusals: every put that reached the
    class, stored or refused."""
    out = []

    def walk(prefix, node):
        for key, v in node.items():
            if isinstance(v, dict):
                walk(f"{prefix}.{key}", v)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append((f"{prefix}.{key}", {}, float(v)))
            elif isinstance(v, list):
                out.extend(
                    (f"{prefix}.{key}.{i}", {}, float(x))
                    for i, x in enumerate(v)
                    if isinstance(x, (int, float))
                )

    for pool, entry in st.get("pools", {}).items():
        for tag, c in entry.get("classes", {}).items():
            walk(f"{pool}.{tag}", c)
            if "admitted" in c and "refused" in c:
                out.append(
                    (f"{pool}.{tag}.puts", {}, float(c["admitted"] + c["refused"]))
                )
    if fault(st) is not None:
        out.append(("fault.ssd", {}, fault(st)))
    return out


def _sum(a, b):
    """Two stores' counts of one class as one: numbers added, lists by position, a mean residency
    as the mean of the two."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {
            k: (
                (a[k] + b[k]) / 2
                if k == "mean_residency_s" and k in a and k in b
                else _sum(a[k], b[k]) if k in a and k in b else a.get(k, b.get(k))
            )
            for k in {**a, **b}
        }
    if isinstance(a, list) and isinstance(b, list):
        return [_sum(x, y) for x, y in zip(a, b)] + a[len(b) :] + b[len(a) :]
    numbers = all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)
    )
    return a + b if numbers else a


def join(states: Sequence[dict]) -> dict:
    """The states of several stores as the state of one. A pool's table is the first store's,
    marked "split" where another store's differs in anything but its version; the watermarks are
    listed per store, "<store>:<backend>", so a medium the stores disagree on reads as its
    backends disagreeing do (marks); the stamp is the earliest, the start every store's.
    """
    if len(states) == 1:
        return states[0]

    def body(t):
        return {k: v for k, v in (t or {}).items() if k != "version"}

    joined: dict = {}
    for st in states:
        for name, e in st.get("pools", {}).items():
            if name not in joined:
                joined[name] = {
                    "table": dict(e.get("table") or {}),
                    "classes": e.get("classes", {}),
                }
                continue
            got = joined[name]
            got["classes"] = _sum(got["classes"], e.get("classes", {}))
            if body(got["table"]) != body(e.get("table")):
                got["table"]["split"] = True
            got["table"]["version"] = max(
                got["table"].get("version", 0), (e.get("table") or {}).get("version", 0)
            )
    stamps = [st["now_unix_s"] for st in states if st.get("now_unix_s") is not None]
    return {
        **states[0],
        "pools": joined,
        "now_unix_s": min(stamps) if len(stamps) == len(states) else None,
        "started_unix_s": ",".join(str(st.get("started_unix_s", "")) for st in states),
        "eviction_watermarks": {
            f"{i}:{n}": wm
            for i, st in enumerate(states)
            for n, wm in (st.get("eviction_watermarks") or {}).items()
        },
    }


def read(st: dict, chain: Sequence[str] = ()) -> tuple:
    """(values, versions) in force: `umbp.<pool>.<tag>.<field>` for every class the state lists
    (a chain pool's admit and demote are not values: they are fixed), the watermark pairs of every
    tier but the last, and `umbp.<pool>` -> its table's version."""
    params, versions, pairs = {}, {}, marks(st)
    for pool, entry in st.get("pools", {}).items():
        table = entry.get("table") or {}
        default = {**RULE, **(table.get("default") or {})}
        # split: the stores hold different tables (join); nothing is read back then
        for tag in () if table.get("split") else entry.get("classes", {}):
            rule = {**default, **(table.get("rules") or {}).get(tag, {})}
            params.update(
                {
                    f"umbp.{pool}.{tag}.{f}": rule[f]
                    for f in RULE
                    if pool not in chain or FIELD[f].chain
                }
            )
        versions[f"umbp.{pool}"] = table.get("version", 0)
    for t in tiers(st)[:-1]:
        if t in pairs:
            params[f"umbp.watermarks.{t}.high"] = pairs[t][0]
            params[f"umbp.watermarks.{t}.low"] = pairs[t][1]
    return params, versions


class Demotable:
    """<pool>.<class>.refused_demotable: the refused puts between two reads of the state at both
    of which the class could demote; those of a class that may not demote are expected. Counted
    here, from zero when the store restarts, so the series is always there: a table that switches
    demote off is no missing metric, and the refusals it caused are no violation once demote is
    back on."""

    def __init__(self):
        # (pool, class) -> (boot, refused, demote, refused_demotable) at the last read
        self._ref: dict = {}

    def series(self, st: dict) -> list:
        out, boot = [], st.get("started_unix_s")
        for pool, entry in st.get("pools", {}).items():
            table = entry.get("table") or {}
            for tag, c in entry.get("classes", {}).items():
                if "refused" not in c:
                    continue
                rule = {
                    **(table.get("default") or {}),
                    **(table.get("rules") or {}).get(tag, {}),
                }
                on = rule.get("demote", True)
                boot0, last, was, acc = self._ref.get(
                    (pool, tag), (boot, c["refused"], on, 0.0)
                )
                if boot0 != boot or c["refused"] < last:
                    acc = 0.0
                elif on and was:
                    acc += c["refused"] - last
                self._ref[pool, tag] = (boot, c["refused"], on, acc)
                out.append((f"{pool}.{tag}.refused_demotable", {}, acc))
        return out


def facts(
    st: dict,
    chain: Sequence[str] = ("kv",),
    trigger: Mapping[str, str] | None = None,
    start: Mapping[str, object] | None = None,
    tiers: Sequence[str] | None = None,
) -> dict:
    """What catalog() needs to know of this store, from one read of its state: its pools and
    their classes, which pools are chain pools, its tiers, each tier's offload trigger (the
    policy file's; `trigger` gives it, on_evict where it does not) and the watermark pairs.
    `start`: values that were in force before anybody tuned (a table of an earlier start, or
    the policy file's watermarks); its watermarks stand in for the ones read, and are the
    only ones of a store whose state lists none.
    `tiers`: the deployment's media, top first, where the caller knows them. A state without
    watermarks shows a tier only once a key is on it, so a store that has demoted nothing yet
    reads as one tier, and the knobs change when its first key goes down."""
    found, start, trigger = pools(st), start or {}, trigger or {}
    media = _tiers_of(st) if tiers is None else tuple(tiers)
    read = marks(st)
    pairs = {}
    for t in media:
        pair = tuple(
            start.get(f"umbp.watermarks.{t}.{w}", v)
            for w, v in zip(("high", "low"), read.get(t, (None, None)))
        )
        if None not in pair:
            pairs[t] = pair
    out = {
        "umbp.pools": found,
        "umbp.chain_pools": tuple(p for p in chain if p in found),
        "umbp.tiers": media,
        "umbp.offload_trigger": {t: trigger.get(t, "on_evict") for t in media},
        "umbp.watermarks": pairs,
        "umbp.counts_refusals": any(
            "refused" in c
            for e in st.get("pools", {}).values()
            for c in e.get("classes", {}).values()
        ),
        "umbp.counts_reads_by_tier": any(
            "reads_by_tier" in c
            for e in st.get("pools", {}).values()
            for c in e.get("classes", {}).values()
        ),
        "umbp.rule_defaults": {
            p: {**RULE, **((e.get("table") or {}).get("default") or {})}
            for p, e in st.get("pools", {}).items()
        },
    }
    if fault(st) is not None:
        out["umbp.fault"] = True
    return out


@dataclass(frozen=True)
class Facts:
    """One store as the catalogue, the proposals and the tuner need it: facts() and what the
    deployment adds, read once and handed on whole. `given` is the mapping it was read from, for
    the keys that are one module's own (catalog.catalog lists them all)."""

    pools: Mapping[str, tuple]  # pool -> its class tags
    chain: frozenset  # the pools whose classes hold prefix chains
    tiers: tuple  # the media, top first
    trigger: Mapping[str, str]  # tier -> on_evict | watermark
    marks: Mapping[str, tuple]  # tier -> (high, low) before anybody tuned
    counts_refusals: (
        bool  # the state counts refused puts (taken as yes where it is not said)
    )
    counts_reads_by_tier: bool  # ... and reads by the tier they came from
    rule_defaults: Mapping[str, Mapping]  # pool -> its table's default rule
    fault: bool  # the store reports SSD IO faults
    given: Mapping[str, object]

    @classmethod
    def of(cls, facts: Mapping[str, object]) -> "Facts":
        return cls(
            pools={p: tuple(tags) for p, tags in facts.get("umbp.pools", {}).items()},
            chain=frozenset(facts.get("umbp.chain_pools", ())),
            tiers=tuple(facts.get("umbp.tiers", ())),
            trigger=facts.get("umbp.offload_trigger", {}),
            marks=facts.get("umbp.watermarks", {}),
            counts_refusals=bool(facts.get("umbp.counts_refusals", True)),
            counts_reads_by_tier=bool(facts.get("umbp.counts_reads_by_tier", True)),
            rule_defaults=facts.get("umbp.rule_defaults") or {},
            fault=bool(facts.get("umbp.fault")),
            given=facts,
        )

    @property
    def top(self) -> str:
        return self.tiers[0] if self.tiers else ""

    def structural(self, p: Mapping[str, object]) -> list:
        """rules.structural() of this store: why a complete set of values cannot be written."""
        return structural(p, self.pools, self.chain, self.tiers, self.marks)
