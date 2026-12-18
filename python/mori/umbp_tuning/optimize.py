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
"""Choose one complete rule table across all objectives and resource limits.

    profile -> snapshot() -> actions()   one action per class, including no change
    metrics(cluster)                     reads, ssd_writes and tier fill estimates
    decide(actions, metrics, objectives, limits) -> one policy and its rationale

This opt-in API leaves autotune.tune() unchanged. Each candidate is scored as
a whole. It must meet every limit at the conservative end of its estimate
before its objective score can win.

Records (plain dicts):
  estimate   {"value", "low", "high", "why"}: value None = not known (`why` says so); low and
             high are the ends it lies between; "note" = what it leaves out. Finite numbers
             with low <= value <= high, both ends told, or it is taken as not known.
             "proxy": why the figure stands in for the quantity and bounds nothing: it
             scores an objective, and a limit on it is unresolved.
             "open_high": why the quantity may be over `high` by what is not counted:
             "at most" is then not met and "at least" not refuted
  metric     {"name", "unit", "horizon", "estimate": settings -> {scope: estimate}}
  objective  {"metric", "scope", "more": bool, "scale", "weight"}: points = weight * (+-value) / scale
  limit      {"metric", "scope", "at_most" | "at_least", "unit"}: a bound in the metric's unit,
             which the limit has to name
  action     {"name", "choices": [{"settings": {...}, "size": n}, ...]}: one choice is taken,
             whatever stores it applies to; {} is "as it is". "withheld": why choices were
             not offered for want of evidence (then "no policy fits" cannot be said)
  scope      any hashable: ("node", n), ("device", d), ("cluster", "")

A new goal or a new limit is a metric record and an objective or limit record from the caller:
nothing below decide() or in the candidates changes for it.
"""

from __future__ import annotations

import itertools
import json
import math
from typing import Callable, Mapping, Sequence

from . import _optimizer_profile as profile
from . import autotune, catalog, rules, state, writes

MOST = 20000  # policies judged one by one; over that the search is a beam, and says so
CONTROLS = ("weight", "retain_s", "demote", "admit")
# how much of a store's behaviour a choice changes: among equal scores the smaller wins
SIZE = {"weight": 1, "retain_s": 1, "demote": 2, "admit": 3}
POLICY = "optimize"
CLUSTER = ("cluster", "")
YOUNG = "its keys have not been there for one stay of theirs yet"
# Evidence a class's choices wait for (actions()' `withheld`): then "no policy fits" is not said.
NO_STAY = "how long its keys stay is not told"
NO_AGE = "how long it has been there is not told"
NO_BUCKETS = (
    "of retain_s, since the state does not tell the idle times its buckets end at"
)
WAITS = (YOUNG, NO_STAY, NO_AGE)
CHAIN_CLASS = "a chain pool's class"
PROXY = (
    "the store does not tell the bytes read: keys asked for again (touches among them, "
    "where it has them) x the mean key held stand in for them"
)
REGAIN = (
    "what freed space would bring back is a model where it is counted (keys asked for "
    "again after a drop x the bytes of one read of their class) and is not counted for "
    "every class"
)
# Stores that write to one drive have to count the same day: the end of each one's profile
# plus the seconds it says are left, on the clock their samples share, within this many
# seconds. (The samples' times are taken to be on one clock: unix time.)
DAY_SLACK_S = 5.0
BYTES, BYTES_PER_S, SHARE = "bytes", "bytes/s", "share of capacity"


# ----------------------------------------------------------------------------------- the decision
def est(
    value, low=None, high=None, why=None, note=None, proxy=None, open_high=None
) -> dict:
    """An estimate. Not known: est(None, why=...). `proxy`: why it supports no bound;
    `open_high`: why its high end is no bound."""
    out = {
        "value": value,
        "low": value if low is None else low,
        "high": value if high is None else high,
        "why": why,
    }
    if note:
        out["note"] = note
    if proxy:
        out["proxy"] = proxy
    if open_high:
        out["open_high"] = open_high
    return out


def decide(
    actions: Sequence[Mapping],
    metrics: Sequence[Mapping],
    objectives: Sequence[Mapping],
    limits: Sequence[Mapping] = (),
    most: int = MOST,
) -> dict:
    """The complete policy (one choice per action) that fits every limit and scores highest,
    and why: {"outcome", "settings", "choices", "score", "metrics", "limits", "gaps",
    "limiting", "nearest", "together", "search", "text"}.

    outcome  "chosen" (settings {} = as it is); "no policy fits" (every policy was tried and
             each is over a limit); "not enough evidence" (no policy is known to fit, or the
             objectives are not known for the policy in force, or none fits and choices were
             withheld for want of evidence); "search ended" (a bounded
             search found none that fits: others may); "cannot be asked" (a metric that is not
             there, a unit that is not the metric's)
    A limit is met only where the estimate's conservative end is within the bound at the
    limit's scope; a policy is refuted only where the favourable end is beyond it. The two
    comparisons are exact: no bound is met or refuted by being near. An estimate that cannot
    be (_sound) is not known. Scores
    equal to 12 digits: the policy in force, then fewer settings changed, then the milder
    ones (the choices' `size`), then the settings' own text. The order of any input changes
    nothing."""
    why = _asked(actions, metrics, objectives, limits, most)
    if why is not None:
        return _stop(why)
    known = {m["name"]: m for m in metrics}
    if len(known) != len(metrics):
        names = [m["name"] for m in metrics]
        twice = sorted({n for n in names if names.count(n) > 1})
        return _stop(
            f"two metrics are named {', '.join(twice)}: one would hide the other, "
            "nothing is decided"
        )
    for x in (*objectives, *limits):
        m = known.get(x["metric"])
        if m is None:
            return _stop(f"no metric {x['metric']!r} to judge by: nothing is decided")
        if x.get("unit", m["unit"]) != m["unit"]:
            return _stop(
                f"{x['metric']} is in {m['unit']} and was asked for in {x['unit']}: "
                "nothing is decided"
            )
    for lim in limits:
        if ("at_most" in lim) == ("at_least" in lim):
            return _stop(
                f"a limit on {lim['metric']} needs one bound: nothing is decided"
            )
        bound = lim["at_most"] if "at_most" in lim else lim["at_least"]
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not math.isfinite(bound)
        ):
            return _stop(
                f"the bound {bound!r} on {lim['metric']} is no number: nothing is decided"
            )
    acts = sorted(
        ({"name": a["name"], "choices": _choices(a)} for a in actions),
        key=lambda a: a["name"],
    )
    withheld = sorted(
        f"{a['name']}: no choice is offered: {a['withheld']}"
        for a in actions
        if a.get("withheld")
    )
    used = sorted({x["metric"] for x in (*objectives, *limits)})
    judged: dict = {}

    def judge(picked: tuple) -> dict:
        if picked not in judged:
            settings: dict = {}
            for a, i in zip(acts, picked):
                settings.update(a["choices"][i]["settings"])
            told = {n: _told(known[n]["estimate"](settings)) for n in used}
            checks = [
                _check(lim, told[lim["metric"]].get(lim["scope"])) for lim in limits
            ]
            points = [_points(o, told[o["metric"]].get(o["scope"])) for o in objectives]
            verdicts = {c["verdict"] for c in checks}
            judged[picked] = {
                "picked": picked,
                "settings": settings,
                "told": told,
                "checks": checks,
                "points": points,
                "fits": (
                    "no"
                    if "over" in verdicts
                    else "unresolved" if "unresolved" in verdicts else "yes"
                ),
                "score": None if None in points else _sum(points),
                "size": sum(a["choices"][i]["size"] for a, i in zip(acts, picked)),
                "beyond": sum(c["beyond"] for c in checks),
            }
        return judged[picked]

    def order(j):  # the best first
        return (
            -float(f"{j['score']:.12g}"),
            any(j["picked"]),  # the policy in force before any other
            len(j["settings"]),  # then fewer changes
            j["size"],  # then the milder ones
            _text(j["settings"]),
        )

    sizes = [len(a["choices"]) for a in acts]
    whole = math.prod(sizes)
    now = judge(tuple(0 for _ in acts))
    if whole <= most:
        for picked in itertools.product(*(range(n) for n in sizes)):
            judge(picked)
        kind = "all"
    else:
        _beam(acts, judge, most)
        kind = "bounded"
    scored = [j for j in judged.values() if j["score"] is not None]
    good = [j for j in scored if j["fits"] == "yes"]
    best = min(good, key=order) if good and now["score"] is not None else None
    if best is not None:
        outcome = "chosen"
    elif now["score"] is None or any(j["fits"] != "no" for j in judged.values()):
        outcome = "not enough evidence"
    elif withheld:  # what was not offered might have fitted
        outcome = "not enough evidence"
    else:
        outcome = "no policy fits" if kind == "all" else "search ended"
    top = min(scored, key=order) if scored else None
    nearest = min(
        judged.values(), key=lambda j: (j["beyond"], j["size"], _text(j["settings"]))
    )
    return _explain(
        outcome,
        acts,
        known,
        objectives,
        limits,
        now,
        best,
        top if top is not best else None,
        nearest if best is None else None,
        _together(acts, judge, best, now) if best is not None else [],
        {"kind": kind, "tried": len(judged), "of": whole},
        withheld,
    )


def _asked(actions, metrics, objectives, limits, most):
    """Why a request cannot be judged at all, or None: a record that lacks a field, or holds
    what cannot be one (a scale of 0, a size that is no count, two actions of one name).
    """
    number = profile.real
    if isinstance(most, bool) or not isinstance(most, int) or most < 1:
        return (
            f"`most` is {most!r}, not a whole number of 1 or more: nothing is decided"
        )
    for m in metrics:
        if (
            not isinstance(m, Mapping)
            or m.get("name") is None
            or "unit" not in m
            or not callable(m.get("estimate"))
        ):
            return (
                "a metric needs a name, a unit and a function that estimates: nothing is "
                "decided"
            )
    for kind, records in (("an objective", objectives), ("a limit", limits)):
        for x in records:
            if not isinstance(x, Mapping) or "metric" not in x or "scope" not in x:
                return f"{kind} needs a metric and a scope: nothing is decided"
            try:
                hash(x["scope"])
                hash(x["metric"])
            except TypeError:
                return (
                    f"the scope {x['scope']!r} of {kind} on {x['metric']!r} cannot be "
                    "looked up: nothing is decided"
                )
    for o in objectives:
        scale, weight = o.get("scale", 1.0), o.get("weight", 1.0)
        if not number(scale) or scale <= 0:
            return (
                f"the scale {scale!r} of the objective on {o['metric']} is no number above "
                "0: nothing is decided"
            )
        if not number(weight):
            return (
                f"the weight {weight!r} of the objective on {o['metric']} is no finite "
                "number: nothing is decided"
            )
    for lim in limits:
        if "unit" not in lim:
            return f"the limit on {lim['metric']} names no unit: nothing is decided"
    names = []
    for a in actions:
        if (
            not isinstance(a, Mapping)
            or a.get("name") is None
            or not isinstance(a.get("choices"), (list, tuple))
            or not all(isinstance(c, Mapping) for c in a["choices"])
        ):
            return "an action needs a name and a list of choices: nothing is decided"
        names.append(a["name"])
        for c in a["choices"]:
            if "settings" not in c:
                continue
            size = c.get("size", 1)
            if not isinstance(c["settings"], Mapping) or not number(size) or size < 0:
                return (
                    f"a choice of {a['name']} has settings that are no mapping or a size "
                    f"({size!r}) that is no count: nothing is decided"
                )
    twice = sorted({n for n in names if names.count(n) > 1}, key=str)
    if twice:
        return (
            f"two actions are named {', '.join(map(str, twice))}: one would hide the other, "
            "nothing is decided"
        )
    return None


def _told(answer) -> dict:
    """What a metric answered for one policy, each scope's estimate as one that can be used
    (_sound). An answer that maps no scopes tells nothing."""
    if not isinstance(answer, Mapping):
        return {}
    return {scope: _sound(e) for scope, e in answer.items()}


def _sound(e) -> dict:
    """An estimate as it can be used: itself, or one that is not known and says why. It is
    not known where it is no estimate at all, where it does not tell both of its ends (an
    end that is left out is not the value: "7, at least 6" says nothing of how high), where
    an end or the value is no finite number, where the ends are out of order or the value
    is outside them: a limit is not met, and a policy not scored, by a figure that cannot
    be. est() tells both ends."""
    if not isinstance(e, Mapping) or "value" not in e:
        return est(None, why=f"what the metric told ({e!r}) is no estimate")
    if e["value"] is None:
        return {
            **e,
            "low": None,
            "high": None,
            "why": e.get("why") or "not known, and no reason was told",
        }
    value, low, high = e["value"], e.get("low"), e.get("high")
    if low is None or high is None:
        return est(
            None,
            why=f"the estimate tells {value!r} and not both of its ends (low {low!r}, "
            f"high {high!r})",
        )
    if not all(map(profile.real, (value, low, high))):
        return est(
            None,
            why=f"the estimate is no finite number ({value!r}, between {low!r} and "
            f"{high!r})",
        )
    if not low <= value <= high:
        return est(
            None,
            why=f"the estimate's ends are out of order ({value!r} is not between {low!r} "
            f"and {high!r})",
        )
    return {**e, "low": low, "high": high, "why": e.get("why")}


def _sum(points):
    """The sum of the objectives' points, the same in whatever order they come (an exact sum,
    rounded once); None where it is no finite number."""
    try:
        total = math.fsum(points)
    except (OverflowError, ValueError):
        return None
    return total if math.isfinite(total) else None


def _choices(action: Mapping) -> list:
    """An action's choices in one order whatever order they came in, "as it is" first, each
    {"settings", "size"}; a bare settings mapping is a choice of size 1."""
    seen = {"": {"settings": {}, "size": 0}}
    for c in action["choices"]:
        c = c if "settings" in c else {"settings": dict(c), "size": 1 if c else 0}
        if c["settings"]:
            seen.setdefault(
                _text(c["settings"]),
                {"settings": dict(c["settings"]), "size": c.get("size", 1)},
            )
    return [seen[k] for k in sorted(seen)]


def _text(settings: Mapping) -> str:
    return ";".join(f"{k}={settings[k]!r}" for k in sorted(settings))


def _check(limit: Mapping, e) -> dict:
    """A limit against an estimate at its scope: "within" (the conservative end is), "over"
    (the favourable end is not), "unresolved" (between them, or not known). `beyond`: how far
    the conservative end is past the bound, in bounds (0 where it is within)."""
    most = "at_most" in limit
    bound = limit["at_most"] if most else limit["at_least"]
    out = {"metric": limit["metric"], "scope": limit["scope"], "bound": bound}
    out["kind"] = "at most" if most else "at least"
    if e is None or e["value"] is None or e["low"] is None or e["high"] is None:
        why = "the metric tells nothing at this scope" if e is None else e["why"]
        return {
            **out,
            "verdict": "unresolved",
            "why": why,
            "beyond": 1.0,
            "estimate": e,
        }
    if e.get("proxy"):
        # A figure that stands in for the quantity (keys x a mean size for bytes read): it
        # is no measure of it, and neither meets a bound nor refutes one.
        past = (e["high"] - bound) if most else (bound - e["low"])
        return {
            **out,
            "verdict": "unresolved",
            "why": f"{e['proxy']}: it supports no bound",
            "beyond": max(0.0, past) / max(abs(bound), 1e-300),
            "estimate": e,
        }
    worst, kind = (e["high"], e["low"]) if most else (e["low"], e["high"])
    # Compared as they stand, with no room either way: a bound one byte under the
    # conservative end is not met, and one a byte past the favourable end is refuted.
    past = (worst - bound) if most else (bound - worst)
    met = worst <= bound if most else worst >= bound
    refuted = kind > bound if most else kind < bound
    opened = e.get("open_high")
    if opened and most:
        met = (
            False  # more may be there than the high end counts: a cap is not met by it
        )
    elif opened:
        refuted = False  # ... and a floor is not refuted by it
    verdict = "within" if met else "over" if refuted else "unresolved"
    return {
        **out,
        "verdict": verdict,
        "slack": -past,
        "why": (
            (
                opened
                or e.get("note")
                or "the bound lies between the estimate's two ends"
            )
            if verdict == "unresolved"
            else None
        ),
        "beyond": max(0.0, past) / max(abs(bound), 1e-300),
        "estimate": e,
    }


def _points(objective: Mapping, e):
    if e is None or e["value"] is None:
        return None
    sign = 1.0 if objective.get("more", True) else -1.0
    points = (
        objective.get("weight", 1.0) * sign * e["value"] / objective.get("scale", 1.0)
    )
    return points if math.isfinite(points) else None


def _beam(acts, judge, most) -> None:
    """A bounded search: action by action, the `width` best of what each choice makes of the
    ones kept so far. It judges at most about `most` policies and proves nothing about the
    rest."""
    width = max(1, most // max(1, sum(len(a["choices"]) for a in acts)))
    kept = [tuple(0 for _ in acts)]
    for k, a in enumerate(acts):
        grown = {
            b[:k] + (i,) + b[k + 1 :] for b in kept for i in range(len(a["choices"]))
        }
        kept = sorted(
            grown,
            key=lambda p: (
                judge(p)["fits"] != "yes",
                judge(p)["beyond"],
                -(judge(p)["score"] if judge(p)["score"] is not None else -math.inf),
                _text(judge(p)["settings"]),
            ),
        )[:width]


def _together(acts, judge, best, now) -> list:
    """The changed actions in the groups that have to be written together. Each alone only
    where every part of the change, taken alone on the policy in force, fits the limits and
    scores no less than that policy (where it fits them itself): a caller that writes the
    items one at a time passes through those tables. Else, or with more than four actions
    changed (their parts are not all tried), the whole change is one group."""
    changed = [k for k, i in enumerate(best["picked"]) if i]
    if len(changed) < 2:
        return [[acts[k]["name"]] for k in changed]
    floor = (
        now["score"] if now["fits"] == "yes" and now["score"] is not None else -math.inf
    )
    apart = len(changed) <= 4
    for size in range(1, len(changed)) if apart else ():
        for part in itertools.combinations(changed, size):
            alone = judge(
                tuple(i if k in part else 0 for k, i in enumerate(best["picked"]))
            )
            if (
                alone["fits"] != "yes"
                or alone["score"] is None
                or float(f"{alone['score']:.12g}") < float(f"{floor:.12g}")
            ):
                apart = False
    if apart:
        return [[acts[k]["name"]] for k in changed]
    return [[acts[k]["name"] for k in changed]]


def _stop(why: str) -> dict:
    return {
        "outcome": "cannot be asked",
        "settings": {},
        "choices": {},
        "score": {"now": None, "chosen": None},
        "metrics": [],
        "limits": [],
        "gaps": [why],
        "limiting": [],
        "nearest": None,
        "together": [],
        "search": {"kind": "none", "tried": 0, "of": 0},
        "text": [why],
    }


def _explain(
    outcome,
    acts,
    known,
    objectives,
    limits,
    now,
    best,
    top,
    nearest,
    together,
    search,
    withheld,
):
    """decide()'s result: what is in force and what is chosen, metric by metric and limit by
    limit, what is not known, and which limit at which scope kept a better score out."""
    chosen = best or now

    def changed(j):
        return {
            a["name"]: a["choices"][i]["settings"]
            for a, i in zip(acts, j["picked"])
            if i
        }

    rows = []
    for k, o in enumerate(objectives):
        m = known[o["metric"]]
        rows.append(
            {
                "metric": o["metric"],
                "scope": o["scope"],
                "unit": m["unit"],
                "horizon": m.get("horizon"),
                "now": now["told"][o["metric"]].get(o["scope"]),
                "chosen": chosen["told"][o["metric"]].get(o["scope"]),
                "points": {"now": now["points"][k], "chosen": chosen["points"][k]},
            }
        )
    checks = [
        {
            **{k: a[k] for k in ("metric", "scope", "bound", "kind")},
            "now": a,
            "chosen": b,
        }
        for a, b in zip(now["checks"], chosen["checks"])
    ]
    gaps = list(withheld)
    for j in (now, chosen):
        for name in sorted(j["told"]):
            for scope in sorted(j["told"][name], key=repr):
                e = j["told"][name][scope]
                for what in (e.get("why"), e.get("note")):
                    if what and f"{name} at {_at(scope)}: {what}" not in gaps:
                        gaps.append(f"{name} at {_at(scope)}: {what}")
    limiting = (
        [
            {
                **{
                    k: c[k]
                    for k in ("metric", "scope", "bound", "kind", "verdict", "why")
                }
            }
            for c in top["checks"]
            if c["verdict"] != "within"
        ]
        if top is not None
        else []
    )
    text = [_said(outcome, now, best, search)]
    for r in rows:
        a, b = r["now"], r["chosen"]
        if (
            a is not None
            and a["value"] is not None
            and b is not None
            and b["value"] is not None
        ):
            text.append(
                f"{r['metric']} at {_at(r['scope'])}: {a['value']:.6g} now, {b['value']:.6g} "
                f"chosen ({r['unit']}"
                + (
                    f"; between {b['low']:.6g} and {b['high']:.6g}"
                    if b["low"] != b["high"]
                    else ""
                )
                + f"), {r['points']['chosen'] - r['points']['now']:+.6g} points"
            )
    for c in checks:
        b = c["chosen"]
        text.append(
            f"{c['metric']} at {_at(c['scope'])} {c['kind']} {c['bound']:.6g}: {b['verdict']}"
            + (f", {b['slack']:.6g} to spare" if b["verdict"] == "within" else "")
            + (f" ({b['why']})" if b.get("why") else "")
        )
    if limiting:
        text.append(
            "a policy that scores more"
            + (f" ({_text(top['settings'])})" if top["settings"] else "")
            + " is kept out by "
            + "; ".join(
                f"{c['metric']} at {_at(c['scope'])} ({c['verdict']})" for c in limiting
            )
        )
    if nearest is not None and nearest["settings"]:
        text.append(f"nearest to the limits, not chosen: {_text(nearest['settings'])}")
    return {
        "outcome": outcome,
        "settings": dict(best["settings"]) if best is not None else {},
        "choices": changed(best) if best is not None else {},
        "score": {
            "now": now["score"],
            "chosen": best["score"] if best is not None else None,
        },
        "metrics": rows,
        "limits": checks,
        "gaps": gaps,
        "limiting": limiting,
        "nearest": (
            {"settings": dict(nearest["settings"]), "checks": nearest["checks"]}
            if nearest is not None
            else None
        ),
        "together": together,
        "search": search,
        "text": text,
    }


def _at(scope) -> str:
    return (
        " ".join(str(x) for x in scope if x != "")
        if isinstance(scope, tuple)
        else str(scope)
    )


def _said(outcome, now, best, search) -> str:
    tried = (
        f"all {search['of']} policies judged"
        if search["kind"] == "all"
        else f"{search['tried']} of {search['of']} policies judged, a bounded search: not known to be the best"
    )
    if outcome == "chosen":
        what = _text(best["settings"]) or "the policy in force stays"
        return (
            f"chosen: {what} (score {now['score']:.6g} -> {best['score']:.6g}; {tried})"
        )
    return {
        "no policy fits": f"no policy fits the limits ({tried}): nothing is changed",
        "not enough evidence": f"not enough evidence to choose ({tried}): nothing is changed",
        "search ended": f"the search found no policy that fits ({tried}); others may: nothing is changed",
    }[outcome]


# ------------------------------------------------------------------- a store's profile, as evidence
def snapshot(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    protect: Sequence[str] = (),
    facts: Mapping | None = None,
    name: str = "store",
    device: str | None = None,
    weights: bool = True,
    generation=None,
) -> dict:
    """What one store's profile tells, for the estimates below: its classes (what each read
    back by idle time and by tier, held by tier, put, moved down, its rule in force, why it
    may not be touched), its tiers (capacity, fill, whether the tier is short of room), how
    long a key stays, projected daily SSD writes, the estimated savings from
    changing a rule, and the store's revision. {"usable": False, "why"} where
    nothing can be read from the samples: fewer than two, a sample with no state or no page,
    invalid times or counts, a store restart or a policy change within the window.
    A class's counters are read at every sample (_count): one that is not told, is no count
    or is lower than at the sample before is not known, which is not zero (the class's
    `untold`: counter -> why). What rests on it is then not known either (`reads_why`: the
    reads; `moves_why`: what a cut is credited with for certain; `put`, `moved` and the
    stays they give) and what does not rest on it stands.
    A class's fields are checked before anything is made of them (_readable): one that is
    not what it has to be (a count that is no count, an idle array that does not tell every
    bucket, a stay that is no time, `live` that does not tell keys and bytes) is read as
    not told, with the reason.
    Not told is told apart from nothing there. A record with no `live` does not say what
    the class holds (an empty `live` says it holds nothing). A sample whose state has no
    `pools`, or a pool with no `classes`, does not tell that pool's classes: what they had
    counted and what they held by then is not known, and they are not new classes (a class
    absent from a told collection is: it counts from nothing). A count that checks another
    (reads, touches, reads by tier) is asked of every class once the store tells it for
    any: told for one sample or one class and not another, the check cannot be made, and
    what it checked is not known or lies between its two ends; told for none, it is a
    store that does not have it and the check is not made.
    `chain` and `protect` are kept as given (_kept): what may not be touched on this store
    is its configuration, whatever its profile holds and whether or not it can be read.
    So are `weights` and `tiers`, for what it cannot honour (_cannot). The configuration
    is read once, here: `chain`, `protect` and `tiers` are lists of names (_names: a single
    string is refused, not split and not taken for one name), `weights` is true or false,
    `facts` a mapping. `tiers` are top first and each named once (_tiers: a set of media
    is put in the media's order; tiers named twice, or the media out of their order, are
    refused). A snapshot whose configuration cannot be read is not usable, says
    why, and nothing may be touched on its store.
    What the pages tell is read series by series before it is summed (_torn): a series is
    one metric with one complete set of labels, the store publishes one a backend, and a
    sum with a member that is lost, lower or told twice at an end of an interval is not
    known: the drive's writes (`account_why`), what a cut is credited with (`credit_why`,
    the intervals' gaps), whether a tier is short of room, a tier's fill.
    `put` and `moved` are of every class the states tell, whatever it holds and whether or
    not it has a choice: a class with no key at either sample still writes (`others`).
    `certain`: what stopping the moves of some classes saves for certain, interval by
    interval (None where the whole profile's figure is all there is to say). `assumed`:
    what that certainty takes for granted where the page has no count to check it by.
    A class's reads are the BYTES READ where the store tells them (`measured`: read_bytes
    and read_bytes_by_tier; a read of part of a key is that part, a touch is no read, and a
    class that holds nothing still reads). Else they are a proxy (`reads_proxy` says so):
    the keys asked for again times the mean key held, which needs the class's holdings
    whole, counts touches where the store has them, and supports no bound.
    `facts`: the SSD's day as tune() takes it; `weights`: whether the top tier honours a
    class's eviction weight; `generation`: the number its controller gave the policy this
    store is under, where one policy goes to several stores (the store's own `revision`
    counts its own writes and is not comparable between stores)."""
    # The store's configuration, read here once (_names): the lists as tuples of names for
    # everything below and for every caller of the snapshot.
    given = {"chain": chain, "protect": protect}
    lists = {f: _names(v) for f, v in given.items()}
    config_why = next(
        (
            f"`{f}` was given as {given[f]!r}, which is no list of names"
            for f in given
            if lists[f] is None
        ),
        None,
    )
    lists["tiers"], tiers_why = _tiers(tiers)
    if config_why is None and tiers_why:
        config_why = f"`tiers` was given as {tiers!r}, which {tiers_why}"
    if config_why is None and not isinstance(weights, bool):
        config_why = (
            f"`weights` was given as {weights!r}, which is neither true nor false"
        )
    if config_why is None and not (facts is None or isinstance(facts, Mapping)):
        config_why = f"`facts` were given as {facts!r}, which is no mapping"
    snap = {
        "name": name,
        "device": device or name,
        "device_given": device is not None,
        "generation": generation,
        "usable": False,
        # what may not be touched on this store (_kept) and what it cannot honour
        # (_cannot): told whatever its profile holds, and whether or not it can be read
        "chain": lists["chain"] or (),
        "protect": lists["protect"] or (),
        "tiers": lists["tiers"] or (),
        "weights": weights if isinstance(weights, bool) else None,
        "config_why": config_why,
    }
    if config_why is not None:
        return {**snap, "why": config_why}
    chain, protect, tiers = snap["chain"], snap["protect"], snap["tiers"]
    why = (
        "the profile has fewer than two samples"
        if len(samples) < 2
        else _whole(samples) or profile.unsound(samples)
    )
    if (
        why is None
        and len({x["state"].get("started_unix_s") for x in samples} - {None}) > 1
    ):
        why = "the store started again within the profile"
    # every pair of neighbours: a rule that changed and changed back is two tables in one window
    if why is None and any(
        profile.moved(a["state"], b["state"]) for a, b in zip(samples, samples[1:])
    ):
        why = "the rules in force changed within the profile"
    # `raw`: the samples as given, for the reasons; `samples`: as they can be read
    raw, wrong = samples, {}
    if why is None:
        samples, wrong = _readable(samples)
        # A sample whose state does not tell a pool's classes (_class_at) does not tell
        # what they held then either: not told, which is not "held nothing".
        for pool, tag in sorted(
            {
                (pool, tag)
                for x in raw
                for pool, entry in x["state"].get("pools", {}).items()
                for tag in entry.get("classes", {})
            }
        ):
            for i, x in enumerate(raw, 1):
                if _class_at(x["state"], pool, tag) == (None, False):
                    wrong.setdefault(f"umbp.{pool}.{tag}", {}).setdefault(
                        "live",
                        f"sample {i}'s state does not tell the classes of pool {pool}, "
                        "so what the class held then is not known",
                    )
    st = samples[-1]["state"] if why is None else {}
    media = (
        tuple(tiers or state.facts(st, chain=chain, tiers=None)["umbp.tiers"])
        if why is None
        else ()
    )
    if why is None and not media:
        why = "the store has stored nothing yet"
    if why is not None:
        return {**snap, "why": why}
    first, last = samples[0], samples[-1]
    seconds = float(last["t"] - first["t"])
    top, lowest = media[0], media[-1]
    in_force, _ = state.read(st, chain)
    rows = autotune.space(samples, chain)
    # The idle time each bucket of the states' counts ends at: one for every bucket but the
    # last, going up. Told otherwise, or not at all, nothing can be placed in idle time.
    told_edges = st.get("idle_bucket_upper_s")
    edges = (
        list(told_edges) + [2 * told_edges[-1]]
        if isinstance(told_edges, (list, tuple))
        and len(told_edges) >= rules.IDLE_BUCKETS - 1
        and all(map(profile.real, told_edges))
        and told_edges[0] > 0
        and all(b > a for a, b in zip(told_edges, told_edges[1:]))
        else None
    )

    def told_at(pool, tag):
        """(sample number, the class's record as given) from the first sample that has
        it, how many samples there were before that, and why what it counted before is
        not known (None: it came within the profile, or was there from the start). A
        sample before its first record whose state does not tell the pool's classes
        (_class_at) is not one where the class was not there: the records start at that
        sample, with none in it, and nothing the class counts is read as counted from
        nothing."""
        seen = [(i, *_class_at(x["state"], pool, tag)) for i, x in enumerate(raw, 1)]
        born = next(k for k, (_, entry, _) in enumerate(seen) if entry is not None)
        untold = [k for k, (_, _, told) in enumerate(seen[:born]) if not told]
        gap = None
        if untold:
            born = untold[0]
            gap = (
                f"sample {seen[born][0]}'s state does not tell the classes of pool "
                f"{pool}, so what the class had counted by then is not known"
            )
        return [(i, entry) for i, entry, _ in seen[born:]], born, gap

    # The fields the store tells for some class at some sample. A count that checks
    # another (reads against bytes read, touches against accesses, reads by tier against
    # bytes by tier) is asked of every class where the store tells it at all: told for no
    # class it is a store of an older kind and the check is not made; told for some and
    # not for this one, or at one sample and not another, the check cannot be made, which
    # is not the check passed.
    tells = {
        f
        for x in raw
        for entry in x["state"].get("pools", {}).values()
        for c in entry.get("classes", {}).values()
        for f in c
    }

    def reader(c, pool, tag):
        """(the class's records, the samples before them, what it does not tell and why,
        the function that reads one of its counters over the profile)."""
        seen, born, gap = told_at(pool, tag)
        # what _readable took out of its records: what it holds, how long its keys stay
        untold = {f: w for f, w in wrong.get(c, {}).items() if f in ("live", STAY)}

        def count(field, form):
            got, why = (None, gap) if gap else _count(seen, field, form, born > 0)
            if why is not None:
                untold[field] = why
            return got

        return seen, born, untold, count

    # Whether the store tells the bytes read (then every class has to).
    measured = any(
        "read_bytes" in c
        for entry in raw[-1]["state"].get("pools", {}).values()
        for c in entry.get("classes", {}).values()
    )
    classes = {}
    steps = {}  # class -> what it counts as moved down in each interval, bytes
    moves = (
        {}
    )  # class -> (keys moved down, keys moved up) in each interval; None: not told

    def tiers_of(by_tier, total, untold, field):
        """(bytes a second read by tier, bytes a second no tier is told for). The bytes by
        tier are a split of the bytes read: less by tier leaves the rest with no tier (a
        cut of the lowest tier may have lost them); more is no split at all."""
        if by_tier is None or total is None:
            return None, 0.0
        if sum(by_tier.values()) > total:
            untold[field] = f"{field} tells more bytes than read_bytes"
            return None, 0.0
        return (
            {t: v / seconds for t, v in by_tier.items()},
            (total - sum(by_tier.values())) / seconds,
        )

    def moved_keys(seen, born):
        """What the class counts in each interval: keys moved down, keys moved up, bytes
        moved up. Each interval by its own two ends (_by_interval)."""
        return tuple(
            _by_interval(seen, f, born)
            for f in ("demoted", "promoted", "promoted_bytes")
        )

    def split_by_tier(by_tier, counts, total, untold, field):
        """tiers_of(), and the bytes by tier against the reads by tier: a tier with reads
        and no bytes, or with bytes and no reads, or bytes for a tier the store does not
        have, is no split to go by. All of what the class read is then with no tier.
        Bytes on a tier the store does not have are that whether or not the reads by tier
        are told; and reads by tier the store tells (`tells`) and this class does not tell
        whole leave the bytes unchecked, which is no split to go by either."""
        got, rest = tiers_of(by_tier, total, untold, field)
        if got is None:
            return got, rest
        if any(v > 0 and tier not in media for tier, v in by_tier.items()):
            return {}, total / seconds
        if counts is None:
            return ({}, total / seconds) if "reads_by_tier" in tells else (got, rest)
        if any(
            (by_tier.get(tier, 0) > 0) != (counts.get(tier, 0) > 0)
            for tier in {*by_tier, *counts}
        ):
            return {}, total / seconds
        return got, rest

    def read_checks(total, times, touched, asked, untold):
        """(why the class's reads are not known, why its accesses are not the idle times
        of its reads), each None where the counts agree. Bytes read go with reads counted;
        its accesses are its reads and its touches. A count the store tells (`tells`) and
        this class does not tell whole (`untold` says why) checks nothing: the reads are
        then not known, the accesses not the idle times of its reads."""
        why = idle_why = None
        if times is None and "reads" in tells:
            why = (
                f"{untold['reads']}, so its bytes read are not checked against the "
                "reads it counts"
            )
        elif total is not None and times is not None and (total > 0) != (times > 0):
            why = (
                f"read_bytes tells {total:.0f} bytes read where reads counts "
                f"{times:.0f} reads"
            )
        if touched is None and "touches" in tells:
            idle_why = (
                f"{untold['touches']}, so its accesses are not checked against its "
                "reads and touches"
            )
        elif asked is not None and times is not None:
            if touched is None and asked < times:
                idle_why = (
                    f"reuse_by_idle counts {asked:.0f} accesses where it read "
                    f"{times:.0f} times"
                )
            elif touched is not None and asked != times + touched:
                idle_why = (
                    f"reuse_by_idle counts {asked:.0f} accesses where it read "
                    f"{times:.0f} times and was touched {touched:.0f} times"
                )
        return why, idle_why

    for c, r in rows.items():
        pool, tag = c.split(".")[1:3]
        now_ = raw[-1]["state"]["pools"][pool]["classes"][tag]
        # The optimizer needs class age in addition to autotune.space()'s counters.
        was = _class_at(first["state"], pool, tag)[0] or {}
        current = st["pools"][pool]["classes"][tag]
        r["before"] = was.get("declared" if "declared" in current else "admitted") or 0
        r["there"] = any(x.get("keys", 0) > 0 for x in (was.get("live") or {}).values())
        seen, born, untold, count = reader(c, pool, tag)
        size = r["key_bytes"]
        reuse, gone = count("reuse_by_idle", "list"), count("lost_by_idle", "list")
        by = "read_bytes_by_tier" if measured else "reads_by_tier"
        by_tier = count(by, "map")
        if measured:
            # The bytes it read. By idle time they are shared out as its accesses are
            # (reuse_by_idle: reads and touches together; the store tells no other).
            total = count("read_bytes", "n")
            read, read_why = (
                (None, untold["read_bytes"])
                if total is None
                else (total / seconds, None)
            )
            asked = None if reuse is None else sum(reuse)
            shape = (
                None
                if read is None or asked is None or (read > 0 and not asked)
                else [read * v / asked if asked else 0.0 for v in reuse]
            )
            # the bytes of one read of the class, for what is counted in keys (the keys
            # asked for again after a drop): the same unit as its reads
            times = count("reads", "n")
            size = total / times if total is not None and times else None
            contradiction, idle_why = read_checks(
                total, times, count("touches", "n"), asked, untold
            )
            if contradiction:
                read, read_why, shape = None, contradiction, None
        else:
            # A proxy: the keys asked for again times the mean key it held, which is no
            # size where what it holds cannot be read at every sample.
            read_why = untold.get("live") or untold.get("reuse_by_idle")
            shape = None if read_why else [v * size / seconds for v in reuse]
            read = None if shape is None else sum(shape)
            size = None if "live" in untold else size
            idle_why = None
        sized = measured or size is not None  # keys x size needs the size
        put, moved = count("admitted_bytes", "n"), count("demoted_bytes", "n")
        if moved is not None:
            steps[c] = _steps(seen, "demoted_bytes", born)
        moves[c] = moved_keys(seen, born)
        if measured:
            read_by_tier, tier_untold = split_by_tier(
                by_tier, count("reads_by_tier", "map"), total, untold, by
            )
        elif by_tier is None or not sized:
            read_by_tier, tier_untold = None, 0.0
        else:
            # reads on a tier the store does not have are reads with no tier
            read_by_tier = {
                t: v * r["key_bytes"] / seconds
                for t, v in by_tier.items()
                if t in media
            }
            tier_untold = sum(
                v * r["key_bytes"] / seconds
                for t, v in by_tier.items()
                if t not in media
            )
        count(
            "declared" if "declared" in now_ else "admitted", "n"
        )  # its age rests on it
        stay = r["stays"]
        rule = {f: in_force.get(f"{c}.{f}", rules.RULE[f]) for f in rules.RULE}
        classes[c] = {
            "pool": pool,
            "key_bytes": r["key_bytes"],
            "held": dict(r["held_by_tier"]),
            "read": read,
            "read_why": read_why,
            "reads_by_idle": shape,
            "asked": reuse,  # its accesses by idle time, as counted
            "idle_why": idle_why,  # why they are not the idle times of its reads
            "reads_by_tier": read_by_tier,
            "tier_untold": tier_untold,
            # keys asked for again after a drop x the bytes of one read of the class (of
            # a key it holds, where the store tells no bytes read): a model in any store
            "gone_by_idle": (
                [0.0] * rules.IDLE_BUCKETS
                if gone is None or size is None
                else [v * size / seconds for v in gone]
            ),
            "counts_gone": gone is not None and size is not None and pool in chain,
            "put": None if put is None else put / seconds,
            "moved": None if moved is None else moved / seconds,
            "untold": untold,
            "stay": stay,
            "rule": rule,
            # whether it has been there one stay is said below, once the stays are known
            "fixed": _kept(snap, c)
            or ("not stored now" if not rule["admit"] else None),
        }
    # A class an earlier sample tells and the last one does not: what it read and moved in
    # the profile is not told.
    last_classes = {
        f"umbp.{p}.{tag}"
        for p, e in st.get("pools", {}).items()
        for tag in e.get("classes", {})
    }
    lost = sorted(
        {
            f"umbp.{p}.{tag}"
            for x in samples[:-1]
            for p, e in x["state"].get("pools", {}).items()
            for tag in e.get("classes", {})
        }
        - last_classes
    )
    gone = tuple(lost)
    lost = [f"{c}: the class is not in the last sample's state" for c in lost]
    # Every other class the last state tells: it holds nothing at any sample, so it has no
    # row and no choice, and it still puts and moves down what it counts.
    others = {}
    for pool, entry in raw[-1]["state"].get("pools", {}).items():
        for tag in entry.get("classes", {}):
            c = f"umbp.{pool}.{tag}"
            if c in classes:
                continue
            # holdings that cannot be read are not no holdings: _readable took them out
            seen, born, untold, count = reader(c, pool, tag)
            other = {"untold": untold}
            for name, field in (("put", "admitted_bytes"), ("moved", "demoted_bytes")):
                got = count(field, "n")
                other[name] = None if got is None else got / seconds
            if other["moved"] is not None:
                steps[c] = _steps(seen, "demoted_bytes", born)
            moves[c] = moved_keys(seen, born)
            # It has no choice of its own, and a policy made elsewhere applies to it all
            # the same (one policy for several stores): its rule, and what it reads.
            other.update(
                pool=pool,
                rule={f: in_force.get(f"{c}.{f}", rules.RULE[f]) for f in rules.RULE},
                held={},
                stay=None,
                reads_by_idle=None,
                asked=None,
                idle_why=None,
                reads_by_tier=None,
                tier_untold=0.0,
                gone_by_idle=[0.0] * rules.IDLE_BUCKETS,
                counts_gone=False,
                # what may not be touched may not be touched, whatever it holds
                fixed=_kept(snap, c) or "it holds nothing",
            )
            # ... and reads: its bytes read count like any class's. By the proxy a class
            # that holds nothing has no size: it is known only where it read no key.
            if measured:
                got = count("read_bytes", "n")
                other["read"] = None if got is None else got / seconds
                by_tier = count("read_bytes_by_tier", "map")
                other["reads_by_tier"], other["tier_untold"] = split_by_tier(
                    by_tier,
                    count("reads_by_tier", "map"),
                    got,
                    untold,
                    "read_bytes_by_tier",
                )
                why_ = untold.get("read_bytes")
                if why_ is None:
                    why_, _ = read_checks(
                        got, count("reads", "n"), count("touches", "n"), None, untold
                    )
                if why_ is not None:
                    other["read"] = None
            else:
                got, why_ = count("reuse_by_idle", "list"), untold.get("reuse_by_idle")
                if got is not None and sum(got):
                    got, why_ = None, (
                        f"it holds nothing at any sample, so the size of the "
                        f"{sum(got):.0f} keys it read back is not known"
                    )
                other["read"] = None if got is None else 0.0
            other["read_why"] = why_
            others[c] = other

    def untold_of(field, what, among):
        return [
            f"{c}: {x['untold'][field]}, so {what}"
            for c, x in sorted(among.items())
            if field in x["untold"]
        ] + [f"{c}, so {what}" for c in lost]

    writers = {**classes, **others}
    # what a class holds, and with it the size of what it read
    held_why = [
        f"{c}: {w['live']}, so what it holds, and the size of what it read back, is not "
        "known"
        for c, w in sorted(wrong.items())
        if "live" in w
    ]
    reads_why = [
        f"{c}: {x['read_why']}, so what it read back is not known"
        for c, x in sorted(writers.items())
        if x["read_why"]
    ] + [f"{c}, so what it read back is not known" for c in lost]
    moves_why = untold_of("demoted_bytes", "what its moves wrote is not known", writers)
    puts_why = untold_of("admitted_bytes", "what was put is not known", writers)
    pressure = profile.pressure(samples, media)
    # The figures read from the pages below are sums over series (one a backend, a node).
    # Each series is read by itself first (_torn): a sum with a member that is lost, lower
    # or told twice at an end of an interval is not that sum.
    pages = _pages(raw)

    def torn(name, **labels):
        return next((w for w in _torn(pages, name, **labels) if w), None)

    # whether a tier is short of room rests on every tier's evictions, what the pass took
    # and the fills
    filled = {
        t: torn("mori_umbp_client_capacity_total_bytes", tier=t)
        or torn("mori_umbp_client_capacity_used_bytes", tier=t)
        for t in media
    }
    room_why = (
        next(
            (
                w
                for t in media
                if (
                    w := torn(
                        "mori_umbp_backend_ops_total", tier=t, op="evict", status="ok"
                    )
                )
            ),
            None,
        )
        or torn("mori_umbp_client_local_evict_total", event="key")
        or next((w for w in filled.values() if w), None)
    )
    levels = {}
    for t in media:
        cap = autotune._page_value(
            last["page"],
            catalog.series("mori_umbp_client_capacity_total_bytes", tier=t),
        )
        used = autotune._page_value(
            last["page"],
            catalog.series("mori_umbp_client_capacity_used_bytes", tier=t),
        )
        # a gauge that cannot be (used bytes under zero or over the capacity, no capacity)
        # tells no fill; nor do gauges whose series are not the same on every page
        told_fill = (
            profile.real(cap)
            and cap > 0
            and profile.real(used)
            and 0 <= used <= cap
            and not filled[t]
        )
        levels[t] = {
            "capacity": cap,
            "fill": used / cap if told_fill else None,
            "fill_why": (
                None
                if told_fill
                else (
                    f"the page does not tell tier {t}'s fill"
                    if used is None or cap is None
                    else (
                        f"{filled[t]}: tier {t}'s fill is of a sum that is not whole"
                        if filled[t]
                        else f"tier {t}'s used bytes ({used!r}) of its capacity "
                        f"({cap!r}) on the page cannot be"
                    )
                )
            ),
            "held": sum(x["held"].get(t, 0.0) for x in classes.values()),
            "short": None if room_why else pressure[t],
        }
    # What the classes count, summed: not known where one of them is not (the sum of the
    # ones that are told is kept for the estimate of a cut, never for its certain part).
    counted_moved = sum(x["moved"] or 0.0 for x in writers.values())
    put = None if puts_why else sum(x["put"] for x in writers.values())
    moved = None if moves_why else counted_moved
    facts = dict(facts or {})
    bad = profile.bad_fact(facts)
    if bad is not None:
        account, account_why = (
            None,
            f"{bad} was given as {facts[bad]!r}, which it cannot be",
        )
    else:
        account, account_why = profile.ssd_account(list(samples), media, facts)
        tear = account and torn(
            "mori_umbp_backend_medium_bytes_total", event="device_write"
        )
        if tear:
            # one backend's series lost or started again: the sum is not smaller, it is
            # not known, and neither is what the drive will have taken
            account, account_why = None, (
                f"{tear}: the bytes written to the SSD are a sum of series that is not "
                "whole, and are not known"
            )
    credit = unsure = most_moved = credit_why = None
    if account is not None:
        credit, unsure, wrote = profile.ssd_credit(
            list(samples), lowest, seconds, account["rate"], counted_moved
        )
        # the most the moves can have written: what they say they wrote, else all of it
        most_moved = account["rate"] if wrote is None else wrote
        if unsure is None:
            # what the credit rests on, series by series: what the moves wrote there,
            # and that none failed
            credit_why = torn(
                "mori_umbp_client_tier_move_write_bytes_total", medium=lowest
            ) or torn("mori_umbp_client_tier_transitions_total", outcome="failed")
            if credit_why:
                most_moved = account["rate"]
        if (
            moves_why
        ):  # said by `moves_why`, not as moves that wrote more than is counted
            unsure = None
    # The same credit interval by interval. Over the whole profile the moves' writes and
    # the classes' counts can add up while they fall in different intervals: the moves
    # wrote in one, a class counted its moves in the next, where nothing was written. What
    # is certain is only what each interval bears out by itself.
    certain = None
    # ... and in an interval where more was offloaded than the classes count, keys of no
    # class moved: what the classes' own moves wrote there is not told apart.
    gaps, assumed = (
        _unattributed(samples, steps, moves, pages)
        if account is not None and not moves_why
        else ([None] * (len(samples) - 1), None)
    )
    if account is not None and not moves_why and (len(samples) > 2 or any(gaps)):
        device = catalog.series(
            "mori_umbp_backend_medium_bytes_total", event="device_write"
        )
        took = [autotune._page_value(x["page"], device) for x in samples]
        parts = []
        for i, (a, b) in enumerate(zip(samples, samples[1:])):
            dt = float(b["t"] - a["t"])
            parts.append(
                (
                    dt,
                    profile.ssd_credit(
                        [a, b],
                        lowest,
                        dt,
                        (took[i + 1] - took[i]) / dt,
                        sum(s[i] for s in steps.values()) / dt,
                    )[0],
                )
            )

        def certain(stopped, parts=parts, steps=steps, gaps=gaps):
            """Bytes a second that stopping the moves of `stopped` saves for certain."""
            return sum(
                saves(sum(steps[c][i] for c in stopped) / dt)[0] * (dt / seconds)
                for i, (dt, saves) in enumerate(parts)
                if not gaps[i]
            )

    # How long a key stays in a tier: what the classes hold there over what comes to it.
    # Not known where a class's holdings are not.
    stays = {
        top: levels[top]["held"] / put if put and not held_why else None,
        **(
            {
                lowest: (
                    levels[lowest]["held"] / moved if moved and not held_why else None
                )
            }
            if lowest != top
            else {}
        ),
    }
    # How long a key stays in the store, for a class that does not tell: every tier's stay.
    whole = sum(stays.values()) if all(stays.values()) else None
    for c, x in classes.items():
        if x["fixed"] is None:
            x["fixed"] = _unripe(x, rows[c], seconds, whole)
    return {
        **snap,
        "usable": True,
        "state": st,
        "revision": state.revision(st),
        "policy": profile.in_force(st)["tables"],
        "interval": (first["t"], last["t"]),
        "seconds": seconds,
        "media": media,
        "weights": weights,
        "edges": edges,
        "classes": classes,
        "others": others,
        # classes an earlier sample tells and the last one does not: nothing is known of
        # what a rule would do to them
        "lost": gone,
        "tiers": levels,
        "put": put,
        "moved": moved,
        # how long a key stays in each tier at the rate keys come to it
        "stays": stays,
        "account": account,
        "account_why": account_why,
        "credit": credit,
        "unsure": unsure,
        "most_moved": most_moved,
        "certain": certain,
        "offload_why": next((g for g in gaps if g), None),
        "assumed": assumed,
        "measured": measured,
        "reads_proxy": None if measured else PROXY,
        "reads_why": reads_why[0] if reads_why else None,
        "moves_why": moves_why[0] if moves_why else None,
        "puts_why": puts_why[0] if puts_why else None,
        # why a cut is credited with nothing for certain: a count the credit rests on is
        # a sum of series that is not whole
        "credit_why": credit_why,
    }


def _kept(snap: Mapping, c: str) -> str | None:
    """Why class `c` (umbp.<pool>.<tag>) may not be touched on the store of `snap`, or None:
    a chain pool's class, or a protected name. That is the store's configuration (what
    snapshot() was given), not something its profile shows: it holds for a class with a row
    there, for one that holds nothing, for one its states do not tell at all, and on a
    store whose profile cannot be read."""
    chain, protect = _names(snap.get("chain", ())), _names(snap.get("protect", ()))
    if snap.get("config_why") or chain is None or protect is None:
        # a configuration that cannot be read keeps everything
        why = snap.get("config_why") or "its chain or protect is no list of names"
        return f"what may not be touched there is not told: {why}"
    if c.split(".")[1:2] and c.split(".")[1] in chain:
        return CHAIN_CLASS
    return "protected" if c in protect else None


def _names(given):
    """The names of a list of names, as a tuple; None where `given` is no such list. A list
    is a list, a tuple or a set of strings. A single string is not one: it is neither split
    into its characters nor taken for one name (several names joined into one string
    would become a name that selects nothing, silently), and is refused like anything
    else that is no list. Every list of names a caller gives goes through here: a
    snapshot's `chain`, `protect` and `tiers`, the controls, the stores expected and a
    drive's stores."""
    if isinstance(given, (list, tuple)) and all(isinstance(n, str) for n in given):
        return tuple(given)
    if isinstance(given, (set, frozenset)) and all(isinstance(n, str) for n in given):
        return tuple(sorted(given))
    return None


def _tiers(given) -> tuple:
    """(a store's tiers as given, top first; None), or (None, why they cannot be read).
    Their order carries meaning: the first is the top tier, the last the lowest, and
    every estimate reads them so. None: not given (the state's own, state.tiers()).
    A sequence is taken in its order. A set has none of its own: where every name is one
    of the media it is put in the media's order (rules.MEDIA, top first), which is the
    order the state's own tiers come in, so a set, a sequence and no tiers at all read
    one store the same way; with a name that is no medium there is no order to take.
    Refused: what is no list of names; a tier named twice (two names are not two tiers);
    a set with a name that is no medium; the media in another order than theirs (the same
    wrong order as a sorted set, by another spelling)."""
    if given is None:
        return (), None
    names = _names(given)
    if names is None:
        return None, "is no list of names"
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        return None, f"names {', '.join(twice)} more than once"
    media = tuple(m for m in rules.MEDIA if m in names)
    order = ", ".join(rules.MEDIA)
    if isinstance(given, (set, frozenset)):
        odd = sorted(set(names) - set(rules.MEDIA))
        if odd:
            return None, (
                f"is a set with {', '.join(odd)} in it, which is no medium ({order}): "
                "a set has no order, and only the media have one of their own"
            )
        return media, None
    if tuple(n for n in names if n in rules.MEDIA) != media:
        return (
            None,
            f"names the media in another order than theirs, top first ({order})",
        )
    return names, None


def unknown_controls(controls) -> list:
    """The names among `controls` that are no control, each once: what is ignored. A
    name that is no control narrows nothing and allows nothing, so every table is still
    within what the caller allowed; it is tolerated (a caller may keep one list for
    builds with other controls), and it is never silent: tune_cluster() names it in its
    result, actions() and shared_actions() on their actions. [] where every name is a
    control, and where `controls` is no list of names (that is refused, not ignored)."""
    names = _names(controls)
    return [] if names is None else sorted(set(names) - set(CONTROLS))


def _controls(controls) -> tuple:
    """(the controls asked for, None), or (None, why they cannot be asked for): they are no
    list of names. Nothing is offered then, and nothing is said to fit or not to fit. A
    name in the list that is no control offers nothing, as before: the list is one a
    caller may share with a version that has more controls."""
    names = _names(controls)
    if names is None:
        return None, f"the controls {controls!r} are no list of names"
    return names, None


def _cannot(snap: Mapping, field: str) -> str | None:
    """Why the store of `snap` cannot honour a change of a rule's `field`, or None: a weight
    where its top tier keeps its own order, `demote` and `retain_s` where it has no tier
    below. Like what it keeps (_kept) that is the store's, not something a class's row
    shows: it holds where the store has none of the class, does not tell it, or cannot be
    read (then by what snapshot() was given: `weights`, `tiers`)."""
    if field == "weight" and snap.get("weights") is False:
        return "its top tier keeps its own order and honours no weight"
    media = snap.get("media") or snap.get("tiers")
    if field in ("demote", "retain_s") and media and len(media) < 2:
        return "it has one tier and nothing below it to move to"
    return None


def barred(clu: Mapping, settings: Mapping) -> list:
    """Why `settings` may not be written to a cluster's stores: kept(), and one line for
    every target that cannot honour a field they set (_cannot). [] where every target
    takes them. The candidates (shared_actions) and the tables (tune_cluster) are both
    held to this, each by itself."""
    out = kept(clu, settings)
    for k in sorted(settings):
        c, field = ".".join(k.split(".")[:3]), k.split(".")[-1]
        for n in clu["names"]:
            m = clu["members"].get(n)
            why = None if m is None else _cannot(m, field)
            if why:
                out.append(f"{c}.{field} cannot be honoured on {n} ({why})")
    return out


def kept(clu: Mapping, settings: Mapping) -> list:
    """Why `settings` (umbp.<pool>.<tag>.<field> -> value) may not be written to a
    cluster's stores: one line for every target on which a class they change may not be
    touched (_kept), [] where there is none. One policy goes to every target, so a class
    kept on one of them is changed on none. Every target that gave a snapshot is asked,
    whatever its profile sampled and whether or not it can be read; the candidates
    (shared_actions) and the tables written (tune_cluster) are both held to this."""
    return [
        f"{c} may not be touched on {n} ({why})"
        for c in sorted({".".join(k.split(".")[:3]) for k in settings})
        for n, why in _kept_on(clu, c)
    ]


def _kept_on(clu: Mapping, c: str) -> list:
    """(target, why) for every target of a cluster on which class `c` may not be touched."""
    found = []
    for n in clu["names"]:
        m = clu["members"].get(n)
        why = None if m is None else _kept(m, c)
        if why:
            found.append((n, why))
    return found


def _whole(samples: Sequence) -> str | None:
    """Why the samples are no profile to read, or None: each has to be a record with a state
    and a metrics page, and the state's pools records of classes."""
    for i, x in enumerate(samples, 1):
        if not isinstance(x, Mapping):
            return f"sample {i} is no record"
        if not isinstance(x.get("state"), Mapping):
            return f"sample {i} has no state"
        if not isinstance(x.get("page"), Mapping):
            return f"sample {i} has no metrics page"
        pools = x["state"].get("pools", {})
        if not (
            isinstance(pools, Mapping)
            and all(
                isinstance(e, Mapping)
                and isinstance(e.get("classes", {}), Mapping)
                and all(isinstance(c, Mapping) for c in e.get("classes", {}).values())
                for e in pools.values()
            )
        ):
            return f"sample {i}'s state has pools or classes that are no records"
    return None


def _class_at(st: Mapping, pool: str, tag: str) -> tuple:
    """(a class's record in a state, or None; whether the state tells the pool's classes
    at all). A state with no `pools`, or with the pool in them and no `classes` in it, does
    not tell them: that is neither an empty collection (`classes: {}`: no class there) nor
    a pool that was not there yet (a told `pools` without it). Where the classes are told
    and the class is not among them, it was not there."""
    pools = st.get("pools")
    if not isinstance(pools, Mapping):
        return None, False
    if pool not in pools:
        return None, True
    classes = pools[pool].get("classes")
    if not isinstance(classes, Mapping):
        return None, False
    return classes.get(tag), True


def _amount(x) -> bool:
    return profile.real(x) and x >= 0


# The fields of a class's record this module, or autotune's functions it calls, read.
STAY = "mean_residency_s"
_COUNTS = (
    "reads",
    "read_bytes",
    "touches",
    "promoted",
    "promoted_bytes",
    "dropped_unread",
    "declared",
    "admitted",
    "admitted_bytes",
    "declined",
    "declined_bytes",
    "refused",
    "refused_bytes",
    "demoted",
    "demoted_bytes",
    "dropped",
    "dropped_bytes",
    "lost",
)
_BY_IDLE = ("reuse_by_idle", "lost_by_idle")
_BY_TIER = ("reads_by_tier", "read_bytes_by_tier")


def _wrong(field: str, v) -> str | None:
    """Why a class's field is not what it has to be, or None. A field that is not read
    here is not looked at."""
    if field in _COUNTS:
        return None if _amount(v) else "is no count"
    if field in _BY_IDLE:
        if not (isinstance(v, (list, tuple)) and all(map(_amount, v))):
            return "is no list of counts"
        if len(v) != rules.IDLE_BUCKETS:
            return f"tells {len(v)} idle buckets, not {rules.IDLE_BUCKETS}"
        return None
    if field in _BY_TIER:
        whole = isinstance(v, Mapping) and all(map(_amount, v.values()))
        return None if whole else "is no count for each tier"
    if field == "live":  # keys and bytes for each tier it names, and no bytes of no key
        whole = isinstance(v, Mapping) and all(
            isinstance(x, Mapping)
            and all(k in x and _amount(x[k]) for k in ("keys", "bytes"))
            and not (x["bytes"] > 0 and x["keys"] == 0)
            for x in v.values()
        )
        return None if whole else "does not tell keys and bytes for each tier"
    if field == STAY:  # None or 0: the store tells no stay
        return None if v is None or _amount(v) else "is no time"
    return None


def _readable(samples: Sequence) -> tuple:
    """(the samples as they can be read, {class: {field: why}}). A class's field that is not
    what it has to be (_wrong) is taken out of its record, so that everything made of the
    samples from here on reads it as not told and never computes with it: a count that is
    a string, an idle array cut short, a stay of NaN. A record that has no `live` at all is
    listed too: what the class holds is not told there, which is not "nothing". The samples
    themselves where nothing is wrong; else copies of the records that are touched."""
    wrong: dict = {}
    out = []
    for i, x in enumerate(samples, 1):
        pools = {}
        for pool, entry in x["state"].get("pools", {}).items():
            fixed = {}
            for tag, c in entry.get("classes", {}).items():
                bad = {f: w for f, v in c.items() if (w := _wrong(f, v)) is not None}
                for f, w in bad.items():
                    wrong.setdefault(f"umbp.{pool}.{tag}", {}).setdefault(
                        f, f"{f} {w} in sample {i}"
                    )
                if "live" not in c:
                    # not told is not "holds nothing": an empty `live` says that
                    wrong.setdefault(f"umbp.{pool}.{tag}", {}).setdefault(
                        "live", f"live is not told in sample {i}"
                    )
                if bad:
                    fixed[tag] = {f: v for f, v in c.items() if f not in bad}
            if fixed:
                pools[pool] = {
                    **entry,
                    "classes": {**entry.get("classes", {}), **fixed},
                }
        if pools:
            state_ = {**x["state"], "pools": {**x["state"]["pools"], **pools}}
            x = {**x, "state": state_}
        out.append(x)
    return out, wrong


def _pages(samples: Sequence) -> list:
    """Each sample's page by series: {(metric, its labels): [values]}. A series is its
    metric and the complete set of its labels, in whatever order the page writes them
    (the labels as sorted pairs). Two keys of one page that are the same series are both
    kept: told twice, which is no value."""
    out = []
    for x in samples:
        told: dict = {}
        for key, value in x["page"].items():
            name, _, rest = str(key).partition("{")
            labels = tuple(sorted(autotune._SERIES.findall(rest)))
            told.setdefault((name, labels), []).append(value)
        out.append(told)
    return out


def _torn(pages: Sequence, name: str, **labels) -> list:
    """For each interval of a profile, why the series of metric `name` that carry `labels`
    (the ones autotune._page_value sums) are not one sum over it, or None. The store
    publishes one series a backend, and a sum of them hides what one of them does: each is
    read by itself (`pages`: _pages). A member that is on the earlier page and not on the
    later one was lost; a counter (`..._total`) that is lower on the later page started
    again; a series a page tells twice has no value. Then the sum is not smaller: it is
    not known. A member that is new on the later page counts from nothing (a counter is
    first published when it first counts), as a class that is new does."""
    want = {(k, str(v)) for k, v in labels.items()}
    counter = name.endswith("_total")

    def members(told):
        return {k: v for k, v in told.items() if k[0] == name and want <= set(k[1])}

    def text(k):
        return k[0] + "{" + ",".join(f'{a}="{b}"' for a, b in k[1]) + "}"

    out = []
    for i, (a, b) in enumerate(zip(pages, pages[1:]), 1):
        first, last = members(a), members(b)
        why = None
        for k in sorted(set(first) | set(last)):
            if len(first.get(k, ())) > 1 or len(last.get(k, ())) > 1:
                why = f"{text(k)} is told twice on one page"
            elif k not in last:
                why = f"{text(k)} is on sample {i}'s page and not on sample {i + 1}'s"
            elif (
                counter
                and k in first
                and profile.real(first[k][0])
                and profile.real(last[k][0])
                and last[k][0] < first[k][0]
            ):
                why = f"{text(k)} went down between samples {i} and {i + 1}"
            if why:
                break
        out.append(why)
    return out


def _unattributed(
    samples: Sequence, steps: Mapping, moves: Mapping, pages: Sequence = ()
) -> tuple:
    """(for each interval of the profile, why the moves in it are not all some class's, or
    None; what is taken for granted where no count says, or None). Two readings, either of
    which is enough to say no:

    bytes (_unclassed): more offloaded than the classes count.
    moves: the page's tier_transitions_total{outcome="succeeded"} against the keys the
    classes count as moved down and up (`moves`: for each class, what it counts in each
    interval, None for an interval where a count is not told at both ends or went down).
    They have to be the same number: more moves than the classes count are moves of keys
    of no class, which whole pages can hide in the bytes (a class's count is its payload
    rounded up); fewer, and the page and the state are not of one instant, so neither is
    checked by the other. Moves up have to be told by every class, or by none where the
    page shows no byte moved up. Keys moved up are borne out by bytes moved up and by
    nothing else: the page has to tell them at both ends of the interval, every class its
    own, and no more on the page than the classes count. Bytes told at one end only, by
    no page, or not by every class leave the keys unchecked, which is not the check
    passed.

    Counts that cannot both be true prove nothing either (_keys_and_bytes): a key moved
    is at least a byte moved, for a class and on the page, up and down.

    Each interval is read by its own two ends: one whose counts cannot be read proves
    nothing, and says nothing of the next.

    Each check stands on the evidence it needs and is made wherever that is told: none is
    switched off because another check's evidence is missing. Where the page has no count
    of moves at all, or no class ever tells its keys moved down, the count of moves
    against the keys is the one check that cannot be made: the series are still read one
    by one, a class's keys still go with its own bytes, the page's bytes with the keys.
    Only when all of that found nothing does the certainty rest on every move having been
    a class's, and that is said (the second value). A pair told by half (a class's bytes
    moved up at one end and not the other, or lower at the later end, where the store
    tells them at all) is a check that cannot be made, which is not the check passed.

    The count of moves against the classes is one check for every interval (_range): in
    each direction by itself the classes can account for a range of moves, and the moves
    that succeeded (the store adds one for every move, down or up) have to lie in the two
    ranges together. The least: the keys a class tells, one move for a class that counts
    bytes moved and tells no keys, one where the page's payload that way rose. The most:
    the keys where every class tells them (then the range is that number: the exact
    reconciliation), else the smaller of the page's payload and the classes' capacity
    moved that way, each only where it is told: a move is at least a byte of either.
    Under the range the count misses moves that must have happened; over it there are
    moves no class accounts for; a range that is empty cannot be. Either way the interval
    is unproved, and the ones beside it are judged by themselves. The directions are not
    pooled (payload moved up makes no room for a move down), payload and capacity are
    two bounds and are not set against each other, and no size of a key is made up."""
    gaps = _unclassed(samples, steps, pages)
    none = [None] * (len(samples) - 1)
    # the series of the two counts read below, each by itself (_torn)
    tears = [
        a or b
        for a, b in zip(
            (
                _torn(
                    pages,
                    "mori_umbp_client_tier_transitions_total",
                    outcome="succeeded",
                )
                if pages
                else none
            ),
            (
                _torn(pages, "mori_umbp_client_tier_promoted_bytes_total")
                if pages
                else none
            ),
        )
    ]
    key = catalog.series("mori_umbp_client_tier_transitions_total", outcome="succeeded")
    told = [autotune._page_value(x["page"], key) for x in samples]
    # The two kinds of older store: the count of moves against the keys cannot be made
    # there. Every other check below is made all the same.
    no_count = all(v is None for v in told)
    no_keys = all(down is None for down, _, _ in moves.values())
    assumed = (
        "the page does not tell how many moves succeeded"
        if no_count
        else (
            "the classes do not tell how many keys they moved down" if no_keys else None
        )
    )
    # whether the store tells the bytes its classes moved up at all (then each class has to)
    pairs = any(amount is not None for _, _, amount in moves.values())
    lifted = catalog.series("mori_umbp_client_tier_promoted_bytes_total")
    lifted = [autotune._page_value(x["page"], lifted) for x in samples]
    shed = catalog.series("mori_umbp_client_tier_offloaded_bytes_total")
    shed = [autotune._page_value(x["page"], shed) for x in samples]
    ups = [up for _, up, _ in moves.values() if up is not None]
    for i, (a, b) in enumerate(zip(told, told[1:])):
        if gaps[i]:
            continue
        downs = [None if down is None else down[i] for down, _, _ in moves.values()]
        raised = None  # bytes moved up in the interval, as the page tells
        if lifted[i] is not None and lifted[i + 1] is not None:
            raised = lifted[i + 1] - lifted[i]
        lowered = (
            None  # bytes moved down in it, as the page tells (_unclassed read them)
        )
        if shed[i] is not None and shed[i + 1] is not None:
            lowered = shed[i + 1] - shed[i]
        # the moves down the classes can account for in the interval: (least, most)
        going = _range(
            [(down, steps[c]) for c, (down, _, _) in moves.items()], lowered, i
        )
        if not no_count and (a is None or b is None):
            gaps[i] = (
                "the count of moves that succeeded is on some samples' pages and not "
                "on both ends of an interval"
            )
        elif not no_count and b < a:
            gaps[i] = "the page's count of moves that succeeded went down"
        elif tears[i]:
            gaps[i] = (
                f"{tears[i]}: the moves that succeeded, or the bytes moved up, are a "
                "sum of series that is not whole"
            )
        elif not no_keys and any(d is None for d in downs):
            gaps[i] = (
                "a class does not tell how many keys it moved down in an interval (not "
                "told at both ends, or a count that started again)"
            )
        elif why := _keys_and_bytes(
            [
                (c, down[i], steps[c][i])
                for c, (down, _, _) in moves.items()
                if down is not None and down[i] is not None
            ],
            lowered,
            "down",
        ):
            gaps[i] = why
        elif lowered is not None and lowered < going[0]:
            gaps[i] = (
                f"the page counts {lowered:.0f} bytes offloaded in an interval where at "
                f"least {going[0]:.0f} keys moved down (the keys the classes tell, and "
                "one for a class that counts bytes moved down): a key moved is at "
                "least a byte of payload"
            )
        elif (lifted[i] is None) != (lifted[i + 1] is None):
            gaps[i] = (
                "the bytes moved up are on the page at one end of an interval and not "
                "at the other"
            )
        elif raised is not None and raised < 0:
            gaps[i] = "the page's count of bytes moved up went down"
        elif ups and (len(ups) != len(moves) or any(up[i] is None for up in ups)):
            gaps[i] = (
                "the classes do not all tell how many keys they moved up in an interval"
            )
        elif not ups and raised:
            gaps[i] = (
                "keys were moved up in an interval and no class tells how many of them "
                "were its own"
            )
        else:
            up_keys = sum(up[i] for up in ups)
            up_bytes = [
                None if amount is None else amount[i] for _, _, amount in moves.values()
            ]
            # the moves up the classes can account for, and both ways together
            coming = _range(
                [(up, amount) for _, up, amount in moves.values()], raised, i
            )
            least = going[0] + coming[0]
            most = None if None in (going[1], coming[1]) else going[1] + coming[1]
            # every class tells its keys: the range is one number, the exact reconciliation
            exact = not no_keys and least == most
            # a class's own keys against its own bytes, whatever the page says of bytes
            own = [
                (c, up[i], amount[i])
                for c, (_, up, amount) in moves.items()
                if up is not None and amount is not None and amount[i] is not None
            ]
            if why := _keys_and_bytes(own, None, "up"):
                gaps[i] = why
            elif not ups and not raised and any(v for v in up_bytes if v is not None):
                gaps[i] = (
                    "a class counts bytes moved up in an interval where no class tells "
                    "its keys moved up and the page counts no byte moved up"
                )
            elif raised is None and up_keys > 0:
                gaps[i] = (
                    f"the classes count {up_keys:.0f} keys moved up in an interval and "
                    "the page does not tell the bytes moved up: the keys are not borne "
                    "out by bytes"
                )
            elif raised is not None and (up_keys > 0) != (raised > 0):
                gaps[i] = (
                    f"the classes count {up_keys:.0f} keys moved up in an interval and "
                    f"the page {raised:.0f} bytes moved up: one contradicts the other"
                )
            elif raised and any(v is None for v in up_bytes):
                gaps[i] = (
                    "bytes were moved up in an interval and the classes do not all "
                    "tell how many of them were their own"
                )
            elif pairs and any(v is None for v in up_bytes):
                # a pair told by half, with or without a contradiction to see in the
                # other half
                gaps[i] = (
                    "a class does not tell the bytes it moved up in an interval (not "
                    "told at both ends, or a count that started again): its keys moved "
                    "up are not checked by them"
                )
            elif raised and (why := _keys_and_bytes(own, raised, "up")):
                gaps[i] = why  # fewer bytes on the page than keys the classes count
            elif raised and raised > sum(up_bytes):
                gaps[i] = (
                    f"{raised - sum(up_bytes):.0f} bytes were moved up in an interval "
                    "that no class counts (keys of no class)"
                )
            elif no_count:
                pass  # no count of moves to set against the classes: the older store
            elif most is not None and b - a > most:
                gaps[i] = (
                    f"{b - a - most:.0f} moves succeeded in an interval that no class "
                    "counts (keys of no class)"
                    if exact
                    else f"the page counts {b - a:.0f} moves that succeeded in an "
                    f"interval where the classes can account for at most {most:.0f} "
                    f"({going[1]:.0f} down, {coming[1]:.0f} up: their keys where they "
                    "tell them, else no more than the bytes of payload and of capacity "
                    "moved that way): the others are moves no class accounts for"
                )
            elif b - a < least:
                gaps[i] = (
                    f"the classes count {least - (b - a):.0f} moves more than the page "
                    "says succeeded in an interval: the page and the state are not of one "
                    "instant"
                    if exact
                    else f"the page counts {b - a:.0f} moves that succeeded in an "
                    f"interval where at least {least:.0f} must have (the keys the "
                    "classes tell, one for a class that counts bytes moved, one "
                    "where the page's bytes offloaded or moved up rose)"
                )
    return gaps, assumed


def _range(counted: Sequence, payload, i: int) -> tuple:
    """(the least, the most) moves one way that the classes can account for in interval
    `i`; the most is None where nothing told bounds it. `counted`: for each class (the keys
    it counts in each interval, its bytes: capacity, as the medium charges them); either
    may be None (the class does not tell it), or None for one interval. `payload`: the
    bytes the page counts as moved that way in the interval (None: not told).

    The least: a class's keys where it tells them, else one key where it counts bytes
    moved (bytes moved are at least one key moved; how many is not made up from a size);
    and at least one where the page's payload rose.
    The most, each bound by itself and only where its own evidence is told: the keys
    where every class tells them (then that many and no more: the range is one number);
    else the smaller of the capacity the classes count (where each tells it) and the
    page's payload: a move is at least a byte of either. A bound that is not told is not
    used, as zero or as no limit. Where no class counts anything that way, keys or bytes,
    there is no move the classes account for."""
    keys = [None if k is None else k[i] for k, _ in counted]
    room = [None if a is None else a[i] for _, a in counted]
    least = sum(
        k if k is not None else 1 if a is not None and a > 0 else 0
        for k, a in zip(keys, room)
    )
    if payload:
        least = max(least, 1)
    if keys and all(k is not None for k in keys):
        return least, sum(keys)
    if all(k is None and a is None for k, a in zip(keys, room)):
        return least, 0
    bounds = [sum(room)] if all(a is not None for a in room) else []
    if payload is not None:
        bounds.append(payload)
    return least, min(bounds) if bounds else None


def _keys_and_bytes(counted: Sequence, on_page, way: str) -> str | None:
    """Why the keys and the bytes moved `way` ("up", "down") in one interval cannot both be
    true, or None. `counted`: (class, the keys it counts as moved, the bytes); `on_page`:
    the bytes the page counts as moved that way (None: not told). A key moved is at least
    a byte moved: a class does not count keys and no bytes, or bytes and no key, or fewer
    bytes than keys; and the page (the payload of every key moved, a class's or not) does
    not count fewer bytes than the classes count keys."""
    for c, keys, amount in counted:
        if (keys > 0) != (amount > 0) or amount < keys:
            return (
                f"{c} counts {keys:.0f} keys and {amount:.0f} bytes moved {way} in an "
                "interval: one contradicts the other"
            )
    keys = sum(k for _, k, _ in counted)
    if on_page is not None and on_page < keys:
        return (
            f"the page counts {on_page:.0f} bytes moved {way} in an interval where the "
            f"classes count {keys:.0f} keys: one contradicts the other"
        )
    return None


def _by_interval(seen: Sequence, field: str, born: int):
    """What a class's count went up by in each interval of the profile, each read by its own
    two ends: None for an interval where it is not told at both, is no count at one, or is
    lower at the later one; nothing before the class came. None altogether where the class
    never tells it."""
    told = [0] * born + [None if e is None else e.get(field) for _, e in seen]
    if all(v is None for v in told[born:]):
        return None
    return [
        (
            b - a
            if a is not None
            and b is not None
            and _wrong(field, a) is None
            and _wrong(field, b) is None
            and b >= a
            else None
        )
        for a, b in zip(told, told[1:])
    ]


def _unclassed(samples: Sequence, steps: Mapping, pages: Sequence = ()) -> list:
    """For each interval of the profile, why what was offloaded in it is not all some
    class's, or None. The page's tier_offloaded_bytes_total is the payload of every move
    down that succeeded, of a key of a class or of none; a class's demoted_bytes (`steps`)
    are its own, in whole pages, so no less than their payload. More offloaded than the
    classes count is therefore keys of no class moving, and what they wrote is in the moves'
    writes with nothing to tell it from the classes'. Less is rounding (or the same bytes,
    exactly): no gap is seen in it, though a move of no class smaller than the rounding
    hides there. A page that does not tell the count at all shows nothing either way."""
    key = catalog.series("mori_umbp_client_tier_offloaded_bytes_total")
    told = [autotune._page_value(x["page"], key) for x in samples]
    if all(v is None for v in told):
        return [None] * (len(samples) - 1)
    tears = (
        _torn(pages, "mori_umbp_client_tier_offloaded_bytes_total")
        if pages
        else [None] * (len(samples) - 1)
    )
    out = []
    for i, (a, b) in enumerate(zip(told, told[1:])):
        counted = sum(s[i] for s in steps.values())
        if a is None or b is None:
            out.append(
                "the bytes offloaded are on some samples' pages and not on both ends of "
                "an interval"
            )
        elif b < a:
            out.append("the page's count of bytes offloaded went down")
        elif tears[i]:
            # one series of the sum lost or started again: fewer bytes are not rounding
            out.append(
                f"{tears[i]}: the bytes offloaded are a sum of series that is not whole"
            )
        elif b - a > counted:
            out.append(
                f"{(b - a - counted) / 1e6:.0f} MB were offloaded in an interval that no "
                "class counts (keys of no class)"
            )
        else:
            out.append(None)
    return out


def _steps(seen: Sequence, field: str, born: int) -> list:
    """What a counter _count could read went up by in each interval of the profile: nothing
    before the class came (`born` samples before its first record)."""
    told = [0] * born + [entry[field] for _, entry in seen]
    return [b - a for a, b in zip(told, told[1:])]


def _count(seen: Sequence, field: str, form: str, came: bool) -> tuple:
    """(what a class's counter went up by over the profile, None), or (None, why it cannot be
    read). `seen`: (sample number, the class's record there) from the first sample that has
    the class; `came`: the class came within the profile, so it counts from nothing.
    `form`: "n" a number, "list" one for each idle bucket, "map" one for each tier.
    The counter has to be told at every one of those samples, be a count (_wrong: an idle
    array one for every bucket), and never be lower
    than at the sample before: every pair of neighbours, not the two ends. Not told is not
    zero, and a count that started again says nothing of what was counted before."""
    if all(entry is None or field not in entry for _, entry in seen):
        return None, f"{field} is not told"
    values = []
    for i, entry in seen:
        if entry is None:
            return None, f"the class is not in sample {i}'s state"
        if field not in entry:
            return None, f"{field} is not told in sample {i}"
        v = entry[field]
        bad = _wrong(field, v)
        if bad is not None:
            return None, f"{field} {bad} in sample {i}"
        if form == "n":
            v = {None: v}
        elif form == "list":
            v = dict(enumerate(v))
        values.append((i, v))
    for (i, a), (j, b) in zip(values, values[1:]):
        if any(b.get(k, 0) < x for k, x in a.items()):
            return None, f"{field} went down between samples {i} and {j}"
    first, last = ({} if came else values[0][1]), values[-1][1]
    if form == "n":
        return last[None] - first.get(None, 0), None
    if form == "list":
        return [
            last.get(k, 0) - first.get(k, 0) for k in range(rules.IDLE_BUCKETS)
        ], None
    return {k: v - first.get(k, 0) for k, v in last.items()}, None


def _unripe(x: Mapping, row: Mapping, seconds: float, whole) -> str | None:
    """Why a class is not known to have been there for one stay of its keys, or None. Its
    late reads show only after that, so until then nothing is offered for it. The stay is
    the class's own where the store reports it, else every tier's stay together; where
    neither is told, or the counts that say how long the class has been there are not, it
    is not known, which is not "long enough"."""
    stay = x["stay"] or whole
    if not stay:
        return NO_STAY
    if "declared" in x["untold"] or "admitted" in x["untold"]:
        return NO_AGE
    age = profile.class_age(row, seconds)
    if age == math.inf:
        # No key came within the profile: the ones it holds are at least the profile old.
        # (Keys that came with none counted before them tell nothing of its age.)
        if row.get("arrived") or not row.get("before"):
            return NO_AGE
        age = seconds
    return YOUNG if age < stay else None


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def actions(snap: Mapping, controls: Sequence[str] = CONTROLS) -> list:
    """One action per class of a usable snapshot: "as it is" and the restrictions its rule
    table can take and its backends can honour. Only "as it is" for a class that may not be
    touched (snapshot's `fixed`). No demote or retain_s choice on a store of one tier, no
    weight choice where the top tier keeps its own order (_cannot). `controls` that are no
    list of names offer nothing, and say so (`withheld`); a name among them that is no
    control is ignored and named on every action (`ignored_controls`, unknown_controls()).
    Restrictions only: nothing tells
    what a class not stored now would read or write. `withheld`: choices that wait for
    evidence (a class not known to have been there one stay; retain_s where the state does
    not tell its idle buckets)."""
    if not snap.get("usable"):
        return []
    ignored = unknown_controls(controls)
    controls, refused = _controls(controls)
    controls = controls or ()
    two = (
        _cannot(snap, "demote") is None
    )  # a tier below: demote and retain_s mean something
    whole = sum(v for v in snap["stays"].values() if v) or None
    out = []
    for c, x in sorted(snap["classes"].items()):
        choices = [{"settings": {}, "size": 0}]
        rule = x["rule"]
        if x["fixed"] is None:
            if (
                "weight" in controls
                and _cannot(snap, "weight") is None
                and rule["weight"] < rules.W_MAX
            ):
                choices.append(
                    {"settings": {f"{c}.weight": rules.W_MAX}, "size": SIZE["weight"]}
                )
            if "retain_s" in controls and two and snap["edges"] is not None:
                stay = x["stay"] or whole
                for r in rules.RETAIN:
                    if (
                        r
                        and stay
                        and r < stay
                        and (not rule["retain_s"] or r < rule["retain_s"])
                    ):
                        choices.append(
                            {"settings": {f"{c}.retain_s": r}, "size": SIZE["retain_s"]}
                        )
            if "demote" in controls and two and rule["demote"]:
                choices.append(
                    {"settings": {f"{c}.demote": False}, "size": SIZE["demote"]}
                )
            if "admit" in controls:
                choices.append(
                    {"settings": {f"{c}.admit": False}, "size": SIZE["admit"]}
                )
        action = {"name": c, "choices": choices, "fixed": x["fixed"]}
        if ignored:  # names that are no control: tolerated, and said
            action["ignored_controls"] = ignored
        if refused:  # nothing was asked that can be offered: not "nothing fits"
            action["withheld"] = refused
        elif x["fixed"] in WAITS:
            action["withheld"] = x["fixed"]
        elif (
            x["fixed"] is None
            and "retain_s" in controls
            and two
            and snap["edges"] is None
        ):
            action["withheld"] = NO_BUCKETS
        out.append(action)
    return out


def _effect(snap: Mapping, settings: Mapping) -> dict:
    """What a complete policy does on one store, class by class, from the profile: the reads
    each class keeps, the bytes freed in each tier, the moves to the lowest tier that stop, the
    bytes no longer put. `freed_sure` and `stopped_sure` are the part that is certain: a class
    that is no longer in a tier at all (admit off, demote off). What retain_s and a weight
    free or keep from moving down rests on how long each key has been idle when the tier
    gives it up, which no profile tells: `inferred` names those. `unknown`: why nothing can
    be said (a rule looser than the one in force). `no_reads`: why the reads under this
    policy are not known (a class's count of them cannot be read, or the policy stops the
    moves of a class that does not tell what it read back from the lowest tier). `stops`:
    the classes whose moves down stop (`stops_sure`: for certain); `no_put`: a class no
    longer admitted whose puts are not known."""
    media, edges = snap["media"], snap["edges"]
    top, lowest = media[0], media[-1]
    out = {
        "reads": 0.0,
        "freed": {t: 0.0 for t in media},
        "freed_sure": {t: 0.0 for t in media},
        "stopped": 0.0,
        "stopped_sure": 0.0,
        "declined": 0.0,
        "inferred": [],
    }
    out.update(unknown=None, kept=set(), touched=[], by_class={})
    out.update(no_reads=snap["reads_why"], stops=[], stops_sure=[], no_put=False)
    out.update(reads_low=0.0, reads_high=0.0)
    # A class the last state does not tell, and an earlier one did: what it holds, reads and
    # moves now is not told, so neither is what a change of its rule does. (A class no
    # sample tells holds and counts nothing as far as the store says: a rule for it
    # changes nothing that is measured.)
    for c in snap.get("lost", ()):
        if any(k.startswith(f"{c}.") for k in settings):
            out["unknown"] = (
                f"{c}: the class is not in the last sample's state, so what a change of "
                "its rule does is not known"
            )
    # Every class the state tells: the ones with a choice, and the ones that hold nothing
    # here (no choice of their own; a policy made for several stores still changes their
    # rule, and they read and move down what they count).
    for c, x in [*snap["classes"].items(), *snap["others"].items()]:
        old = x["rule"]
        new = {f: settings.get(f"{c}.{f}", old[f]) for f in old}
        whole = x["read"] or 0.0
        # by idle time; where that is not told, all of it at once (retain_s then is not known)
        reads = list(x["reads_by_idle"] or [whole] + [0.0] * (rules.IDLE_BUCKETS - 1))
        if new == old:
            out["reads"] += whole
            out["reads_low"] += whole
            out["reads_high"] += whole
            out["by_class"][c] = whole
            out["kept"].add(c)
            continue
        split = False  # the cut by idle time keeps some of its accesses and not others
        lost_least = lost_most = 0.0  # what stopping its moves loses, between two ends
        looser = (
            (new["admit"] and not old["admit"])
            or (new["demote"] and not old["demote"])
            or (
                old["retain_s"]
                and (not new["retain_s"] or new["retain_s"] > old["retain_s"])
            )
            or new["weight"] < old["weight"]
        )
        if looser:
            out["unknown"] = (
                f"{c}: nothing tells what a rule looser than the one in force would do"
            )
            continue
        if "live" in x["untold"]:
            out["unknown"] = (
                f"{c}: {x['untold']['live']}, so what a change of its rule frees is not "
                "known"
            )
            continue
        out["touched"].append(c)
        freed = {t: 0.0 for t in media}
        sure = {t: 0.0 for t in media}
        stops = stops_sure = False
        if not new["admit"]:
            reads, freed, stops = [], dict(x["held"]), True
            sure, stops_sure = dict(x["held"]), True
            out["declined"] += x["put"] or 0.0
            out["no_put"] = out["no_put"] or x["put"] is None
        else:
            out["kept"].add(c)
            r = new["retain_s"]
            if r and (not old["retain_s"] or r < old["retain_s"]) and edges is None:
                out["unknown"] = (
                    f"{c}: the state does not tell the idle times its buckets end at, so "
                    f"what retain_s {r} keeps is not known"
                )
                continue
            if (
                r
                and (not old["retain_s"] or r < old["retain_s"])
                and x["reads_by_idle"] is None
            ):
                out["unknown"] = (
                    f"{c}: how long its keys were idle when they were read is not told, "
                    f"so what retain_s {r} keeps is not known"
                )
                continue
            if r and (not old["retain_s"] or r < old["retain_s"]):
                # held to r seconds idle: later reads are lost, and that share of its bytes goes
                reads = [
                    v if edges[min(i, len(edges) - 1)] <= r else 0.0
                    for i, v in enumerate(reads)
                ]
                # Bytes read are shared out over idle time as the accesses are, which
                # does not say which accesses carried them: where the cut keeps some of
                # the accesses and not others, what it keeps is between none and all.
                kept_n = sum(
                    n
                    for i, n in enumerate(x["asked"] or ())
                    if edges[min(i, len(edges) - 1)] <= r
                )
                split = snap["measured"] and (
                    x["idle_why"] is not None or 0 < kept_n < sum(x["asked"] or ())
                )
                stay = x["stay"] or sum(v for v in snap["stays"].values() if v) or r
                gone = sum(x["held"].values()) * max(0.0, 1.0 - r / stay)
                for t in reversed(media):  # the lowest tier's bytes first
                    freed[t] = min(x["held"].get(t, 0.0), gone)
                    gone -= freed[t]
                stops = (
                    len(media) > 1
                    and snap["stays"][top] is not None
                    and r <= snap["stays"][top]
                )
                out["inferred"].append(
                    f"{c}: what retain_s {r} frees and keeps from moving down is inferred "
                    "from the tiers' mean stays (a key's own idle time when a tier gives it "
                    "up is not in the profile)"
                )
            if not new["demote"] and old["demote"] and len(media) > 1:
                # what it read back from the lowest tier is lost with its copy there
                if x["reads_by_tier"] is None:
                    told = x["untold"].get("read_bytes_by_tier") or x["untold"].get(
                        "reads_by_tier"
                    )
                    out["no_reads"] = out["no_reads"] or (
                        f"{c}: {told}, so what it read back from tier {lowest}, which "
                        "stopping its moves loses, is not known"
                    )
                lost = (x["reads_by_tier"] or {}).get(lowest, 0.0)
                # ... and what no tier is told for may have been read from it too
                lost_least, lost_most = lost, lost + x["tier_untold"]
                for i in reversed(range(len(reads))):
                    take = min(reads[i], lost)
                    reads[i] -= take
                    lost -= take
                freed[lowest], stops = x["held"].get(lowest, 0.0), True
                sure[lowest], stops_sure = freed[lowest], True
            if new["weight"] > old["weight"]:
                freed[top] = max(
                    freed[top],
                    x["held"].get(top, 0.0) * (1 - old["weight"] / new["weight"]),
                )
                out["inferred"].append(
                    f"{c}: what a weight of {new['weight']:g} frees in tier {top} is inferred"
                )
        # What it keeps: the estimate (what no tier is told for taken as lost with the
        # lowest tier's), and the two ends it lies between.
        kept_reads = max(0.0, sum(reads) - (lost_most - lost_least))
        low, high = (0.0, whole) if split else (sum(reads), sum(reads))
        low = max(0.0, low - (lost_most - lost_least if not split else lost_most))
        high = min(high, max(0.0, whole - lost_least)) if reads else 0.0
        out["reads"] += kept_reads
        out["reads_low"] += min(low, kept_reads)
        out["reads_high"] += max(high, kept_reads)
        out["by_class"][c] = kept_reads
        for t in media:
            out["freed"][t] += min(freed.get(t, 0.0), x["held"].get(t, 0.0))
            out["freed_sure"][t] += min(sure.get(t, 0.0), x["held"].get(t, 0.0))
        if stops and old["demote"]:
            out["stops"].append(c)
            out["stopped"] += x["moved"] or 0.0
        if stops_sure and old["demote"]:
            out["stops_sure"].append(c)
            out["stopped_sure"] += x["moved"] or 0.0
    return out


def class_reads(snap: Mapping, settings: Mapping):
    """{class: bytes a second of its own reads that a complete policy keeps}, or None where
    that is not known: what a caller's own metric of the value of reads is built from.
    Bytes read where the store tells them (snapshot's `measured`), every class that reads
    among them; else the proxy snapshot's `reads_proxy` names, which bounds nothing.
    """
    if not snap.get("usable"):
        return None
    eff = _effect(snap, settings)
    return None if eff["unknown"] or eff["no_reads"] else dict(eff["by_class"])


def _between(per_bucket, edges, a, b) -> tuple:
    """(value, low, high) of what `per_bucket` holds at idle times in (a, b]. Nothing in it is
    under `a`. A bucket cut by `b` counts by the share of it under `b` on the log scale its
    edges are cut on, not at all in `low`, whole in `high`."""
    value = low = high = 0.0
    for i, v in enumerate(per_bucket):
        under = max(a, edges[i - 1] if i else 0.0)
        over = edges[min(i, len(edges) - 1)]
        if v <= 0 or b <= under or over <= under:
            continue
        if b >= over:
            value, low, high = value + v, low + v, high + v
        else:
            part = (
                math.log(b / under) / math.log(over / under)
                if under > 0
                else (b - under) / (over - under)
            )
            value, high = value + v * part, high + v
    return value, low, high


def reads(snap: Mapping, settings: Mapping) -> dict:
    """Bytes a second read back from the cache under a complete policy (the bytes the store
    says were read; a proxy where it does not say, marked as one): what each class's rule
    keeps of its own reads, and, where the lowest tier is short of room, what the keys asked
    for again after a drop bring back when the freed space lets keys stay longer. The low end
    counts only what is freed for certain, and of that only the idle buckets wholly reached.
    A proxy for work avoided, not a measure of it: every byte read counts the same."""
    if not snap.get("usable"):
        return est(None, why=snap.get("why"))
    eff = _effect(snap, settings)
    if eff["unknown"]:
        return est(None, why=eff["unknown"])
    if eff["no_reads"]:
        return est(None, why=eff["no_reads"])
    media = snap["media"]
    top, lowest = media[0], media[-1]
    freed, level = eff["freed"][lowest], snap["tiers"][lowest]
    notes = []
    back = (0.0, 0.0, 0.0)
    if freed > 0 or eff["declined"] > 0 or eff["no_put"]:
        if level["short"] is None:
            notes.append(
                f"whether tier {lowest} is short of room is not known: what freed space would "
                "bring back is not counted"
            )
        elif level["short"] and snap["edges"] is None:
            notes.append(
                "the state does not tell the idle times its buckets end at: what freed "
                "space would bring back is not counted"
            )
        elif level["short"] and (snap["puts_why"] or snap["moves_why"]):
            notes.append(
                f"{snap['puts_why'] or snap['moves_why']}: how long a key stays is not "
                "known, and what freed space would bring back is not counted"
            )
        elif level["short"]:
            stays = snap["stays"]
            was = sum(v for v in stays.values() if v)
            low_stay = stays[lowest] or 0.0
            first = stays[top] or 0.0
            if lowest != top and eff["declined"] > 0 and snap["tiers"][top]["short"]:
                rest = snap["put"] - eff["declined"]
                first = snap["tiers"][top]["held"] / rest if rest > 0 else math.inf
            gone = [0.0] * rules.IDLE_BUCKETS
            for c in eff["kept"]:
                x = snap["classes"].get(c) or snap["others"][c]
                if x["counts_gone"]:
                    gone = [g + v for g, v in zip(gone, x["gone_by_idle"])]

            def reach(given_up):
                """How long a key stays once that much of the lowest tier is given up."""
                longer = (
                    low_stay / (1 - given_up / level["held"])
                    if given_up < level["held"]
                    else math.inf
                )
                return longer + (first if lowest != top else 0.0)

            value, _, high = _between(gone, snap["edges"], was, reach(freed))
            low = _between(gone, snap["edges"], was, reach(eff["freed_sure"][lowest]))[
                1
            ]
            back = (value, low, high)
            notes += eff["inferred"]
            notes.append(
                "only chain classes count the keys asked for again after a drop: what freed "
                "space brings back to other classes is not counted"
            )
    # Space freed in a tier that is short of room (or not known not to be) lets keys stay
    # longer, and what that brings back is a model where it is counted and is not counted
    # for every class: the reads may be over the high end by it. The low end is the reads
    # that are kept, with nothing of it.
    # Moves that stop leave room there as well, whatever the class held at the samples.
    freeing = freed > 0 or eff["declined"] > 0 or eff["no_put"] or bool(eff["stops"])
    return est(
        eff["reads"] + back[0],
        eff["reads_low"],
        eff["reads_high"] + back[2],
        note="; ".join(notes) or None,
        proxy=snap["reads_proxy"],  # no bound either way where the reads are a proxy
        open_high=REGAIN if freeing and level["short"] is not False else None,
    )


def ssd_writes(
    snap: Mapping, settings: Mapping, sooner: float = 0.0, later: float = 0.0
) -> dict:
    """Bytes the store's device will have taken by the day's end under a complete policy:
    the day's account (profile.ssd_account: the spend as a pair, other writers, resets) less what the
    moves that stop are credited with (profile.ssd_credit: guaranteed only from whole move counts).
    The estimate and the favourable end count every move taken to stop; the conservative end
    only the moves that stop for certain (a class no longer admitted, or no longer demoted).
    What makes a saving CERTAIN, interval by interval: the page tells what the moves wrote
    to the lowest tier and that none failed; the moves wrote no more than the classes count
    as moved down; where the page tells the bytes offloaded, no more than the classes count
    (else keys of no class moved); and then only what is left once every other class has
    written all it counts. The classes count whole pages and the page counts payload, so
    the classes' counts bound their writes from above and the certain part shrinks by the
    rounding. Not seen by these counts: a move of a key of no class smaller than that
    rounding. Full attribution would need what each class's moves WROTE (a per-class count
    the store does not have), or the target's page size beside the classes' move counts.
    `sooner`, `later`: seconds by which the day may end before or after the store's own
    count of it (another writer of its drive counts the same day a little apart): the low end
    is taken to the earlier end of the day, the high end to the later one.
    """
    if not snap.get("usable"):
        return est(None, why=snap.get("why"))
    eff = _effect(snap, settings)
    if eff["unknown"]:
        return est(None, why=eff["unknown"])
    a = snap["account"]
    if a is None:
        return est(None, why=snap["account_why"])
    _, mid, most = snap["credit"](eff["stopped"])
    least = snap["credit"](eff["stopped_sure"])[0]
    notes = list(eff["inferred"]) if eff["stopped"] > eff["stopped_sure"] else []
    if eff["stopped"] > 0 and snap["unsure"]:
        notes.append(snap["unsure"])
    if not eff["stops"]:
        # No class's moves stop: nothing is saved, at either end. (profile.ssd_credit's "at most"
        # for classes that count nothing is what the moves wrote beyond every class's
        # count, which is a saving only where some class's moves stop.)
        least = mid = most = 0.0
    elif snap["moves_why"] or snap.get("credit_why"):
        # A class's count of what it moved down cannot be read: what the others' moves
        # wrote is not bounded by their counts any more, so no cut saves anything for
        # certain, and the most one can save is all the moves wrote. The same where what
        # the moves wrote, or that none failed, is a sum of series that is not whole.
        least, most = 0.0, snap["most_moved"]
        notes.append(
            f"{snap['moves_why'] or snap['credit_why']}: what stopping moves saves is "
            "credited with nothing for certain"
        )
    elif snap["certain"] is not None and eff["stops_sure"]:
        # no more for certain than each interval of the profile bears out by itself
        borne = snap["certain"](eff["stops_sure"])
        if borne < least:
            least = borne
            notes.append(
                f"{snap['offload_why']}: what the classes' own moves wrote there is not "
                "told apart, and a cut is credited with nothing for certain in such an "
                "interval"
                if snap["offload_why"]
                else "the moves' writes and the classes' counts of what they moved down do "
                "not fall in the same intervals of the profile: a cut is credited for "
                "certain only with what each interval bears out"
            )
    if eff["stops"] and least > 0 and snap["assumed"]:
        notes.append(
            f"the certain part takes every move for a class's: {snap['assumed']}"
        )
    if eff["declined"] > 0:
        notes.append(
            "a class no longer admitted changes how long the others stay in the top tier, and "
            "with it what they write below: not estimated"
        )
    return est(
        a["prior"] + a["high"] + max(0.0, a["future"] - mid) * a["left"],
        a["prior"]
        + a["low"]
        + max(0.0, a["future"] - most) * max(0.0, a["left"] - sooner),
        a["prior"] + a["high"] + max(0.0, a["future"] - least) * (a["left"] + later),
        note="; ".join(notes) or None,
    )


def fill(snap: Mapping, settings: Mapping, tier: str) -> dict:
    """The share of a tier's capacity in use under a complete policy. Where the tier is short
    of room the others take what is freed: it stays as full as it is, and only the low end
    counts the freed bytes. Where it has room, the high end counts only what leaves it for
    certain."""
    if not snap.get("usable"):
        return est(None, why=snap.get("why"))
    eff = _effect(snap, settings)
    if eff["unknown"]:
        return est(None, why=eff["unknown"])
    level = snap["tiers"].get(tier)
    if level is None or level["fill"] is None:
        return est(
            None,
            why=(level or {}).get("fill_why")
            or f"the page does not tell tier {tier}'s fill",
        )
    less = max(0.0, level["fill"] - eff["freed"][tier] / level["capacity"])
    sure = max(0.0, level["fill"] - eff["freed_sure"][tier] / level["capacity"])
    notes = list(eff["inferred"]) if sure > less else []
    if level["short"] is False:
        return est(less, less, sure, note="; ".join(notes) or None)
    if level["short"] is None:
        notes.append(f"whether tier {tier} is short of room is not known")
    return est(level["fill"], less, level["fill"], note="; ".join(notes) or None)


# -------------------------------------------------------------------------- one store, or several
def cluster(
    members: Mapping[str, Mapping],
    expected: Sequence[str] | None = None,
    devices: Mapping[str, Mapping] | None = None,
    generation=None,
    at: float | None = None,
    stale_s: float | None = None,
) -> dict:
    """Stores that take one policy. `members`: name -> snapshot(); `expected`: who should be
    there (default: the members given); `devices`: drive -> {"stores": [...], and, once for
    the drive, "other_bytes_per_s" and "other_spent_bytes" of its other writers} (default:
    each store its own drive: the one its snapshot names where it was given one, else one
    of its own under the member's key, so that two stores never share a drive by a name
    nobody gave); `generation`: the number of the policy
    the members should be under, where their controller numbers them (snapshot's
    `generation`); `at`, `stale_s`: a member whose profile ends more than stale_s before `at`
    is stale.

    The members given are everyone known to WRITE; `expected` are the ones the policy is
    for. A store with a profile that is not expected keeps its table: it takes no part in
    the policy's metrics, and what it writes counts on its drive as it is (`others`: why its
    profile cannot be read, or None).
    `status`: why what is measured at a member is not known, or None: missing, unusable,
    stale, at another generation. And, generation or not, the members have to be under ONE
    rule table: the tables in force are compared, and where they differ no member is taken
    for the cluster's policy. (A store's own revision counter is not compared: two stores
    under the same table count their writes differently.)
    `device_why`: why a drive's figures are not known: every expected member has to be among
    the stores of exactly one drive, and of the one its snapshot names where it names one;
    and a drive's `stores` have to be a list of names.
    `ask`: why nothing can be asked of this cluster, or None: `expected` that is no list of
    names, or that names a store twice (one store, or two of one name: its figures would
    count twice in every sum).
    """
    ask = None
    # The containers first: a mapping is a mapping, as a list of names is a list (_names).
    if not isinstance(members, Mapping) or not all(
        m is None or isinstance(m, Mapping) for m in members.values()
    ):
        ask = (
            "the members are no mapping of a store's name to its snapshot: nothing is "
            "decided"
        )
        members = (
            {n: m for n, m in members.items() if m is None or isinstance(m, Mapping)}
            if isinstance(members, Mapping)
            else {}
        )
    if devices is not None and not isinstance(devices, Mapping):
        ask = ask or (
            f"the drives ({devices!r}) are no mapping of a drive to its record: nothing "
            "is decided"
        )
        devices = None
    if expected is not None:
        if _names(expected) is None:
            ask = ask or (
                f"the stores expected ({expected!r}) are no list of names: nothing is "
                "decided"
            )
            expected = [
                n
                for n in (
                    expected
                    if isinstance(expected, (list, tuple, set, frozenset))
                    else ()
                )
                if isinstance(n, str)
            ]
        twice = sorted({n for n in expected if list(expected).count(n) > 1})
        if twice and ask is None:
            ask = (
                f"{', '.join(twice)} is expected more than once (one store, or several "
                "of one name?): nothing is decided"
            )
    names = sorted(set(expected) if expected is not None else members)
    # Everyone known to write: the policy's targets, and any other store a profile was given
    # for. A store that is not a target keeps the table it has, and its writes count on the
    # drive it shares all the same. A store named with no profile (None) is a writer whose
    # figures are not known.
    writers = sorted(set(names) | set(members))
    members = {n: m for n, m in members.items() if m is not None}

    def readable(n):
        m = members.get(n)
        if m is None:
            return "no profile from it"
        if not m.get("usable"):
            return m.get("why") or "its profile cannot be read"
        if stale_s is not None and at is not None and m["interval"][1] < at - stale_s:
            return (
                f"its profile ends {at - m['interval'][1]:.0f} s before the cluster's"
            )
        return None

    status = {}
    for n in names:
        m = members.get(n)
        status[n] = readable(n)
        if (
            status[n] is None
            and generation is not None
            and m.get("generation") != generation
        ):
            status[n] = (
                "it does not tell the generation of the policy it is under"
                if m.get("generation") is None
                else f"it is under policy generation {m['generation']}, the cluster's is "
                f"{generation}"
            )
    others = {n: readable(n) for n in writers if n not in status}
    # One policy: the tables in force, compared by value (a rule table is the same table
    # whatever order its rules were written in).
    under: dict = {}
    for n in names:
        if status[n] is None:
            table = json.dumps(members[n]["policy"], sort_keys=True, default=str)
            under.setdefault(table, []).append(n)
    if len(under) > 1:
        groups = sorted(under.values(), key=lambda g: (-len(g), g))
        told = " / ".join(", ".join(g) for g in groups)
        for n in names:
            if status[n] is None:
                status[n] = f"the members are not under one rule table ({told})"
    # Generations their controller gave them, where no target was asked for: two members that
    # tell different ones are not under one policy, whatever their tables look like. (A member
    # that tells none is not held against the others: a restart loses nothing here.)
    numbered = {
        n: members[n]["generation"]
        for n in names
        if status[n] is None and members[n].get("generation") is not None
    }
    if len(set(numbered.values())) > 1:
        told = ", ".join(f"{n}: {g}" for n, g in sorted(numbered.items()))
        for n in names:
            if status[n] is None:
                status[n] = f"the members tell different policy generations ({told})"
    device_why: dict = {}
    if devices is None:
        devices = {}
        for n in writers:
            # the drive its snapshot was given; else its own, under the member's key (a
            # snapshot's default name is the same for every store and names no drive)
            m = members.get(n)
            d = m["device"] if m is not None and m.get("device_given") else n
            devices.setdefault(d, {"stores": []})["stores"].append(n)
    else:
        told = {}
        for d, dev in devices.items():
            stores = dev.get("stores") if isinstance(dev, Mapping) else None
            whole = _names(stores) is not None
            told[d] = {
                **(dev if isinstance(dev, Mapping) else {}),
                "stores": list(stores) if whole else [],
            }
            if not whole:
                device_why[d] = "its stores are not told as a list of names"
        devices = told
    listed: dict = {}
    for d, dev in devices.items():
        for n in dev["stores"]:
            listed.setdefault(n, []).append(d)
    # A drive's figures are known only where every writer is among the stores of exactly one
    # drive, the one its snapshot names. Each finding marks every drive it touches: a store
    # listed twice also leaves the drive it names unknown.
    for d in sorted(devices):
        for n in devices[d]["stores"]:
            m = members.get(n)
            named = m["device"] if m is not None and m.get("device_given") else None
            if len(listed[n]) > 1:
                device_why.setdefault(
                    d, f"{n} is among the drives' stores {len(listed[n])} times"
                )
                if named is not None:
                    device_why.setdefault(
                        named,
                        f"{n} writes to it and is among the stores of "
                        + ", ".join(sorted(set(listed[n]))),
                    )
            if n not in writers:
                device_why.setdefault(
                    d, f"{n} is among its stores and is no member of the cluster"
                )
            if named is not None and named != d:
                device_why.setdefault(d, f"{n} says it writes to {named}")
                device_why.setdefault(
                    named, f"{n} writes to it and is among {d}'s stores"
                )
    # A writer no drive has among its stores still writes to one: the one its snapshot names
    # (its own, where it names none). That drive's figures are not known; and where the
    # writer names none, it may be any of the drives listed.
    for n in writers:
        if n in listed:
            continue
        m = members.get(n)
        own = m["device"] if m is not None and m.get("device_given") else n
        device_why.setdefault(own, f"{n} writes to it and is not among its stores")
        if m is None or not m.get("device_given"):
            for d in devices:
                device_why.setdefault(
                    d, f"{n} is a member and no drive has it among its stores"
                )
    return {
        "names": names,
        "members": dict(members),
        "status": status,
        "others": others,
        "devices": dict(devices),
        "device_why": device_why,
        "ask": ask,
    }


def together(parts: Sequence[Mapping]) -> dict:
    """The sum of estimates of disjoint things; not known where one of them is not."""
    for e in parts:
        if e["value"] is None:
            return est(None, why=e["why"])
    notes = sorted({e["note"] for e in parts if e.get("note")})
    return est(
        sum(e["value"] for e in parts),
        sum(e["low"] for e in parts),
        sum(e["high"] for e in parts),
        note="; ".join(notes) or None,
        proxy=next((e["proxy"] for e in parts if e.get("proxy")), None),
        open_high=next((e["open_high"] for e in parts if e.get("open_high")), None),
    )


def metrics(clu: Mapping) -> list:
    """The metrics a cluster's (or one store's) snapshots support, each as one function of a
    complete policy that tells every scope it knows:
      reads        bytes/s read back: ("node", n) and, where every node tells, the cluster's
      ssd_writes   bytes by the day's end: ("device", d), every store on the drive and its
                   other writers once, and the cluster's where every drive tells
      <tier>_fill  share of capacity: ("node", n), and the cluster's as the bytes in use over
                   the capacity in all (a share is not summed)
    A node whose data is missing, stale or under another policy tells nothing at its scopes
    and leaves every sum it is part of unknown: a total is never made of the nodes that
    answered. A drive whose stores are not told whole and once (cluster's `device_why`), or
    whose other writers are told by half or as something that is no rate or spend, or whose
    writers do not count the same day (DAY_SLACK_S), is unknown.
    """

    def node(n, f, settings, *more):
        why = clu["status"][n]
        return (
            est(None, why=f"{n}: {why}")
            if why
            else f(clu["members"][n], settings, *more)
        )

    def summed(f):
        def told(settings):
            out = {("node", n): node(n, f, settings) for n in clu["names"]}
            out[CLUSTER] = together(list(out.values()))
            return out

        return told

    def shares(tier):
        def told(settings):
            out = {("node", n): node(n, fill, settings, tier) for n in clu["names"]}
            used, total = [], 0.0
            for n in clu["names"]:
                e = out[("node", n)]
                if e["value"] is None:
                    used = [e]
                    break
                cap = clu["members"][n]["tiers"][tier]["capacity"]
                total += cap
                used.append(
                    est(
                        e["value"] * cap,
                        e["low"] * cap,
                        e["high"] * cap,
                        note=e.get("note"),
                    )
                )
            all_ = together(used)
            out[CLUSTER] = (
                all_
                if all_["value"] is None or not total
                else est(
                    all_["value"] / total,
                    all_["low"] / total,
                    all_["high"] / total,
                    note=all_.get("note"),
                )
            )
            return out

        return told

    def writer(n, settings, sooner=0.0, later=0.0):
        """What store `n` writes to its drive: under the policy where it is one of its
        targets, as it is where it is another store on the drive."""
        if n in clu["status"]:
            return node(n, ssd_writes, settings, sooner, later)
        why = clu["others"].get(n, "no profile from it")
        return (
            est(None, why=f"{n}: {why}")
            if why
            else ssd_writes(clu["members"][n], {}, sooner, later)
        )

    def amount(x):
        return (
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(x)
            and x >= 0
        )

    def writes_(settings):
        out = {}
        whys = clu.get("device_why", {})
        for d, dev in sorted(clu["devices"].items()):
            if d in whys:
                out[("device", d)] = est(None, why=f"{d}: {whys[d]}")
                continue
            if not dev["stores"]:
                # No store of the drive is told: nothing says what is written to it, nor
                # (for its other writers' rate) how much of the day is left.
                out[("device", d)] = est(
                    None,
                    why=f"{d}: no store of it is told, so what it will have taken by the "
                    "day's end is not known",
                )
                continue
            # One day for the drive: where its writers' days end at different instants, their
            # projections are of different days and do not add up to the drive's. Within the
            # slack they are taken for one day whose end is known only that closely: the high
            # end of each writer's figure goes to the latest of the ends, the low end to the
            # earliest, so that a bound is not met by the seconds the clocks disagree on.
            ends = {
                n: clu["members"][n]["interval"][1]
                + clu["members"][n]["account"]["left"]
                for n in dev["stores"]
                if n in clu["members"]
                and clu["members"][n].get("usable")
                and clu["members"][n].get("account") is not None
            }
            if ends and max(ends.values()) - min(ends.values()) > DAY_SLACK_S:
                first, last = min(ends, key=ends.get), max(ends, key=ends.get)
                out[("device", d)] = est(
                    None,
                    why=f"{d}: its writers do not count the same day ({first}'s ends "
                    f"{ends[last] - ends[first]:.0f} s before {last}'s)",
                )
                continue
            soonest, latest = (
                (min(ends.values()), max(ends.values())) if ends else (0.0, 0.0)
            )
            parts = [
                writer(
                    n,
                    settings,
                    ends[n] - soonest if n in ends else 0.0,
                    latest - ends[n] if n in ends else 0.0,
                )
                for n in sorted(dev["stores"])
            ]
            rate, spent = dev.get("other_bytes_per_s"), dev.get("other_spent_bytes")
            if (rate is None) != (spent is None):
                parts.append(
                    est(
                        None,
                        why=f"{d}: its other writers need their bytes so far and their rate, both",
                    )
                )
            elif rate is not None and not (amount(rate) and amount(spent)):
                parts.append(
                    est(
                        None,
                        why=f"{d}: its other writers' rate {rate!r} or bytes so far {spent!r} "
                        "cannot be",
                    )
                )
            elif rate is not None and all(e["value"] is not None for e in parts):
                # The drive's other writers. Their bytes so far are taken as told at the end
                # of the LATEST profile among the drive's stores, and they write on to the
                # day's end: the latest of the stores' ends for the estimate and the high
                # end, the earliest for the low end. Where the profiles end at different
                # times the high end also covers a spend that was read at the earliest
                # profile's end (which of the two the caller meant is not told).
                profile_ends = [clu["members"][n]["interval"][1] for n in dev["stores"]]
                told_at = max(profile_ends)
                parts.append(
                    est(
                        spent + rate * max(0.0, latest - told_at),
                        spent + rate * max(0.0, soonest - told_at),
                        spent + rate * max(0.0, latest - min(profile_ends)),
                    )
                )
            out[("device", d)] = together(parts)
        for d in sorted(set(whys) - set(clu["devices"])):
            out[("device", d)] = est(None, why=f"{d}: {whys[d]}")
        out[CLUSTER] = together(list(out.values()))
        return out

    tiers = sorted(
        {
            t
            for n in clu["names"]
            if not clu["status"][n]
            for t in clu["members"][n]["media"]
        }
    )
    return [
        {
            "name": "reads",
            "unit": BYTES_PER_S,
            "horizon": "the profile's rate",
            "estimate": summed(reads),
        },
        {
            "name": "ssd_writes",
            "unit": BYTES,
            "horizon": "by the day's end",
            "estimate": writes_,
        },
        *(
            {
                "name": f"{t.lower()}_fill",
                "unit": SHARE,
                "horizon": "steady state",
                "estimate": shares(t),
            }
            for t in tiers
        ),
    ]


def shared_actions(clu: Mapping, controls: Sequence[str] = CONTROLS) -> list:
    """One action per class for the whole cluster: the choices every member that holds the
    class can honour (a class fixed on one member is fixed for all, and withheld for all where
    one member lacks the evidence). A member that holds none of a class has no say in its
    choices, unless the class may not be touched there. Members whose data is not usable
    offer nothing and take no choice away for want of evidence: their limits stay
    unresolved instead. What may not be touched on a target (kept) is not evidence: it
    takes the class's choices away whatever that target sampled, readable or not."""
    per = [
        actions(clu["members"][n], controls)
        for n in clu["names"]
        if not clu["status"][n]
    ]
    out, withheld = {}, {}
    for acts in per:
        for a in acts:
            mine = {_text(c["settings"]): c for c in a["choices"]}
            if a["name"] in out:
                out[a["name"]] = {k: c for k, c in out[a["name"]].items() if k in mine}
            else:
                out[a["name"]] = mine
            if a.get("withheld"):
                withheld[a["name"]] = a["withheld"]
    # A class that may not be touched on one target (a chain pool's, a protected one) may
    # not be touched at all: one policy would write its rule there too. The target says so
    # by what it is configured to keep, not by its rows: also where it holds none of the
    # class, where its states do not tell the class, where its profile cannot be read.
    # The same for what a target cannot honour (a weight, a move down): barred() asks both
    # of every target for every choice.
    for c in out:
        out[c] = {
            k: v for k, v in out[c].items() if not k or not barred(clu, v["settings"])
        }
    ignored = unknown_controls(controls)
    return [
        {
            "name": n,
            "choices": list(c.values()),
            **({"withheld": withheld[n]} if n in withheld else {}),
            **({"ignored_controls": ignored} if ignored else {}),
        }
        for n, c in sorted(out.items())
    ]


def tune(
    samples: Sequence[Mapping],
    objectives: Sequence[Mapping] | None = None,
    limits: Sequence[Mapping] | None = None,
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    protect: Sequence[str] = (),
    facts: Mapping | None = None,
    controls: Sequence[str] = CONTROLS,
    more_metrics: Callable | None = None,
    most: int = MOST,
    policy: str = POLICY,
) -> dict:
    """Recommend a table for one store without applying it.

    The result includes values, tables, explanations (why and text) and
    groups of changes (items). The full decision is in why["decision"].
    The default objective awards one point per MB/s read from cache. If facts
    include umbp.ssd_write_budget_tb_per_day, the drive's daily write budget
    is enforced alongside any explicit limits. Supply additional metrics with
    more_metrics(cluster), which returns a sequence of metric records.
    """
    snap = snapshot(samples, chain, tiers, protect, facts)
    return tune_cluster(
        {snap["name"]: snap},
        objectives,
        limits,
        facts,
        controls,
        more_metrics,
        most,
        policy,
    )


def tune_cluster(
    members: Mapping[str, Mapping],
    objectives: Sequence[Mapping] | None = None,
    limits: Sequence[Mapping] | None = None,
    facts: Mapping | None = None,
    controls: Sequence[str] = CONTROLS,
    more_metrics: Callable | None = None,
    most: int = MOST,
    policy: str = POLICY,
    **shape,
) -> dict:
    """tune() for stores that take one policy: `members` name -> snapshot(), `shape` as
    cluster() takes it. One settings mapping is judged on every member; the tables are each
    member's own, of the same values. Names among `controls` that are no control are
    ignored, and named in why["ignored_controls"] and in a line of the text: an outcome
    reached without a control the caller named is never told without saying so."""
    clu = cluster(members, **shape)
    if objectives is None:
        objectives = [
            {
                "metric": "reads",
                "scope": CLUSTER,
                "more": True,
                "scale": 1e6,
                "weight": 1.0,
            }
        ]
    # The operator's allowance is a limit whatever limits the caller adds: it is never
    # replaced by them, and one that cannot be is not passed over.
    limits = list(limits or ())
    facts_why = (
        None
        if facts is None or isinstance(facts, Mapping)
        else f"the facts ({facts!r}) are no mapping: nothing is decided"
    )
    facts = dict(facts or {}) if facts_why is None else {}
    known = metrics(clu) + list(more_metrics(clu) if more_metrics else ())
    if clu["ask"] or facts_why:
        got = _stop(clu["ask"] or facts_why)
    elif _controls(controls)[1]:
        got = _stop(f"{_controls(controls)[1]}: nothing is decided")
    elif profile.bad_fact(facts) == profile.WRITE_BUDGET:
        got = _stop(
            f"the SSD allowance {facts[profile.WRITE_BUDGET]!r} ({profile.WRITE_BUDGET}) "
            "cannot be: nothing is decided"
        )
    else:
        if profile.WRITE_BUDGET in facts:
            limits += [
                {
                    "metric": "ssd_writes",
                    "scope": ("device", d),
                    "at_most": facts[profile.WRITE_BUDGET] * 1e12,
                    "unit": BYTES,
                }
                # every drive a member writes to, also one the mapping leaves out: its
                # figures are not known, and the allowance is not passed over for it
                for d in sorted(set(clu["devices"]) | set(clu["device_why"]))
            ]
        got = decide(shared_actions(clu, controls), known, objectives, limits, most)
        # The tables are checked by themselves, whatever the candidates were made of: a
        # rule is not written for a class some target keeps, nor one a target cannot
        # honour.
        refused = barred(clu, got["settings"])
        if refused:
            got = _stop(f"{'; '.join(refused)}: nothing is decided")
    values = dict(got["settings"])
    ignored = unknown_controls(controls)
    tables = {}
    for n in clu["names"]:
        if clu["status"][n] or not values:
            continue
        m = clu["members"][n]
        mine = {
            pool: table
            for pool, vals in writes.by_pool(values).items()
            if pool in m["state"].get("pools", {})
            for table in [
                writes.table_write(m["state"], pool, vals, policy, m["chain"])
            ]
            if table is not None
        }
        tables[n] = mine
    one = len(clu["names"]) == 1
    items = [
        {
            "classes": group,
            "values": {k: v for c in group for k, v in got["choices"][c].items()},
            "net_bytes_per_s": None,
            "text": [
                f"{', '.join(group)}: "
                + _text({k: v for c in group for k, v in got["choices"][c].items()})
            ],
        }
        for group in got["together"]
    ]
    return {
        "values": values,
        "tables": tables[clu["names"][0]] if one and tables else {} if one else tables,
        "why": {
            "decision": got,
            "revision": {
                n: clu["members"][n].get("revision")
                for n in clu["names"]
                if n in clu["members"]
            },
            "status": clu["status"],
            # names among the controls that are no control: tolerated, never silently
            "ignored_controls": ignored,
        },
        "text": list(got["text"])
        + [f"not known: {g}" for g in got["gaps"]]
        + (
            [
                f"ignored: {', '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} "
                f"no control ({', '.join(CONTROLS)})"
            ]
            if ignored
            else []
        ),
        "items": items,
    }
