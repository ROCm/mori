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
"""Recommend a single store's pool rules from a recorded profile.

Choose the most retained + recovered cache reads (MB/s) among policies
that meet the optional daily SSD write budget. Only the caller can apply it.
"""

from __future__ import annotations

import itertools
import math
from typing import Mapping, Sequence

from . import _optimizer_profile as profile
from . import rules, state, writes

MOST = 20_000
WEIGHTS = (0.25, 0.5, 1, 2, 4, 8, 16)
CONTROLS = ("weight", "retain_s", "demote", "admit")
# Break ties by making fewer changes, then preferring milder restrictions.
SIZE = {"weight": 1, "retain_s": 1, "demote": 2, "admit": 3}
POLICY = "optimize"
YOUNG = "the class has been present for less than one mean stay"
NO_STAY = "missing mean stay"
NO_AGE = "missing class age"
NO_BUCKETS = "missing idle bucket boundaries for retention"
WAITS = (YOUNG, NO_STAY, NO_AGE)
CHAIN_CLASS = "protected chain class"
PROXY = "Read bytes estimated from access counts and mean key size."
REGAIN = "Recovery models chain classes only. Actual reads may exceed the estimate."
MB = 1_000_000
TB = 1_000_000_000_000


def est(value, low=None, high=None, why=None, **details):
    """Only finite, ordered estimates may enter a comparison."""
    low = value if low is None else low
    high = value if high is None else high
    if value is not None and not (
        all(map(profile.real, (low, value, high))) and 0 <= low <= value <= high
    ):
        return est(None, why="Invalid estimate or bounds")
    return {
        "value": value,
        "low": low,
        "high": high,
        "why": why,
        **{k: v for k, v in details.items() if v is not None and v != ""},
    }


def _names(values):
    if isinstance(values, (tuple, list, set, frozenset)) and all(
        isinstance(v, str) for v in values
    ):
        return tuple(values)
    return None


def _controls(controls):
    names = _names(controls)
    return names, None if names is not None else "Expected a list of control names"


def unknown_controls(controls):
    return sorted(set(_names(controls) or ()) - set(CONTROLS))


def _cannot(snap, field):
    return (field == "weight" and not snap["weights"]) or (
        field in ("demote", "retain_s") and len(snap["media"]) < 2
    )


def _fixed(row, fallback_stay, chain, protected):
    """Observe at least a mean stay before restricting a class."""
    if chain:
        return CHAIN_CLASS
    if protected:
        return "protected"
    # Retag can move existing keys into a class even if it declines new puts.
    if not sum(row["held"].values()):
        return "not stored"
    stay = row["stay"] or fallback_stay
    if not stay:
        return NO_STAY
    if row["age"] is None:
        return NO_AGE
    return YOUNG if row["age"] < stay else None


def snapshot(
    samples: Sequence[Mapping],
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    protect: Sequence[str] = (),
    facts: Mapping | None = None,
    *,
    weights: bool = True,
) -> dict:
    """Read a stable store profile once for all candidate policies.

    Invalid core data prevents recommendations. Missing optional counters
    independently limit modeled recovery and guaranteed SSD write savings.
    """
    try:
        chain, protect = _names(chain), _names(protect)
        if chain is None or protect is None or not isinstance(weights, bool):
            raise ValueError("Invalid chain, protect or weights option")
        protect = tuple(map(writes.class_name, protect))
        if facts is not None and not isinstance(facts, Mapping):
            raise ValueError("Expected a mapping of facts")
        histories = profile.histories(samples)
        st = samples[-1]["state"]
        seconds = samples[-1]["t"] - samples[0]["t"]
        observed = state.tiers(st)
        supplied = _names(tiers) if tiers is not None else observed
        media = tuple(t for t in rules.MEDIA if t in (supplied or ()))
        if (
            not media
            or len(media) != len(supplied)
            or (not isinstance(tiers, (set, frozenset)) and supplied != media)
        ):
            raise ValueError("Expected distinct tiers in HBM, DRAM, SSD order")
        # Class demotion counters do not separate moves to intermediate tiers.
        if len(media) > 2 or len(observed) > 2:
            raise ValueError("The optimizer supports one or two tiers")
        if any((e.get("table") or {}).get("split") for e in st["pools"].values()):
            raise ValueError("Expected a single store's rules")
        # Read the actual fixed fields too. An external writer can change them.
        in_force, _ = state.read(st)
        fields = {k for records in histories.values() for r in records if r for k in r}
        classes = {}
        for name, records in histories.items():
            try:
                row = profile.class_stats(records, fields, seconds, media)
                start = profile.first_seen(samples, name, records)
                row["age"] = None if start is None else samples[-1]["t"] - start
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                raise ValueError(f"{name} has invalid counters ({e})") from e
            row["rule"] = {
                k: in_force.get(f"{name}.{k}", v) for k, v in rules.RULE.items()
            }
            rule = row["rule"]
            if name.split(".")[1] in chain:
                for field in rules.CHAIN_FIXED:
                    if rule[field] is not rules.RULE[field]:
                        raise ValueError(f"{name}.{field} conflicts with a chain rule")
            if not (
                profile.real(rule["weight"])
                and rule["weight"] > 0
                and type(rule["retain_s"]) is int
                and rule["retain_s"] >= 0
                and isinstance(rule["admit"], bool)
                and isinstance(rule["demote"], bool)
            ):
                raise ValueError(f"Invalid rule for {name}")
            classes[name] = row
        metric = profile.metrics(samples)
        short = profile.pressure(samples, media, metric)
        revision = state.revision(st)
    except (TypeError, AttributeError, KeyError, ValueError, OverflowError) as e:
        return {"usable": False, "why": f"Invalid profile: {e}"}

    def rate(field):
        values = [row[field] for row in classes.values()]
        return None if None in values else sum(values)

    # Mean stay = bytes held / incoming bytes per second.
    levels = {
        t: {
            "held": sum(x["held"].get(t, 0) for x in classes.values()),
            "short": short[t],
        }
        for t in media
    }
    put, moved = rate("put"), rate("moved")
    stays = {media[0]: levels[media[0]]["held"] / put if put else None}
    if len(media) > 1:
        stays[media[-1]] = levels[media[-1]]["held"] / moved if moved else None
    fallback_stay = sum(stays.values()) if all(stays.values()) else None
    for name, row in classes.items():
        chained = name.split(".")[1] in chain
        row["fixed"] = _fixed(row, fallback_stay, chained, name in protect)
        if not chained:
            row["gone_by_idle"] = None

    edges = st.get("idle_bucket_upper_s")
    if (
        isinstance(edges, (list, tuple))
        and len(edges) == rules.IDLE_BUCKETS - 1
        and all(map(profile.real, edges))
        and edges[0] > 0
        and all(b > a for a, b in zip(edges, edges[1:]))
    ):
        edges = [*edges, 2 * edges[-1]]
    else:
        edges = None

    account = account_why = credit = unsure = None
    try:
        account = profile.ssd_account(samples, media, facts or {}, metric)
    except ValueError as e:
        account_why = str(e)
    if account:
        try:
            credit, unsure = profile.ssd_credit(histories, metric, seconds)
        except ValueError as e:
            unsure = f"{e}. No guaranteed SSD savings."

            def credit(stopped):
                return (0, 0, account["rate"] if stopped else 0)

    # Chain classes stay fixed. Their histogram is shared by every candidate.
    losses = [row["gone_by_idle"] for row in classes.values() if row["gone_by_idle"]]
    measured = "read_bytes" in fields
    proxy = None if measured else PROXY
    if measured and any(
        not row["read"] and any(row["gone_by_idle"] or ()) for row in classes.values()
    ):
        proxy = "Recovery for chain classes without reads uses mean live key size."
    return {
        "usable": True,
        "state": st,
        "current": in_force,
        "pools": state.pools(st),
        "revision": revision,
        "chain": chain,
        "media": media,
        "weights": weights and media[0] != "SSD",  # File SSD owns its eviction order.
        "classes": classes,
        "edges": edges,
        "losses": list(map(sum, zip(*losses))),
        "tiers": levels,
        "put": put,
        "stays": stays,
        "account": account,
        "account_why": account_why,
        "credit": credit,
        "unsure": unsure,
        "measured": measured,
        "reads_proxy": proxy,
        "moves_why": "Missing demoted bytes" if moved is None else None,
        "puts_why": "Missing admitted bytes" if put is None else None,
    }


def actions(snap: Mapping, controls: Sequence[str] = CONTROLS) -> list:
    """Build per-class options independently of scoring and the SSD limit."""
    if not snap.get("usable"):
        return []
    allowed, error = _controls(controls)
    enabled = {k for k in allowed or () if not _cannot(snap, k)}
    stay = sum(v for v in snap["stays"].values() if v)
    actions = []
    for name, row in sorted(snap["classes"].items()):
        old = row["rule"]
        fixed = row["fixed"]
        skip = fixed if fixed in WAITS else error
        options = [{}]
        if not fixed:
            weights = []
            if "weight" in enabled and rules.W_MIN <= old["weight"] <= rules.W_MAX:
                weights = [
                    w
                    for w in WEIGHTS
                    if w != old["weight"]
                    and (len(snap["media"]) > 1 or w > old["weight"])
                ]
                # Multi-tier weights tie on reads. Try the fastest eviction
                # that still covers observed reuse first, then the other weights.
                turn = snap["stays"][snap["media"][0]]
                if len(snap["media"]) > 1 and turn and snap["edges"] and row["asked"]:
                    last = max(
                        (s for s, n in zip(snap["edges"], row["asked"]) if n), default=0
                    )
                    weights.sort(key=lambda w: -w if w * last <= turn else w)
                options.extend({"weight": w} for w in weights)
            if old["demote"] and "retain_s" in enabled:
                if snap["edges"] is None:
                    skip = NO_BUCKETS
                else:
                    limit = min(row["stay"] or stay, old["retain_s"] or math.inf)
                    options.extend(
                        {"retain_s": t} for t in rules.RETAIN if 0 < t < limit
                    )
            if old["demote"] and "demote" in enabled:
                options.append({"demote": False})
                # Retagged keys can still arrive when admission is disabled.
                # Keep the old tuner's joint eviction and no-spill proposals.
                options.extend(
                    {"demote": False, "weight": w} for w in weights if w >= 1
                )
            if "admit" in enabled and old["admit"] and row["put"]:
                options.append({"admit": False})
        choices = [
            {
                "settings": {f"{name}.{k}": v for k, v in option.items()},
                "size": sum(SIZE[k] for k in option),
            }
            for option in options
        ]
        action = {"name": name, "choices": choices, "fixed": fixed}
        if skip:
            action["withheld"] = skip
        actions.append(action)
    return actions


def _effect(snap, settings):
    """Compute a policy once. A weight changes modeled space only on a single tier."""
    top, bottom = snap["media"][0], snap["media"][-1]
    reads = low = high = freed = declined = 0.0
    # Only disabling demotion stops spills from existing and retagged keys.
    # Admission and retention savings cannot certify the upper projection.
    stopped, inferred = [], []
    error = None
    for name, row in snap["classes"].items():
        old = row["rule"]
        whole = row["read"] or 0.0
        value = minimum = maximum = whole
        held = row["held"].get(bottom, 0.0)
        changes = {
            key: settings[f"{name}.{key}"]
            for key in CONTROLS
            if f"{name}.{key}" in settings and settings[f"{name}.{key}"] != old[key]
        }
        if len(changes) > 1 and set(changes) != {"weight", "demote"}:
            return {"error": f"Unsupported combination for {name}"}
        if "admit" in changes:
            if changes["admit"] or not row["put"]:
                return {"error": f"Cannot estimate admission changes for {name}"}
            value = minimum = maximum = 0.0
            declined += row["put"] or 0.0
            freed += held
            if old["demote"] and row["put"]:
                inferred.append(name)
        elif "demote" in changes:
            if changes["demote"] or top == bottom:
                return {"error": f"Cannot estimate new demotions for {name}"}
            if row["reads_by_tier"] is None:
                error = f"{name} has no reliable read split by tier"
            else:
                maximum = max(0.0, whole - row["reads_by_tier"].get(bottom, 0.0))
                value = minimum = max(0.0, maximum - row["tier_untold"])
            freed += held
            stopped.append(name)
        elif "retain_s" in changes:
            seconds = changes["retain_s"]
            edges = snap["edges"]
            if not 0 < seconds < (old["retain_s"] or math.inf):
                return {"error": f"Cannot estimate longer retention for {name}"}
            if not edges or row["reads_by_idle"] is None:
                error = f"{name} has no reliable idle histogram"
            else:
                keep = sum(edge <= seconds for edge in edges)
                value = sum(row["reads_by_idle"][:keep])
                # The histogram counts accesses. A partial bucket selection
                # does not tell how the measured bytes split across accesses.
                asked = row["asked"] or []
                split = 0 < sum(asked[:keep]) < sum(asked)
                if snap["measured"] and split:
                    minimum, maximum = 0.0, whole
                else:
                    minimum = maximum = value
            stay = row["stay"] or sum(v for v in snap["stays"].values() if v)
            if stay:
                freed += min(
                    held, sum(row["held"].values()) * max(0, 1 - seconds / stay)
                )
            if top != bottom and old["demote"] and seconds <= (snap["stays"][top] or 0):
                inferred.append(name)
        elif "weight" in changes and top == bottom:
            if not snap["weights"]:
                return {"error": "This store does not use eviction weights"}
            if changes["weight"] < old["weight"]:
                return {"error": f"Cannot estimate a smaller weight for {name}"}
            freed += held * (1 - old["weight"] / changes["weight"])
        reads += value
        low += min(minimum, value)
        high += max(maximum, value)
    return dict(
        reads=reads,
        low=low,
        high=high,
        freed=freed,
        declined=declined,
        stopped=stopped,
        inferred=inferred,
        read_error=error,
    )


def _between(per_bucket, edges, a, b) -> tuple:
    """Estimate recovered bytes/s in (a, b] and the total in the reached buckets.

    Split a partially reached bucket on the log scale of the idle histogram.
    """
    value = high = 0.0
    for i, v in enumerate(per_bucket):
        under = max(a, edges[i - 1] if i else 0.0)
        over = edges[min(i, len(edges) - 1)]
        if v <= 0 or b <= under or over <= under:
            continue
        if b >= over:
            value, high = value + v, high + v
        else:
            part = (
                math.log(b / under) / math.log(over / under)
                if under > 0
                else (b - under) / (over - under)
            )
            value, high = value + v * part, high + v
    return value, high


def _recovery(snap, effect):
    """Under pressure, count chain reinsertions newly within reach."""
    top, bottom = snap["media"][0], snap["media"][-1]
    level = snap["tiers"][bottom]
    freed, declined = effect["freed"], effect["declined"]
    if not level["short"] or not (freed or declined):
        return 0.0, 0.0
    if not snap["edges"] or snap["puts_why"] or snap["moves_why"]:
        return 0.0, 0.0

    stays = snap["stays"]
    before = sum(v for v in stays.values() if v)
    after = (
        (stays[bottom] or 0) / (1 - freed / level["held"])
        if freed < level["held"]
        else math.inf
    )
    if top != bottom:
        if declined and snap["tiers"][top]["short"]:
            rate = snap["put"] - declined
            after += snap["tiers"][top]["held"] / rate if rate > 0 else math.inf
        else:
            after += stays[top] or 0.0
    return _between(snap["losses"], snap["edges"], before, after)


def _read_rate(snap, effect):
    if effect.get("error") or effect["read_error"]:
        return est(None, why=effect.get("error") or effect["read_error"])
    recovered, high = _recovery(snap, effect)
    possible = effect["freed"] or effect["declined"] or effect["stopped"]
    pressure = snap["tiers"][snap["media"][-1]]["short"]
    return est(
        effect["reads"] + recovered,
        effect["low"],
        effect["high"] + high,
        retained=effect["reads"],
        recovered=recovered,
        proxy=snap["reads_proxy"],
        open_high=REGAIN if possible and pressure is not False else None,
    )


def _project_writes(snap, effect):
    account = snap["account"]
    if effect.get("error") or account is None:
        return est(None, why=effect.get("error") or snap["account_why"])
    stopped, inferred = effect["stopped"], effect["inferred"]
    least, mid, most = snap["credit"](stopped + inferred)
    notes = []
    if inferred:
        least = snap["credit"](stopped)[0]
        notes.append("Inferred savings do not reduce the upper projection.")
    if (stopped or inferred) and snap["unsure"]:
        notes.append(snap["unsure"])
    if effect["declined"]:
        notes.append(
            "The impact of admission on other classes' writes is not estimated."
        )

    def total(spent, saving):
        return (
            account["prior"]
            + spent
            + max(0, account["future"] - saving) * account["left"]
        )

    return est(
        total(account["high"], mid),
        total(account["low"], most),
        total(account["high"], least),
        note=" ".join(notes),
    )


def reads(snap: Mapping, settings: Mapping) -> dict:
    """Estimate retained and recovered bytes/s for one candidate."""
    if not snap["usable"]:
        return est(None, why=snap["why"])
    return _read_rate(snap, _effect(snap, settings))


def ssd_writes(snap: Mapping, settings: Mapping) -> dict:
    """Project end-of-day bytes written, including prior spend and other writers."""
    if not snap["usable"]:
        return est(None, why=snap["why"])
    return _project_writes(snap, _effect(snap, settings))


def _check_budget(estimate, budget):
    """Only the upper projection can establish that a policy fits."""
    slack = None if estimate["high"] is None else budget - estimate["high"]
    if slack is not None and slack >= 0:
        verdict = "within"
    elif estimate["low"] is not None and estimate["low"] > budget:
        verdict = "over"
    else:
        verdict = "unresolved"
    why = estimate["why"]
    if verdict == "unresolved" and not why:
        why = estimate.get("note") or "Projection spans the budget"
    return {
        "estimate": estimate,
        "verdict": verdict,
        "slack": slack,
        "why": why,
    }


def _candidate(snap, settings, budget):
    # Weight alone has no modeled gain on multiple tiers. Try it alone or
    # with the same class's demotion change, never as an unrelated extra.
    if len(snap["media"]) > 1 and len(settings) > 1:
        for key in settings:
            name, field = key.rsplit(".", 1)
            if field == "weight" and f"{name}.demote" not in settings:
                return None
    reasons = rules.structural(
        {**snap["current"], **settings}, snap["pools"], snap["chain"], snap["media"], {}
    )
    if reasons:
        return None
    effect = _effect(snap, settings)
    rate = _read_rate(snap, effect)
    check = (
        _check_budget(_project_writes(snap, effect), budget)
        if budget is not None
        else None
    )
    score = rate["value"] / MB if rate["value"] is not None else None
    return {
        "settings": settings,
        "reads": rate,
        "score": score,
        "check": check,
        "fits": check is None or check["verdict"] == "within",
    }


def _rank(candidate):
    """Prefer higher reads, then fewer, milder and deterministic changes."""
    changes, score = candidate["settings"], candidate["score"]
    return (
        -float(f"{score:.12g}") if score is not None else math.inf,
        len(changes),
        sum(SIZE[k.rsplit(".", 1)[1]] for k in changes),
        tuple(sorted(changes)),  # for tied values, keep the generation order
    )


def _excess(candidate):
    if candidate["fits"]:
        return 0.0
    slack = candidate["check"]["slack"]
    return -slack if slack is not None else math.inf


def _search(snap, choices, budget, most, now, exhaustive):
    """Stream policies. For large searches extend only the best partial policies."""
    if exhaustive:
        # The first combination (no changes) was already evaluated.
        for picks in itertools.islice(itertools.product(*choices), 1, None):
            settings = {key: v for choice in picks for key, v in choice.items()}
            yield _candidate(snap, settings, budget)
        return

    width = max(1, most // sum(map(len, choices)))
    beam = [now]

    # A width of one still considers each editable class, even when
    # the exhaustive-search threshold is smaller than a single pass.
    for options in choices:
        grown = list(beam)
        # Always visit single-class options even if the baseline fell out.
        parents = beam if now in beam else [now, *beam]
        for option, parent in itertools.product(options[1:], parents):
            candidate = _candidate(snap, {**parent["settings"], **option}, budget)
            yield candidate
            if candidate is not None:
                grown.append(candidate)
        beam = sorted(grown, key=lambda c: (_excess(c), _rank(c)))[:width]


def _advice(candidate):
    settings = candidate["settings"]
    check = candidate["check"]
    reads = candidate["reads"]
    return {
        "values": settings,
        "classes": sorted({k.rsplit(".", 1)[0] for k in settings}),
        "score": candidate["score"],
        "projected_bytes": check and check["estimate"]["high"],
        "text": [
            f"Cache reads {reads['retained']/MB:.6g} retained + {reads['recovered']/MB:.6g} recovered MB/s"
        ],
    }


def _decide(snap, controls, budget, most, top_k):
    choices, gaps = [], []
    for action in actions(snap, controls):
        if action.get("withheld"):
            gaps.append(f"{action['name']}: {action['withheld']}")
        choices.append([c["settings"] for c in action["choices"]])

    total = math.prod(map(len, choices))
    exhaustive = total <= most
    now = _candidate(snap, {}, budget)
    if now is None:
        return _stop("Current policy violates pool constraints"), []
    candidates = _search(snap, choices, budget, most, now, exhaustive)
    ranked = ({}, {}, {})
    best = None
    nearest = now
    unresolved = None
    for tried, candidate in enumerate(itertools.chain([now], candidates), 1):
        if candidate is None:
            continue
        if candidate["fits"] and candidate["score"] is not None:
            rank = _rank(candidate)
            if best is None or rank < _rank(best):
                best = candidate
            changes = candidate["settings"]
            if changes:
                # Favor different actions, then classes, then numeric variants.
                # Retain at most K entries at each level of detail.
                kinds = frozenset(k.rsplit(".", 1)[1] for k in changes)
                entry = rank, tried, candidate
                for pool, key in zip(
                    ranked, (kinds, tuple(changes), tuple(changes.items()))
                ):
                    pool[key] = min(entry, pool.get(key, entry))
                    if len(pool) > top_k:
                        del pool[max(pool, key=pool.get)]
        elif unresolved is None:
            check = candidate["check"]
            if check and check["verdict"] == "unresolved":
                unresolved = check["why"]
            elif candidate["fits"]:
                unresolved = candidate["reads"]["why"]
        if _excess(candidate) < _excess(nearest):
            nearest = candidate

    if now["score"] is None:
        best = None
        unresolved = now["reads"]["why"]
    if best is not None:
        outcome = "chosen"
    elif unresolved or gaps:
        outcome = "not enough evidence"
        if unresolved:
            gaps.append(unresolved)
    else:
        outcome = "no policy fits" if exhaustive else "search ended"
    search = {"kind": "all" if exhaustive else "bounded", "tried": tried, "of": total}
    decision = _report(outcome, search, gaps, now, best, nearest, budget)
    unique = {i: c for pool in ranked for _, i, c in sorted(pool.values())}
    picks = itertools.islice(unique.values(), top_k)
    items = [_advice(c) for c in sorted(picks, key=_rank)] if best else []
    return decision, items


def _report(outcome, search, gaps, now, best, nearest, budget):
    """Keep the score, rule changes and budget evidence together for callers."""
    chosen = best or now
    settings = chosen["settings"]
    # Keep the aggregate label used by the timeline reader, even for one store.
    metrics = [
        {
            "metric": "reads",
            "scope": ("cluster", ""),
            "unit": "bytes/s",
            "now": now["reads"],
            "chosen": chosen["reads"],
        }
    ]
    limits = []
    if budget is not None:
        limits.append(
            {
                "metric": "ssd_writes",
                "scope": ("device", "store"),
                "kind": "at most",
                "bound": budget,
                "now": now["check"],
                "chosen": chosen["check"],
            }
        )
    for c in (now, chosen):
        for metric, estimate in (
            ("reads", c["reads"]),
            ("ssd_writes", c["check"] and c["check"]["estimate"]),
        ):
            for key in ("why", "note", "proxy"):
                if estimate and estimate.get(key):
                    gaps.append(f"{metric}: {estimate[key]}")
    method = "exhaustive" if search["kind"] == "all" else "bounded"
    text = [
        f"{outcome} ({method} search, {search['tried']} of {search['of']} policies)"
    ]
    if best is not None:
        r = best["reads"]
        text.append(
            f"Cache reads {r['retained']/MB:.6g} retained + {r['recovered']/MB:.6g} recovered = {best['score']:.6g} MB/s"
        )
    if limits:
        text.append(
            f"SSD budget of {budget/TB:g} TB/day. Projection {chosen['check']['verdict']}."
        )
    changes = {}
    for key, value in settings.items():
        changes.setdefault(key.rsplit(".", 1)[0], {})[key] = value
    return {
        "outcome": outcome,
        "settings": settings,
        "choices": changes,
        "score": {"now": now["score"], "chosen": best and best["score"]},
        "metrics": metrics,
        "limits": limits,
        "gaps": list(dict.fromkeys(gaps)),
        "nearest": (
            None
            if best or budget is None
            else {"settings": nearest["settings"], "checks": [nearest["check"]]}
        ),
        "together": [list(changes)] if changes else [],
        "search": search,
        "text": text,
    }


def _stop(reason, outcome="cannot be asked"):
    return {
        "outcome": outcome,
        "settings": {},
        "choices": {},
        "together": [],
        "score": {"now": None, "chosen": None},
        "metrics": [],
        "limits": [],
        "gaps": [reason],
        "search": {"kind": "none", "tried": 0, "of": 0},
        "text": [reason],
    }


def tune(
    samples: Sequence[Mapping],
    *,
    chain: Sequence[str] = ("kv",),
    tiers: Sequence[str] | None = None,
    protect: Sequence[str] = (),
    facts: Mapping | None = None,
    controls: Sequence[str] = CONTROLS,
    most: int = MOST,
    top_k: int = 5,
    policy: str = POLICY,
) -> dict:
    """Return the standalone choice and up to top_k alternatives for replay.

    The current policy wins ties. It needs no write, so it never occupies
    an alternative slot. An alternative can score below the current policy.

    Set umbp.ssd_write_budget_tb_per_day to require the upper projection to
    fit within the remaining allowance. Otherwise rank by cache reads alone.
    """
    facts = {} if facts is None else facts
    snap = {}
    items = []
    _, error = _controls(controls)
    if error:
        decision = _stop(error)
    elif type(most) is not int or most < 1:
        decision = _stop("The search limit must be a positive integer")
    elif type(top_k) is not int or top_k < 1:
        decision = _stop("top_k must be a positive integer")
    elif not isinstance(facts, Mapping):
        decision = _stop("Expected a mapping of facts")
    elif profile.bad_fact(facts) == profile.WRITE_BUDGET:
        decision = _stop(f"Invalid {profile.WRITE_BUDGET}")
    else:
        budget = facts.get(profile.WRITE_BUDGET)
        snap = snapshot(samples, chain, tiers, protect, facts)
        if not snap["usable"]:
            decision = _stop(snap["why"], "not enough evidence")
        elif budget is not None and not profile.real(budget * TB):
            decision = _stop(f"Invalid {profile.WRITE_BUDGET}")
        else:
            decision, items = _decide(
                snap, controls, None if budget is None else budget * TB, most, top_k
            )
    values = decision["settings"]
    tables = {}
    for pool, changes in writes.by_pool(values).items():
        table = writes.table_write(snap["state"], pool, changes, policy, snap["chain"])
        if table is not None:
            tables[pool] = table
    ignored = unknown_controls(controls)
    text = decision["text"] + decision["gaps"]
    if ignored:
        text.append(f"Ignored controls {', '.join(ignored)}")
    return {
        "values": values,
        "tables": tables,
        "items": items,
        "text": text,
        "why": {
            "decision": decision,
            "revision": {"store": snap.get("revision")},
            "status": {"store": snap.get("why")},
            "ignored_controls": ignored,
        },
    }
