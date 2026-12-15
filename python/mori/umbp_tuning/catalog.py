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
"""What can be tuned on a UMBP store and what to watch while doing it, as plain data.

catalog(facts) describes one store: the metrics to read (and where each comes from), one knob per
rule field of every class and per watermark, shapes that move a whole table with two numbers, the
limits the store brings with it, a check that a set of values can be written, and the rule
proposals of proposals.py bound to this store.

Nothing here talks to a store or to a controller. A controller maps these records onto its own
types; `facts` come from state.facts() plus what only the deployment knows.

Every callable takes `v`, the values of one window of time by metric name (rates per second, last
values, ratios), and where it says so `p`, the values in force by knob name."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from . import proposals as _proposals
from .rules import (
    IDLE_BUCKETS,
    MARK_MAX,
    MARK_STEP,
    PROMOTE,
    RETAIN,
    RULE,
    W_MAX,
    W_MIN,
    structural,
)

STATE, PAGE = (
    "umbp_state",
    "umbp",
)  # the two sources: the rules state, the Prometheus page
SSD_WRITE = "umbp.ssd_write_bytes_per_s"
HIT_SHARE = (
    "umbp_hit_share"  # of the engine's cache hits, the share this store supplied
)
# The hit share under which no knob is said to act: a store that supplies next to none of the hits
# cannot move the service by its rules. A deployment sets its own with the fact "umbp.acts_from"
# (0: the rules are worth changing whatever the share, as under an SSD write budget).
ACTS_FROM = 0.05
RADIUS = 0.1  # the effect size booked for a full watermark step
# The tolerance of "no refused put": the share of a class's puts that may be refused, the refused
# puts under which nothing is told, and the checks in a row the test must be over.
REFUSED = {"share": 0.02, "least": 50, "repeat": 2}


def series(name: str, **labels) -> str:
    """Key of a Prometheus series: the labels that tell it apart, in alphabetical order; every
    label that is not written is summed over."""
    if not labels:
        return name
    return name + "{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}"


@dataclass(frozen=True)
class Metric:
    name: str
    role: str  # "z": moved by the knobs, "d": given from outside (a capacity, a fault)
    how: str  # two reads -> one window value: rate | last | ratio | fn
    source: str  # STATE, PAGE, or "" for a derived metric
    raw: str = ""  # the series inside the source
    unit: str = ""
    den: str = ""  # how == "ratio": the denominator series (raw is the numerator)
    needs: tuple = ()  # how == "fn": the window values it reads
    fn: Callable | None = (
        None  # how == "fn": values -> value, or None when it cannot tell
    )
    detect: str = ""  # "step": any change of it is an event
    better: str = ""  # "low" | "high" where a direction is fixed


@dataclass(frozen=True)
class Knob:
    name: str  # umbp.<pool>.<tag>.<field>, umbp.watermarks.<tier>.<high|low>, umbp.<pool>.shape.<axis>
    group: str  # one write: umbp.<pool> (a table, replaced whole) or umbp.watermarks
    kind: str  # float | bool | cat | ladder
    baseline: object
    active: (
        Callable  # (v, p) -> "" when changing it changes behaviour now, else the reason
    )
    effect: Callable  # (a, b, v) -> the share of the bytes put that a -> b touches; None: cannot tell
    settle_s: Callable  # v -> seconds to the new steady state
    revert_s: Callable  # v -> seconds to get back after the old value is rewritten
    lo: float | None = None
    hi: float | None = None
    log: bool = False
    choices: tuple = ()
    confirm: tuple = ()  # metrics that must move when it changes
    doc: str = ""


@dataclass(frozen=True)
class Shape:
    """A few parameters that generate many per-class values."""

    name: str
    group: str
    params: tuple
    expand: Callable  # (shape values, current per-class values) -> the per-class values it sets


@dataclass(frozen=True)
class Limit:
    name: str
    metric: str
    kind: str  # "bound": the metric stays under `limit`; "budget": so does its mean
    limit: float = 0.0
    raises: Mapping[str, int] = field(
        default_factory=dict
    )  # budget: knob -> direction that raises the metric
    least: int = 0  # bound: events under which nothing is told
    repeat: int = 1  # bound: checks in a row it must be over


@dataclass(frozen=True)
class Catalog:
    metrics: tuple
    knobs: tuple
    shapes: tuple
    limits: tuple
    validate: Callable  # p -> why these values cannot be written, [] when they can
    # Pairs (a, b) of metrics on two sources that rise with the same events: a stored put is
    # written to the top tier, so the page's write bytes and a class's admitted bytes both
    # count it. They are for telling a source frozen under a fresh stamp: a source none of
    # whose counts moved over a span while some paired count on the other source rose. One
    # pair alone says nothing (the write bytes are of every class, and a class may get no put).
    same: tuple
    hints: Callable  # (v, seconds, p) -> rule proposals (proposals.py)


def catalog(
    facts: Mapping[str, object], hit_share: str = HIT_SHARE, radius: float = RADIUS
) -> Catalog:
    """The catalogue of one store. Facts it reads:

    umbp.pools            pool -> its class tags                             (state.facts)
    umbp.chain_pools      pools whose classes are always admitted and demoted (state.facts)
    umbp.tiers            the media, top first                               (state.facts)
    umbp.offload_trigger  tier -> on_evict | watermark                       (state.facts)
    umbp.watermarks       tier -> (high, low) before anybody tuned           (state.facts;
                          the policy file's, by state.facts(start=), on a store whose state
                          lists none: without it the top tier's eviction cannot be told)
    umbp.fault            the store reports SSD IO faults                    (state.facts)
    umbp.counts_refusals  the state counts refused puts                      (state.facts)
    umbp.counts_reads_by_tier  the state counts reads by the tier they came from (state.facts)
    umbp.rule_defaults    pool -> its table's default rule                   (state.facts)
    umbp.acts_from        the hit share under which no knob acts (ACTS_FROM)
    umbp.refused          fields of REFUSED this deployment sets
    umbp.ssd_write_budget_tb_per_day
    umbp.dense_protect    classes proposals.dense() never ranks
    umbp.dense_no_admit   proposals.dense() never proposes "not stored"
    umbp.dense_s          the shortest window proposals.dense() ranks on
    """
    pools = {p: tuple(tags) for p, tags in facts.get("umbp.pools", {}).items()}
    chain, tiers = set(facts.get("umbp.chain_pools", ())), tuple(
        facts.get("umbp.tiers", ())
    )
    trigger, marks = facts.get("umbp.offload_trigger", {}), facts.get(
        "umbp.watermarks", {}
    )
    top = tiers[0] if tiers else ""
    # whether the state counts refused puts (state.facts tells; taken as yes where it is not
    # said): without, there is neither the refused share of a class nor a limit on it
    counts_refusals = bool(facts.get("umbp.counts_refusals", True))
    # the same for reads by tier: without them no class is "never read below the top tier"
    counts_reads_by_tier = bool(facts.get("umbp.counts_reads_by_tier", True))
    fates = ("admitted", "declined", "refused")  # a put is one of the three
    written = {
        f"umbp.{p}.{t}": [f"umbp.{p}.{t}.{f}_bytes_per_s" for f in fates]
        for p, tags in pools.items()
        for t in tags
    }

    def m(name, role, how, src, raw="", **kw):
        return Metric(name=name, role=role, how=how, source=src, raw=raw, **kw)

    acts = facts.get("umbp.acts_from", ACTS_FROM)

    def hit(v) -> str:
        s = v.get(hit_share)
        if not acts:
            return ""
        if s is None:
            return "the UMBP hit share is unknown"
        return "" if s >= acts else f"UMBP supplies under {acts:.0%} of the cache hits"

    def share(v, c: str):
        """Class c's part of the bytes put to the store: stored, declined and refused, so that a
        class that is not admitted now has the share it would write."""
        # stored and declined have to be known; a store that does not count refused bytes has
        # none to add (they are the last of the three, and the smallest: there was no room)
        xs = {
            k: [v.get(n) for n in names[:-1]] + [v.get(names[-1]) or 0.0]
            for k, names in written.items()
        }
        whole = (
            None if any(None in x for x in xs.values()) else sum(map(sum, xs.values()))
        )
        return sum(xs[c]) / whole if whole else None

    def evicting(v, p) -> str:
        """weight orders eviction: the top tier must evict, and demote as it does."""
        fill = v.get(f"umbp.{top}.fill")
        if trigger.get(top) != "on_evict":
            return f"tier {top} demotes by {trigger.get(top)}, not on eviction"
        if fill is None:
            return f"the fill of tier {top} is unknown"
        # the pair in force where the store's can be set, else the one it started with (facts)
        low = p.get(f"umbp.watermarks.{top}.low")
        if low is None:
            low = (marks.get(top) or (None, None))[1]
        if low is None:
            return f"the eviction watermark of tier {top} is unknown"
        return "" if fill >= low else f"tier {top} is below its eviction watermark"

    def turn(tier):
        """One turnover of a tier: its capacity over the bytes written to it per second."""
        return lambda v: v.get(f"umbp.{tier}.turnover_s")

    def at_once(v):
        return 0.0

    def whole(v):
        """Every tier turned over once: what a rule kept out of the store is missed until it would
        have left the last tier, and writing the rule back brings no data back. An upper bound.
        """
        turns = [turn(t)(v) for t in tiers]
        return None if None in turns else sum(turns)

    # bytes that reached the SSD device: what a write budget is about
    metrics = [
        m(
            SSD_WRITE,
            "z",
            "rate",
            PAGE,
            unit="bytes/s",
            raw=series("mori_umbp_backend_medium_bytes_total", event="device_write"),
        )
    ]
    # the SSD's IO is failing (the run-time parameter fault.ssd, where the store has it): given
    # from outside, as a tier's capacity is; what acts through the lower tier does not act then
    if facts.get("umbp.fault"):
        metrics.append(
            m("umbp.ssd_fault", "d", "last", STATE, "fault.ssd", detect="step")
        )
        metrics += [
            m(
                f"umbp.SSD.{op}_failed_per_s",
                "z",
                "rate",
                PAGE,
                unit="1/s",
                raw=series(
                    "mori_umbp_backend_ops_total", tier="SSD", op=op, status="failed"
                ),
            )
            for op in ("commit", "resolve")
        ]

    def down(v) -> str:
        return "the SSD's IO is failing" if v.get("umbp.ssd_fault") else ""

    knobs = []
    for tier in tiers:
        cap, used, wr = (
            f"umbp.{tier}.{x}"
            for x in ("capacity_bytes", "used_bytes", "write_bytes_per_s")
        )
        metrics += [
            m(
                cap,
                "d",
                "last",
                PAGE,
                series("mori_umbp_client_capacity_total_bytes", tier=tier),
                unit="bytes",
                detect="step",
            ),
            m(
                used,
                "z",
                "last",
                PAGE,
                series("mori_umbp_client_capacity_used_bytes", tier=tier),
                unit="bytes",
            ),
            m(
                wr,
                "z",
                "rate",
                PAGE,
                series("mori_umbp_backend_bytes_total", op="commit", tier=tier),
                unit="bytes/s",
            ),
            m(
                f"umbp.{tier}.fill",
                "z",
                "fn",
                "",
                needs=(used, cap),
                unit="ratio",
                fn=lambda v, used=used, cap=cap: (
                    v[used] / v[cap] if v[cap] > 0 else None
                ),
            ),
            m(
                f"umbp.{tier}.turnover_s",
                "z",
                "fn",
                "",
                needs=(cap, wr),
                unit="s",
                fn=lambda v, cap=cap, wr=wr: v[cap] / v[wr] if v[wr] > 0 else None,
            ),
        ]

    def klass(pool: str, tag: str):
        c, r = f"umbp.{pool}.{tag}", f"{pool}.{tag}"

        def rate(name, fld, unit="1/s"):
            return m(f"{c}.{name}", "z", "rate", STATE, f"{r}.{fld}", unit=unit)

        ms = [
            *(rate(f"{f}_bytes_per_s", f"{f}_bytes", "bytes/s") for f in fates),
            rate("admitted_per_s", "admitted"),
            rate("declined_per_s", "declined"),
            *(
                rate(f"reuse_by_idle_per_s.{i}", f"reuse_by_idle.{i}")
                for i in range(IDLE_BUCKETS)
            ),
            rate("refused_per_s", "refused"),
            rate("demoted_bytes_per_s", "demoted_bytes", "bytes/s"),
            rate("demoted_per_s", "demoted"),
            rate("promoted_per_s", "promoted"),
            rate("lost_per_s", "lost"),
            # over every put, not the stored ones: a class whose puts all fail has stored none
            *(
                [
                    m(
                        f"{c}.refused_share",
                        "z",
                        "ratio",
                        STATE,
                        f"{r}.refused_demotable",
                        den=f"{r}.puts",
                        unit="ratio",
                        better="low",
                    )
                ]
                if counts_refusals
                else []
            ),
            m(
                f"{c}.residency_s",
                "z",
                "last",
                STATE,
                f"{r}.mean_residency_s",
                unit="s",
            ),
            *(
                m(
                    f"{c}.live_bytes.{t}",
                    "z",
                    "last",
                    STATE,
                    f"{r}.live.{t}.bytes",
                    unit="bytes",
                )
                for t in tiers
            ),
            *(
                m(f"{c}.reads_per_s.{t}", "z", "rate", STATE, f"{r}.reads_by_tier.{t}")
                for t in tiers
            ),
        ]

        # a flag or a category moves the whole class. So does retain_s: the keys that leave a tier
        # are its coldest, idle within a few percent of each other, so a step drops all or none
        def flip(a, b, v):
            return 0.0 if a == b else share(v, c)

        def scaled(a, b, v):
            # weight x rho: the class stays 1 / rho as long, so 1 - 1 / rho of its bytes go or stay
            s = share(v, c)
            return (
                0.0 if a == b else s if s is None else s * (1 - min(a, b) / max(a, b))
            )

        def stay(v) -> str:
            """retain_s cannot act on a class whose keys leave the store younger than its first
            step. The figure is the store's mean residency, from the put to the drop with the
            lower tiers in it, so this rules a class out and does not say that a step acts: its
            keys may leave the top tier younger than they leave the store."""
            res = v.get(f"{c}.residency_s")
            if res is None:
                return "the class's residency in the store is unknown"
            return (
                ""
                if RETAIN[0] < res
                else "no step is below the class's residency in the store"
            )

        def k(fld, kind, active, effect, confirm, settle, revert, doc, **kw):
            return Knob(
                name=f"{c}.{fld}",
                group=f"umbp.{pool}",
                kind=kind,
                baseline=RULE[fld],
                active=lambda v, p: hit(v) or active(v, p),
                effect=effect,
                settle_s=settle,
                revert_s=revert,
                confirm=tuple(f"{c}.{x}" for x in confirm),
                doc=doc,
                **kw,
            )

        lower = "" if len(tiers) > 1 else "there is no lower tier"

        def read_below(v, p):
            reads = [v.get(f"{c}.reads_per_s.{t}") for t in tiers[1:]]
            if tiers[1:] and all(x is None for x in reads):
                return "which tier the class is read from is unknown"
            if sum(x or 0.0 for x in reads) > 0:
                return down(v) or ""
            return "the class is not read from a lower tier"

        ks = [
            k(
                "weight",
                "float",
                evicting,
                scaled,
                (*(f"live_bytes.{t}" for t in tiers), "lost_per_s"),
                turn(top),
                turn(top),
                lo=W_MIN,
                hi=W_MAX,
                log=True,
                doc="eviction order in the top tier: a larger weight makes the class leave earlier",
            ),
            k(
                "retain_s",
                "ladder",
                lambda v, p: lower or down(v) or stay(v),
                flip,
                ("demoted_bytes_per_s",),
                whole,
                whole,
                choices=RETAIN,
                doc="a key idle for this many seconds is dropped instead of demoted when it leaves a tier; 0 never drops",
            ),
            k(
                "promote",
                "cat",
                read_below,
                flip,
                ("promoted_per_s", f"live_bytes.{top}"),
                at_once,
                at_once,
                choices=PROMOTE,
                doc="what a read from a lower tier does: follow the tier's rule, never promote, or promote on the first read",
            ),
        ]
        if pool not in chain:  # chain classes are always admitted and always demoted
            ks += [
                k(
                    "demote",
                    "bool",
                    lambda v, p: lower or down(v),
                    flip,
                    ("demoted_bytes_per_s", "refused_per_s"),
                    whole,
                    whole,
                    doc="false: the class no longer spills to the lower tier and its puts are refused when the top tier is full; "
                    "fewer SSD writes",
                ),
                k(
                    "admit",
                    "bool",
                    lambda v, p: "",
                    flip,
                    ("declined_per_s",),
                    at_once,
                    whole,
                    doc="false: puts of the class are declined, nothing of it is stored",
                ),
            ]
        return ms, ks

    for pool, tags in pools.items():
        for tag in tags:
            ms, ks = klass(pool, tag)
            metrics += ms
            knobs += ks

    def mark(tier: str, i: int, which: str) -> Knob:
        def effect(a, b, v):
            # a full step of MARK_STEP is booked as `radius`; a larger one is out of reach, and so
            # is raising the high watermark to where the puts of one eviction poll have no room
            t = v.get(f"umbp.{tier}.turnover_s")
            if which == "high" and b > a and t and b > 1 - max(0.01, 1 / t):
                return float("inf")
            return (
                abs(b - a) / MARK_STEP * radius
                if abs(b - a) <= MARK_STEP + 1e-9
                else float("inf")
            )

        def active(v, p):
            if hit(v):
                return hit(v)
            # a tier that demotes by its policy watermark is not adjustable through this pair
            return (
                ""
                if trigger.get(tier) == "on_evict"
                else f"tier {tier} demotes by its policy watermark"
            )

        return Knob(
            name=f"umbp.watermarks.{tier}.{which}",
            group="umbp.watermarks",
            kind="float",
            baseline=marks[tier][i],
            lo=(0.05, 0.01)[i],
            hi=(MARK_MAX, MARK_MAX - 0.01)[i],
            confirm=(f"umbp.{tier}.used_bytes",),
            active=active,
            effect=effect,
            settle_s=at_once,
            revert_s=turn(
                tier
            ),  # what a lower one evicted comes back as the load refills the tier
            doc=f"local eviction of {tier} starts at the high watermark and stops at the low one (shares of its capacity); "
            "lowering evicts at once and cannot be undone, raising takes effect as the tier fills",
        )

    # the last tier's pair is not a knob: lowering it loses data for good
    knobs += [
        mark(t, i, which)
        for t in tiers[:-1]
        if t in marks
        for i, which in enumerate(("high", "low"))
    ]

    def shape(pool: str, tags: Sequence[str]) -> Shape:
        """weight of a class <- its weight x 2^(band x its distance band + level x its grid level):
        two numbers move a whole table. They are increments on the table in force, so 0 and 0
        leave it as it is. The tag rule built in is tag = group x 100 + band x 10 + level.
        """
        g, axes = f"umbp.{pool}", ("band", "level")
        coord = {t: (int(t) % 100 // 10, int(t) % 10) for t in tags}

        def expand(s, cur):
            def power(t):
                return sum(
                    s.get(f"{g}.shape.{n}", 0.0) * x for n, x in zip(axes, coord[t])
                )

            return {
                f"{g}.{t}.weight": min(
                    W_MAX, max(W_MIN, cur[f"{g}.{t}.weight"] * 2.0 ** power(t))
                )
                for t in tags
                if f"{g}.{t}.weight" in cur
            }

        def effect(axis: int):
            def f(a, b, v):  # as a weight change of every class at once
                parts = [share(v, f"{g}.{t}") for t in tags]
                if None in parts:
                    return None
                return sum(
                    s * (1 - 2.0 ** -abs((b - a) * coord[t][axis]))
                    for s, t in zip(parts, tags)
                )

            return f

        return Shape(
            f"{g}.shape",
            g,
            expand=expand,
            params=tuple(
                Knob(
                    name=f"{g}.shape.{n}",
                    group=g,
                    kind="float",
                    baseline=0.0,
                    lo=-1.0,
                    hi=1.0,
                    active=lambda v, p: hit(v) or evicting(v, p),
                    effect=effect(i),
                    settle_s=turn(top),
                    revert_s=turn(top),
                    confirm=tuple(f"{g}.{t}.live_bytes.{top}" for t in tags),
                    doc=f"exponent of 2 applied to every class weight per unit of its {n}; 0 leaves the table as it is",
                )
                for i, n in enumerate(axes)
            ),
        )

    shapes = tuple(
        shape(p, tags)
        for p, tags in pools.items()
        if tags and all(t.isdigit() for t in tags)
    )

    def validate(p) -> list:
        return structural(p, pools, chain, tiers, marks)

    protect = frozenset(facts.get("umbp.dense_protect") or ())
    no_admit = bool(facts.get("umbp.dense_no_admit"))
    least_s = float(facts.get("umbp.dense_s") or _proposals.DENSE_S)

    rule_defaults = facts.get("umbp.rule_defaults") or {}

    def hints(v, seconds, p) -> list:
        return _proposals.proposals(
            v,
            seconds,
            p,
            pools,
            chain,
            tiers,
            validate,
            protect,
            no_admit,
            least_s,
            rule_defaults,
            counts_reads_by_tier,
        )

    # a refused put of a class that may demote means there was no room for it; past the tolerance
    tol = {**REFUSED, **(facts.get("umbp.refused") or {})}
    limits = [
        Limit(
            f"umbp_no_refused.{p}.{t}",
            f"umbp.{p}.{t}.refused_share",
            "bound",
            float(tol["share"]),
            least=int(tol["least"]),
            repeat=int(tol["repeat"]),
        )
        for p, tags in pools.items()
        for t in tags
        if counts_refusals  # else the limit's metric would never be there
    ]
    budget = facts.get("umbp.ssd_write_budget_tb_per_day")
    if budget:  # directions that write more to SSD; a lower watermark does too
        raises = {
            k.name: -1 if ".watermarks." in k.name else 1
            for k in knobs
            if k.name.rsplit(".", 1)[1] != "promote"
        }
        limits.append(
            Limit(
                "ssd_write_budget", SSD_WRITE, "budget", budget * 1e12 / 86400, raises
            )
        )
    # a put that is stored is written to the top tier: the page's bytes and each class's count the
    # same puts, which tells one of the two sources frozen under a fresh stamp
    same = (
        tuple(
            (f"umbp.{top}.write_bytes_per_s", f"umbp.{p}.{t}.admitted_bytes_per_s")
            for p, tags in pools.items()
            for t in tags
        )
        if top
        else ()
    )
    return Catalog(
        metrics=tuple(metrics),
        knobs=tuple(knobs),
        shapes=shapes,
        limits=tuple(limits),
        validate=validate,
        same=same,
        hints=hints,
    )
