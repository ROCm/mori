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
"""Unified policy selection on synthetic store profiles and explicit metric tables."""

import copy
import itertools
import math
import random

import pytest

from mori.umbp_tuning import autotune, optimize as O, writes
from test_umbp_autotune import EDGES, GB, KEY, idle

EVICT = 'mori_umbp_backend_ops_total{{tier="{}",node="umbp-server-1",op="evict",status="ok"}}'
TOOK = 'mori_umbp_client_local_evict_total{node="umbp-server-1",event="key"}'
BUDGET = "umbp.ssd_write_budget_tb_per_day"
SPENT = "umbp.ssd_write_spent_bytes"
LEFT = "umbp.ssd_write_left_s"
WRITE = 'mori_umbp_backend_medium_bytes_total{tier="SSD",node="umbp-server-1",event="device_write"}'
MB = 10**6
MOVES = (
    'mori_umbp_client_tier_move_write_bytes_total{medium="SSD",node="umbp-server-1"}'
)
FAILED = (
    'mori_umbp_client_tier_transitions_total{outcome="failed",node="umbp-server-1"}'
)


def churning(dram_gb, ssd_gb, late20=0, n0=1.0, seconds=1000.0, gone=0, room=0):
    """Model two samples of a store with 10 GB of DRAM and a 30 GB SSD.

    At 100 MB/s, 10 MB keys arrive in a 1:5:3:1 ratio across kv.0, state.1,
    state.20 and state.30. A constant occupancy lets us compute the mean stay.
    Per 1,000 seconds, late20 keys of state.20 are read from SSD, room keys
    are evicted under pressure and gone chain keys are needed again.
    """
    share = {("kv", 0): 0.1, ("state", 1): 0.5, ("state", 20): 0.3, ("state", 30): 0.1}
    reads = {("kv", 0): 500, ("state", 1): 400, ("state", 20): 0, ("state", 30): 10}
    stay = (dram_gb + ssd_gb) * GB / 1e8

    def at(t, n):
        pools = {}
        for (pool, tag), part in share.items():
            put = int(n * 1e11 * part / KEY)  # keys put so far
            live = {
                "DRAM": int(dram_gb * GB * part / KEY),
                "SSD": int(ssd_gb * GB * part / KEY),
            }
            held = sum(live.values())
            late = int(late20 * (n - n0)) if (pool, tag) == ("state", 20) else 0
            early = int(reads[(pool, tag)] * (n - n0))
            lost = int(gone * (n - n0)) if pool == "kv" else 0
            c = {
                "declared": put,
                "admitted": put,
                "admitted_bytes": put * KEY,
                "declined": 0,
                "declined_bytes": 0,
                "refused": 0,
                "refused_bytes": 0,
                # every key goes down once DRAM gives it up; all but the ones still there have
                "demoted": max(0, put - live["DRAM"]),
                "demoted_bytes": max(0, put - live["DRAM"]) * KEY,
                # left the store (deleted by its caller, or taken for want of room): all but
                # the ones held
                "dropped": max(0, put - held),
                "dropped_bytes": max(0, put - held) * KEY,
                "reuse_by_idle": [
                    a + b for a, b in zip(idle(s128=early), idle(s256=late))
                ],
                "reads_by_tier": {"DRAM": early, "SSD": late},
                "mean_residency_s": stay,
                "live": {
                    tier: {"keys": k, "bytes": k * KEY} for tier, k in live.items()
                },
                "lost": lost,
                "lost_by_idle": idle(s512=lost),
            }
            pools.setdefault(pool, {"table": {"version": 0}, "classes": {}})["classes"][
                str(tag)
            ] = c
        node = 'node="umbp-server-1"'
        every = [c for p_ in pools.values() for c in p_["classes"].values()]
        moved = sum(c["demoted"] for c in every)
        left = sum(c["dropped"] for c in every)
        forced = int(room * n)
        page = {
            f'mori_umbp_client_capacity_total_bytes{{tier="DRAM",{node}}}': 10 * GB,
            f'mori_umbp_client_capacity_used_bytes{{tier="DRAM",{node}}}': dram_gb * GB,
            f'mori_umbp_client_capacity_total_bytes{{tier="SSD",{node}}}': 30 * GB,
            f'mori_umbp_client_capacity_used_bytes{{tier="SSD",{node}}}': ssd_gb * GB,
            EVICT.format("DRAM"): moved,
            EVICT.format("DRAM").replace('status="ok"', 'status="miss"'): left - forced,
            EVICT.format("SSD"): left,
            TOOK: moved + forced,
        }
        return {
            "t": float(t),
            "state": {
                "idle_bucket_upper_s": EDGES.copy(),
                "started_unix_s": 1e6,
                "now_unix_s": 1e6 + n * 1000,
                "eviction_watermarks": {
                    "dram": {"tier": "DRAM", "high": 0.95, "low": 0.9},
                    "ssd": {"tier": "SSD", "high": 0.95, "low": 0.9},
                },
                "pools": pools,
            },
            "page": page,
        }

    return [at(0, n0), at(seconds, n0 + seconds / 1000)]


def coherent(samples):
    """Cross-check class, tier and eviction counters before injecting test variations."""
    for s in samples:
        classes = [
            c for p in s["state"]["pools"].values() for c in p["classes"].values()
        ]
        for tier in ("DRAM", "SSD"):
            used = s["page"][
                f'mori_umbp_client_capacity_used_bytes{{tier="{tier}",node="umbp-server-1"}}'
            ]
            held = sum(c["live"][tier]["bytes"] for c in classes)
            assert abs(held - used) <= 0.01 * used + 4 * KEY, (tier, held, used)
        for c in classes:
            assert (
                c["admitted"]
                == sum(x["keys"] for x in c["live"].values()) + c["dropped"]
            )
            assert c["admitted_bytes"] == c["admitted"] * KEY
            assert c["demoted"] <= c["admitted"]
            assert sum(c["reads_by_tier"].values()) == sum(c["reuse_by_idle"])
        moved = sum(c["demoted"] for c in classes)
        assert s["page"][EVICT.format("DRAM")] == moved
        forced = s["page"][TOOK] - moved
        assert (
            0
            <= forced
            <= s["page"][EVICT.format("SSD")]
            == sum(c["dropped"] for c in classes)
        )
        if forced == 0:
            assert all(c["lost"] == 0 for c in classes)
    return samples


def store(ssd_gb=15.0, late20=400, **kw):
    """Every demotion writes one key to the SSD, with no other writes or failed moves."""
    samples = coherent(churning(9.5, ssd_gb, late20=late20, **kw))
    for s in samples:
        classes = [
            c for p in s["state"]["pools"].values() for c in p["classes"].values()
        ]
        s["page"][WRITE] = s["page"][MOVES] = sum(c["demoted_bytes"] for c in classes)
        s["page"][FAILED] = 0
    return samples


def middle(samples, at=500.0):
    """The two samples with one more between them, halfway in its counts."""
    first, last = samples
    mid = copy.deepcopy(first)
    mid["t"] = at
    for k, v in last["page"].items():
        mid["page"][k] = (first["page"].get(k, 0) + v) / 2
    for pool, entry in mid["state"]["pools"].items():
        for tag, c in entry["classes"].items():
            end = last["state"]["pools"][pool]["classes"][tag]
            for f, v in c.items():
                if isinstance(v, (int, float)) and f != "mean_residency_s":
                    c[f] = (v + end[f]) // 2 if isinstance(v, int) else (v + end[f]) / 2
    mid["state"]["now_unix_s"] = (
        first["state"]["now_unix_s"] + last["state"]["now_unix_s"]
    ) / 2
    return [first, mid, last]


A, B = "umbp.state.20", "umbp.state.30"
P = ("umbp.state.1",)
NODE, DRIVE = ("node", "store"), ("device", "store")
TB = 1e12


def ref(**kw):
    """The reference profile reads 15.1 MB/s including 4 MB/s from A and 2 MB/s
    from B on the SSD. The chain class kv.0 and protected state.1 remain fixed.
    """
    samples = store(**kw)
    b = samples[-1]["state"]["pools"]["state"]["classes"]["30"]
    b["reuse_by_idle"][8] += 200
    b["reads_by_tier"]["SSD"] += 200
    return samples


def one(samples, tb=None, spent=0.0, **kw):
    facts = {SPENT: spent, **({BUDGET: tb} if tb is not None else {})}
    return O.tune(samples, protect=P, facts=facts, **kw)


def decision(got):
    return got["why"]["decision"]


def at_most(metric, scope, bound, unit):
    return {"metric": metric, "scope": scope, "at_most": bound, "unit": unit}


def writes_at(got):
    return next(
        c["chosen"]["estimate"]["value"]
        for c in decision(got)["limits"]
        if c["metric"] == "ssd_writes"
    )


# SSD write and fill limits
def test_u1_only_the_bound_moves_the_choice_through_the_four_tables():
    """Stopping A saves more writes for each byte of reads lost (30/4 vs 10/2),
    but stopping B alone preserves more reads while meeting the 8 TB limit.
    """
    for tb, values, tbs, reads in (
        (9.0, {}, 8.640, 15.1),
        (8.0, {f"{B}.demote": False}, 7.786, 13.1),
        (6.5, {f"{A}.demote": False}, 6.078, 11.1),
        (5.5, {f"{A}.demote": False, f"{B}.demote": False}, 5.224, 9.1),
    ):
        got = one(ref(), tb, controls=("demote",))
        d = decision(got)
        assert d["outcome"] == "chosen" and got["values"] == values, tb
        assert (
            writes_at(got) == pytest.approx(tbs * TB) and d["search"]["kind"] == "all"
        )
        assert d["score"] == {
            "now": pytest.approx(15.1),
            "chosen": pytest.approx(reads),
        }
    got = one(ref(), 5.0, controls=("demote",))
    assert decision(got)["outcome"] == "no policy fits" and got["values"] == {}
    assert got["tables"] == {} and got["items"] == []
    # With room on the SSD, the default tuner keeps the current policy.
    assert autotune.tune(ref(), protect=P)["values"] == {}


def test_u2_two_limits_at_once():
    for cap, values in (
        (0.40, {f"{A}.demote": False}),  # B alone leaves the SSD at 0.45
        (0.32, {f"{A}.demote": False, f"{B}.demote": False}),
        (0.25, None),
    ):
        got = one(
            ref(),
            controls=("demote",),
            limits=[
                at_most("ssd_writes", DRIVE, 8 * TB, O.BYTES),
                at_most("ssd_fill", NODE, cap, O.SHARE),
            ],
        )
        if values is None:
            assert decision(got)["outcome"] == "no policy fits"
        else:
            assert got["values"] == values, cap
    fills = {c["metric"]: c["chosen"]["estimate"] for c in decision(got)["limits"]}
    assert fills["ssd_fill"]["value"] == pytest.approx(
        0.5
    )  # nothing changed: as full as now


# Custom goals and limits
def recompute(clu):
    """A caller's metric: seconds of recomputation saved a second, 1 ms for a MB read of A and
    3 ms for one of B (synthetic numbers; the solver does not know the name)."""
    snap = clu["members"]["store"]
    cost = {A: 1e-9, B: 3e-9}  # seconds a byte

    def told(settings):
        kept = O.class_reads(snap, settings)
        return {O.CLUSTER: O.est(sum(cost.get(c, 0.0) * v for c, v in kept.items()))}

    return [
        {
            "name": "recompute_saved",
            "unit": "s/s",
            "horizon": "the profile's rate",
            "estimate": told,
        }
    ]


def transfer(clu):
    """A caller's metric: bytes a second read back from the SSD (a link's budget)."""
    snap = clu["members"]["store"]

    def told(settings):
        kept = O.class_reads(snap, settings)
        dram = {
            c: x["reads_by_tier"].get("DRAM", 0.0) for c, x in snap["classes"].items()
        }
        return {O.CLUSTER: O.est(sum(max(0.0, v - dram[c]) for c, v in kept.items()))}

    return [
        {
            "name": "transfer",
            "unit": O.BYTES_PER_S,
            "horizon": "the profile's rate",
            "estimate": told,
        }
    ]


def test_u3_a_new_goal_turns_the_decision_with_no_change_below():
    by_reads = one(ref(), 8.0, controls=("demote",))
    assert by_reads["values"] == {f"{B}.demote": False}  # keeps A
    by_time = one(
        ref(),
        8.0,
        controls=("demote",),
        more_metrics=recompute,
        objectives=[
            {
                "metric": "recompute_saved",
                "scope": O.CLUSTER,
                "more": True,
                "scale": 1e-3,
                "weight": 1.0,
            }
        ],
    )
    assert by_time["values"] == {f"{A}.demote": False}  # keeps B: 6.3 ms/s against 4.3
    d = decision(by_time)
    assert d["score"] == {"now": pytest.approx(10.3), "chosen": pytest.approx(6.3)}
    assert [m["metric"] for m in d["metrics"]] == ["recompute_saved"]


def test_u4_a_new_limit_turns_the_decision_with_no_change_below():
    assert one(ref(), 9.0, controls=("demote",))["values"] == {}
    for bound, values in (
        (5 * MB, {f"{B}.demote": False}),  # 6 MB/s now; B's 2 go, and B loses least
        (1.5 * MB, {f"{A}.demote": False, f"{B}.demote": False}),
    ):
        got = one(
            ref(),
            controls=("demote",),
            more_metrics=transfer,
            limits=[
                at_most("ssd_writes", DRIVE, 9 * TB, O.BYTES),
                at_most("transfer", O.CLUSTER, bound, O.BYTES_PER_S),
            ],
        )
        assert got["values"] == values, bound
    assert any(lim["metric"] == "transfer" for lim in decision(got)["limits"])


# Synthetic policy tables
def table(rows, unit="u"):
    """A metric from a table: settings' text -> {scope: estimate}."""
    return lambda name: {
        "name": name,
        "unit": unit,
        "horizon": "-",
        "estimate": lambda s: rows[O._text(s)],
    }


def act(name, *choices):
    return {"name": name, "choices": [dict(c) for c in choices]}


def test_u5_ties_and_the_order_of_inputs():
    acts = [act("a", {}, {"a.x": 1}, {"a.y": 1, "a.z": 1}), act("b", {}, {"b.x": 1})]
    keys = [
        O._text({**x, **y})
        for x in ({}, {"a.x": 1}, {"a.y": 1, "a.z": 1})
        for y in ({}, {"b.x": 1})
    ]

    def flat(value):
        return table({k: {"all": O.est(value)} for k in keys})("m")

    goal = [{"metric": "m", "scope": "all", "more": True, "scale": 1.0, "weight": 1.0}]
    # every policy scores the same: the one in force
    assert O.decide(acts, [flat(1.0)], goal)["settings"] == {}
    # the policy in force is out (a limit): fewer settings, then the text of the settings
    rows = {k: {"all": O.est(1.0), "cap": O.est(0.0 if k else 2.0)} for k in keys}
    got = O.decide(acts, [table(rows)("m")], goal, [at_most("m", "cap", 1.0, "u")])
    assert got["settings"] == {"a.x": 1}
    # the milder of two single changes that score the same
    two = [
        {
            "name": "a",
            "choices": [
                {"settings": {}, "size": 0},
                {"settings": {"a.x": 1}, "size": 3},
                {"settings": {"a.w": 1}, "size": 2},
            ],
        }
    ]
    rows = {
        "": {"all": O.est(0.0)},
        "a.x=1": {"all": O.est(1.0)},
        "a.w=1": {"all": O.est(1.0)},
    }
    assert O.decide(two, [table(rows)("m")], goal)["settings"] == {"a.w": 1}
    # any order of actions, choices, objectives and limits: the same answer, whole
    rng = random.Random(7)
    rows = {
        k: {
            "all": O.est(rng.choice([1.0, 2.0, 2.0, 3.0])),
            "cap": O.est(rng.choice([0.5, 1.5])),
        }
        for k in keys
    }
    goals = goal + [
        {"metric": "m", "scope": "cap", "more": False, "scale": 4.0, "weight": 1.0}
    ]
    limits = [
        at_most("m", "cap", 1.0, "u"),
        {"metric": "m", "scope": "all", "at_least": 1.5, "unit": "u"},
    ]
    first = O.decide(acts, [table(rows)("m")], goals, limits)
    for _ in range(20):
        shuffled = [
            dict(a, choices=rng.sample(a["choices"], len(a["choices"])))
            for a in rng.sample(acts, len(acts))
        ]
        again = O.decide(
            shuffled, [table(rows)("m")], rng.sample(goals, 2), rng.sample(limits, 2)
        )
        assert (again["outcome"], again["settings"], again["score"]) == (
            first["outcome"],
            first["settings"],
            first["score"],
        )


def test_u6_a_bound_in_another_unit_is_refused_not_compared():
    got = one(ref(), limits=[at_most("ssd_writes", DRIVE, 8.0, "TB")])
    assert decision(got)["outcome"] == "cannot be asked" and got["values"] == {}
    assert any("bytes" in t and "TB" in t for t in got["text"])
    # the bytes meant: 8 TB decimal fits B alone, 8 TiB (8.796e12) fits the table in force
    assert one(
        ref(),
        limits=[at_most("ssd_writes", DRIVE, 8 * TB, O.BYTES)],
        controls=("demote",),
    )["values"] == {f"{B}.demote": False}
    assert (
        one(
            ref(),
            limits=[at_most("ssd_writes", DRIVE, 8 * 2**40, O.BYTES)],
            controls=("demote",),
        )["values"]
        == {}
    )


def test_u7_missing_evidence_is_neither_met_nor_left_out():
    blind = [
        dict(s, page={k: v for k, v in s["page"].items() if k != WRITE}) for s in ref()
    ]
    got = one(blind, 8.0)
    d = decision(got)
    assert d["outcome"] == "not enough evidence" and got["values"] == {}
    assert d["limits"][0]["now"]["verdict"] == "unresolved"
    assert any("ssd_writes" in g and "device_write" in g for g in d["gaps"])
    # a goal that is not there is not dropped
    got = one(
        ref(),
        objectives=[
            {
                "metric": "latency",
                "scope": O.CLUSTER,
                "more": False,
                "scale": 1.0,
                "weight": 1.0,
            }
        ],
    )
    assert decision(got)["outcome"] == "cannot be asked"

    # a goal whose value is not known for the policy in force
    def unknown(clu):
        def told(settings):
            return {O.CLUSTER: O.est(None, why="nobody measures x")}

        return [{"name": "x", "unit": "u", "horizon": "-", "estimate": told}]

    got = one(
        ref(),
        more_metrics=unknown,
        objectives=[
            {
                "metric": "x",
                "scope": O.CLUSTER,
                "more": True,
                "scale": 1.0,
                "weight": 1.0,
            }
        ],
    )
    assert decision(got)["outcome"] == "not enough evidence"
    assert any("nobody measures x" in g for g in decision(got)["gaps"])
    # a limit asked at a scope the metric does not tell
    got = one(
        ref(), limits=[at_most("ssd_writes", ("device", "another"), 8 * TB, O.BYTES)]
    )
    assert decision(got)["outcome"] == "not enough evidence"


def test_u8_what_may_not_be_touched_offers_no_choice():
    snap = O.snapshot(ref(), protect=P, facts={SPENT: 0.0})
    acts = {a["name"]: a for a in O.actions(snap)}
    assert [c["settings"] for c in acts["umbp.kv.0"]["choices"]] == [{}]
    assert [c["settings"] for c in acts["umbp.state.1"]["choices"]] == [{}]
    assert acts["umbp.kv.0"]["fixed"] and acts["umbp.state.1"]["fixed"] == "protected"
    assert {f"{A}.demote": False} in [c["settings"] for c in acts[A]["choices"]]
    assert all(c["settings"].get(f"{A}.retain_s", 0) < 245 for c in acts[A]["choices"])
    # a class whose keys have not been there for one stay yet: its late reads are not shown
    young = ref()
    for s in young:
        c = s["state"]["pools"]["state"]["classes"]["30"]
        shift = young[0]["state"]["pools"]["state"]["classes"]["30"]["declared"] - 100
        for f in ("declared", "admitted", "demoted", "dropped"):
            c[f] -= shift
    acts = {a["name"]: a for a in O.actions(O.snapshot(young, protect=P))}
    assert [c["settings"] for c in acts[B]["choices"]] == [{}]
    assert acts[B]["fixed"] == acts[B]["withheld"] == O.YOUNG
    # what is withheld for want of evidence might have fitted: "no policy fits" is not said
    got = one(young, 5.5, controls=("demote",))
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    assert any(B in g and "no choice is offered" in g for g in decision(got)["gaps"])
    # where a policy fits without it, it is chosen, and the gap is still told
    got = one(young, 6.5, controls=("demote",))
    assert got["values"] == {f"{A}.demote": False}
    assert any(B in g and "no choice is offered" in g for g in decision(got)["gaps"])
    # one tier: nothing below to keep a class off; a top tier that keeps its own order: no weight
    assert all(
        "weight" not in k
        for a in O.actions(O.snapshot(ref(), protect=P, weights=False))
        for c in a["choices"]
        for k in c["settings"]
    )
    # samples that cannot be read: no action, and nothing chosen
    back = ref()
    back[-1]["t"] = back[0]["t"]
    assert O.actions(O.snapshot(back, protect=P)) == []
    assert decision(one(back, 8.0))["outcome"] == "not enough evidence"


# Reference solver for exhaustive search
def oracle(acts, metrics, goals, limits):
    """The rule of decide(), written again and plainly: every policy, every limit on its
    conservative end, the best score, ties by the policy in force, fewer settings, the milder
    choices, the settings' text."""
    known = {m["name"]: m for m in metrics}
    acts = sorted(acts, key=lambda a: a["name"])
    best, fits_any, open_any = None, False, False
    for picks in itertools.product(*(a["choices"] for a in acts)):
        settings = {k: v for c in picks for k, v in c["settings"].items()}
        ok, refuted, unsure = True, False, False
        for lim in limits:
            e = known[lim["metric"]]["estimate"](settings).get(lim["scope"])
            if e is None or e["value"] is None:
                ok, unsure = False, True
            elif "at_most" in lim:
                if e["high"] > lim["at_most"]:
                    ok = False
                    refuted |= e["low"] > lim["at_most"]
                    unsure |= e["low"] <= lim["at_most"]
            elif e["low"] < lim["at_least"]:
                ok = False
                refuted |= e["high"] < lim["at_least"]
                unsure |= e["high"] >= lim["at_least"]
        # one limit proven broken refutes the policy, whatever the others leave open
        open_any |= unsure and not refuted
        score = 0.0
        for g in goals:
            e = known[g["metric"]]["estimate"](settings).get(g["scope"])
            if e is None or e["value"] is None:
                score = None
                break
            score += g["weight"] * (1 if g["more"] else -1) * e["value"] / g["scale"]
        if not settings and score is None:
            return "not enough evidence", {}
        if ok and score is None:
            open_any = True
        if ok and score is not None:
            fits_any = True
            key = (
                -float(f"{score:.12g}"),
                bool(settings),
                len(settings),
                sum(c["size"] for c in picks),
                O._text(settings),
            )
            if best is None or key < best[0]:
                best = (key, settings)
    if fits_any:
        return "chosen", best[1]
    return ("not enough evidence" if open_any else "no policy fits"), {}


def instance(rng):
    """A tiny instance with metric tables that do not add up over the actions (interactions),
    limits at two scopes, unknown estimates and estimates with two ends."""
    acts = []
    for i in range(rng.randint(1, 4)):
        choices = [{"settings": {}, "size": 0}]
        for j in range(rng.randint(1, 3)):
            choices.append(
                {
                    "settings": {f"c{i}.f{j}": rng.choice([False, 16, 64])},
                    "size": rng.randint(1, 3),
                }
            )
        acts.append({"name": f"c{i}", "choices": choices})
    rows = {}
    for picks in itertools.product(*(a["choices"] for a in acts)):
        key = O._text({k: v for c in picks for k, v in c["settings"].items()})
        rows[key] = {}
        for m in ("gain", "use", "wear"):
            rows[key][m] = {}
            for scope in ("n1", "n2"):
                v = rng.choice([1.0, 2.0, 3.0, 5.0, 8.0])
                e = O.est(v, v - rng.choice([0, 0, 1]), v + rng.choice([0, 0, 2]))
                if m != "gain" and rng.random() < 0.08:
                    e = O.est(None, why="not measured")
                rows[key][m][scope] = e
    metrics = [
        {
            "name": m,
            "unit": "u",
            "horizon": "-",
            "estimate": (lambda s, m=m: rows[O._text(s)][m]),
        }
        for m in ("gain", "use", "wear")
    ]
    goals = [
        {"metric": "gain", "scope": "n1", "more": True, "scale": 1.0, "weight": 1.0},
        {
            "metric": "use",
            "scope": "n2",
            "more": False,
            "scale": 4.0,
            "weight": rng.choice([0.0, 1.0]),
        },
    ]
    limits = [
        at_most("wear", s, rng.choice([2.0, 4.0, 6.0, 9.0]), "u")
        for s in rng.sample(["n1", "n2"], rng.randint(0, 2))
    ]
    if rng.random() < 0.3:
        limits.append(
            {
                "metric": "use",
                "scope": "n1",
                "at_least": rng.choice([1.0, 3.0]),
                "unit": "u",
            }
        )
    if rng.random() < 0.1:  # the objective not known for the policy in force
        rows[""]["use"]["n2"] = O.est(None, why="not measured")
    return acts, metrics, goals, limits


def test_u9_every_tiny_instance_is_decided_as_an_exhaustive_search_decides_it():
    rng = random.Random(20261217)
    seen = {}
    for _ in range(600):
        acts, metrics, goals, limits = instance(rng)
        got = O.decide(acts, metrics, goals, limits)
        want = oracle(acts, metrics, goals, limits)
        assert (got["outcome"], got["settings"]) == want
        assert (
            got["search"]["kind"] == "all"
            and got["search"]["tried"] == got["search"]["of"]
        )
        seen[got["outcome"]] = seen.get(got["outcome"], 0) + 1
    assert set(seen) == {"chosen", "no policy fits", "not enough evidence"}, seen


def test_u9_a_search_that_ends_is_not_a_proof_that_nothing_fits():
    """Twelve actions of three choices: 531,441 policies, every one over the limit. Judged one
    by one that is "no policy fits"; a bounded search that found none says only that."""
    acts = [
        act(f"c{i:02d}", {}, {f"c{i:02d}.a": 1}, {f"c{i:02d}.b": 1}) for i in range(12)
    ]
    metrics = [
        {
            "name": "gain",
            "unit": "u",
            "horizon": "-",
            "estimate": lambda s: {"all": O.est(float(len(s)))},
        },
        {
            "name": "wear",
            "unit": "u",
            "horizon": "-",
            "estimate": lambda s: {"all": O.est(9.0)},
        },
    ]
    goals = [
        {"metric": "gain", "scope": "all", "more": True, "scale": 1.0, "weight": 1.0}
    ]
    got = O.decide(acts, metrics, goals, [at_most("wear", "all", 1.0, "u")], most=500)
    assert got["outcome"] == "search ended" and got["settings"] == {}
    assert got["search"]["kind"] == "bounded" and got["search"]["tried"] < 600
    assert "others may" in got["text"][0]
    small = O.decide(acts[:3], metrics, goals, [at_most("wear", "all", 1.0, "u")])
    assert small["outcome"] == "no policy fits" and small["search"] == {
        "kind": "all",
        "tried": 27,
        "of": 27,
    }


def test_u9_a_bounded_search_says_it_is_one_and_claims_no_best():
    rng = random.Random(3)
    worse = found = 0
    for _ in range(300):
        acts, metrics, goals, limits = instance(rng)
        whole = math.prod(len(a["choices"]) for a in acts)
        if whole < 8:
            continue
        got = O.decide(acts, metrics, goals, limits, most=6)
        assert got["search"]["kind"] == "bounded" and got["search"]["tried"] < whole
        assert (
            "not known to be the best" in got["text"][0] or got["outcome"] != "chosen"
        )
        assert got["outcome"] != "no policy fits"  # it has not tried them all
        want = oracle(acts, metrics, goals, limits)
        if got["outcome"] == "chosen":
            found += 1
            assert want[0] == "chosen"  # what it returns does fit
            worse += got["settings"] != want[1]
    assert found > 50 and worse > 0  # it does miss the best at times: hence the label


# Policy selection across store profiles
def brute(samples, facts, limits=None):
    """decide()'s answer for a store by the oracle above, on the same estimates."""
    snap = O.snapshot(samples, protect=P, facts=facts)
    clu = O.cluster({"store": snap})
    goals = [
        {
            "metric": "reads",
            "scope": O.CLUSTER,
            "more": True,
            "scale": 1e6,
            "weight": 1.0,
        }
    ]
    if limits is None:
        limits = [at_most("ssd_writes", DRIVE, facts[BUDGET] * TB, O.BYTES)]
    acts = [{"name": a["name"], "choices": a["choices"]} for a in O.actions(snap)]
    return oracle(acts, O.metrics(clu), goals, limits)


GRID = {
    "spare": {},
    "slightly constrained": {"ssd_gb": 26.5},
    "full": {"ssd_gb": 28.0, "gone": 300, "room": 4000},
}


def test_u10_one_workload_three_tiers_three_budgets():
    want = {
        ("spare", "slack"): {},
        ("spare", "binding"): {f"{B}.demote": False},
        ("slightly constrained", "slack"): {},
        ("slightly constrained", "binding"): {f"{B}.demote": False},
        # a full SSD: holding A and B to 256 s idle loses none of their reads and brings chain
        # keys back; with the allowance binding B is no longer admitted and A held to 256 s
        ("full", "slack"): {f"{A}.retain_s": 256, f"{B}.retain_s": 256},
        ("full", "binding"): {f"{B}.admit": False, f"{A}.retain_s": 256},
    }
    for tier, kw in GRID.items():
        for budget, (tb, spent) in {
            "slack": (9.0, 0.0),
            "binding": (8.0, 0.0),
            "exhausted": (8.0, 9.0 * TB),
        }.items():
            got = one(ref(**kw), tb, spent)
            d = decision(got)
            assert (d["outcome"], got["values"]) == brute(
                ref(**kw), {BUDGET: tb, SPENT: spent}
            ), (tier, budget)
            if budget == "exhausted":
                assert d["outcome"] == "no policy fits" and got["values"] == {}, tier
                assert d["nearest"][
                    "settings"
                ]  # what comes nearest is told, not chosen
            else:
                assert (
                    d["outcome"] == "chosen" and got["values"] == want[(tier, budget)]
                ), (tier, budget)
    full = one(ref(**GRID["full"]), 9.0)
    r = decision(full)["metrics"][0]["chosen"]
    assert r["value"] == pytest.approx(16.47 * MB, rel=1e-3)
    assert (r["low"], r["high"]) == (pytest.approx(15.1 * MB), pytest.approx(18.1 * MB))
    bound = one(ref(**GRID["full"]), 8.0)
    assert decision(bound)["score"]["chosen"] == pytest.approx(15.135, rel=1e-3)
    assert writes_at(bound) == pytest.approx(7.786 * TB)
    assert any(
        "not estimated" in g for g in decision(bound)["gaps"]
    )  # what admit off does to others


def test_u11_a_full_store_with_a_class_never_read():
    samples = store(ssd_gb=28.0, late20=0, gone=300, room=4000)
    got = O.tune(samples, protect=P)
    assert got["values"] == {f"{A}.admit": False}
    assert decision(got)["score"] == {
        "now": pytest.approx(9.1),
        "chosen": pytest.approx(12.1),
    }
    assert (decision(got)["outcome"], got["values"]) == brute(samples, {}, limits=[])
    # Compare the default tuner's advice for the same full store.
    old = autotune.tune(samples, protect=P)
    assert old["values"] == {f"{A}.admit": False, f"{B}.retain_s": 128}


def test_u12_a_profile_to_a_table_that_can_be_written():
    samples = ref(**GRID["full"])
    got = one(samples, 8.0)
    assert set(got) == {"values", "tables", "why", "text", "items"}
    st = samples[-1]["state"]
    assert got["tables"] == {
        "state": writes.table_write(st, "state", got["values"], O.POLICY, ("kv",))
    }
    rules_ = got["tables"]["state"]["rules"]
    assert rules_["30"]["admit"] is False and rules_["20"]["retain_s"] == 256
    # the two changes fit the allowance only together... or each alone: said either way
    groups = decision(got)["together"]
    assert sorted(c for g in groups for c in g) == [A, B]
    assert [i["classes"] for i in got["items"]] == groups
    assert got["why"]["revision"] == {"store": 0}
    # The default tuner remains independent of the optimizer.
    assert "decision" not in autotune.tune(samples, protect=P)["why"]


# Cluster policies
X, Y = {"rule.x": 1}, {"rule.y": 1}
SSD1, SSD2 = ("device", "ssd1"), ("device", "ssd2")


def shared(wear, gain=None):
    """One shared action with two choices, and metric tables: `wear` settings' text -> what
    the metric tells ({scope: TB}); X is worth more than Y, and both more than nothing.
    """
    gain = gain or {"": 1.0, "rule.x=1": 3.0, "rule.y=1": 2.0}
    acts = [act("rule", {}, X, Y)]
    metrics = [
        {
            "name": "gain",
            "unit": "u",
            "horizon": "-",
            "estimate": lambda s: {O.CLUSTER: O.est(gain[O._text(s)])},
        },
        {
            "name": "wear",
            "unit": "TB",
            "horizon": "day",
            "estimate": lambda s: wear[O._text(s)],
        },
    ]
    goals = [
        {
            "metric": "gain",
            "scope": O.CLUSTER,
            "more": True,
            "scale": 1.0,
            "weight": 1.0,
        }
    ]
    return acts, metrics, goals


def caps(*scopes):
    return [at_most("wear", s, 1.0, "TB") for s in scopes] + [
        at_most("wear", O.CLUSTER, 2.0, "TB")
    ]


def test_c1_a_hot_ssd_under_aggregate_headroom():
    for first, second in ((SSD1, SSD2), (SSD2, SSD1)):  # either node order
        wear = {
            "": {first: O.est(2.0), second: O.est(2.0), O.CLUSTER: O.est(4.0)},
            "rule.x=1": {first: O.est(1.4), second: O.est(0.4), O.CLUSTER: O.est(1.8)},
            "rule.y=1": {first: O.est(0.9), second: O.est(0.9), O.CLUSTER: O.est(1.8)},
        }
        acts, metrics, goals = shared(wear)
        got = O.decide(acts, metrics, goals, caps(SSD1, SSD2))
        assert got["outcome"] == "chosen" and got["settings"] == Y
        # the better score is kept out at one drive, and that drive is named
        assert [(c["scope"], c["verdict"]) for c in got["limiting"]] == [
            (first, "over")
        ]
        # with the total alone asked, the hot drive goes unseen: X
        assert O.decide(acts, metrics, goals, caps())["settings"] == X


def test_c2_c3_a_total_or_a_node_that_cannot_be_trusted_certifies_no_drive():
    total_only = {k: {O.CLUSTER: O.est(1.8)} for k in ("", "rule.x=1", "rule.y=1")}
    acts, metrics, goals = shared(total_only)
    got = O.decide(acts, metrics, goals, caps(SSD1, SSD2))
    assert got["outcome"] == "not enough evidence" and got["settings"] == {}
    assert {
        c["chosen"]["verdict"] for c in got["limits"] if c["scope"] != O.CLUSTER
    } == {"unresolved"}
    assert (
        next(c for c in got["limits"] if c["scope"] == O.CLUSTER)["chosen"]["verdict"]
        == "within"
    )
    for why in (
        "ssd2: its profile ends 900 s before the cluster's",
        "ssd2: no profile from it",
        "ssd2: it is at rule revision 3, the cluster's policy is revision 4",
    ):
        wear = {
            k: {
                SSD1: O.est(0.9),
                SSD2: O.est(None, why=why),
                O.CLUSTER: O.est(None, why=why),
            }
            for k in ("", "rule.x=1", "rule.y=1")
        }
        acts, metrics, goals = shared(wear)
        got = O.decide(acts, metrics, goals, caps(SSD1, SSD2))
        assert got["outcome"] == "not enough evidence" and got["settings"] == {}
        verdicts = {c["scope"]: c["chosen"] for c in got["limits"]}
        assert verdicts[SSD1]["verdict"] == "within"
        assert (
            verdicts[SSD2]["verdict"] == "unresolved" and verdicts[SSD2]["why"] == why
        )
        assert all(
            c["verdict"] != "over" for c in verdicts.values()
        )  # not a proven violation


def two_nodes(hot=1.0, **shape):
    """store() twice as two nodes; `hot`: how many times node n1's device and moves write."""
    members = {}
    for n in ("n1", "n2"):
        samples = ref()
        if n == "n1" and hot != 1.0:
            for s in samples:
                for pool in s["state"]["pools"].values():
                    for c in pool["classes"].values():
                        c["demoted_bytes"] = int(c["demoted_bytes"] * hot)
                for k in (WRITE, MOVES):
                    s["page"][k] = s["page"][k] * hot
        members[n] = O.snapshot(
            samples,
            protect=P,
            facts={SPENT: 0.0},
            name=n,
            device=shape.get("device", {}).get(n),
        )
    return members


def per_drive(clu_devices, tb):
    return [at_most("ssd_writes", ("device", d), tb * TB, O.BYTES) for d in clu_devices]


def test_c4_two_stores_on_one_drive_spend_its_allowance_once():
    members = two_nodes(device={"n1": "d", "n2": "d"})
    devices = {
        "d": {
            "stores": ["n1", "n2"],
            "other_bytes_per_s": 0.0,
            "other_spent_bytes": 0.3 * TB,
        }
    }
    clu = O.cluster(members, devices=devices)
    told = next(m for m in O.metrics(clu) if m["name"] == "ssd_writes")["estimate"]({})
    # 8.64 TB a store and the others' 0.3, on the one drive they share
    assert set(told) == {("device", "d"), O.CLUSTER}
    assert told[("device", "d")]["value"] == pytest.approx((2 * 8.64 + 0.3) * TB)
    assert told[O.CLUSTER]["value"] == told[("device", "d")]["value"]
    got = O.tune_cluster(
        members, limits=per_drive(["d"], 17.0), controls=("demote",), devices=devices
    )
    # 17.58 TB as it is: over; B off on both stores: 15.87
    assert got["values"] == {f"{B}.demote": False}
    assert writes_at(got) == pytest.approx((2 * 7.786 + 0.3) * TB)
    # each store asked for itself against the same 17 TB would have read as within, twice
    alone = O.tune_cluster(
        {"n1": members["n1"]}, limits=per_drive(["d"], 17.0), controls=("demote",)
    )
    assert alone["values"] == {}
    # the drive's other writers told by half: not known
    half = O.cluster(
        members, devices={"d": {"stores": ["n1", "n2"], "other_bytes_per_s": 1.0}}
    )
    told = next(m for m in O.metrics(half) if m["name"] == "ssd_writes")["estimate"]({})
    assert told[("device", "d")]["value"] is None


def test_c5_c6_one_node_is_the_same_call_and_a_shared_rule_is_one_choice():
    single = one(ref(), 8.0)
    snap = O.snapshot(ref(), protect=P, facts={SPENT: 0.0}, name="n1")
    as_cluster = O.tune_cluster({"n1": snap}, limits=per_drive(["n1"], 8.0))
    assert as_cluster["values"] == single["values"] == {f"{B}.demote": False}
    a, b = decision(single), decision(as_cluster)
    assert a["score"] == b["score"] and a["search"] == b["search"]
    assert [m["chosen"] for m in a["metrics"]] == [m["chosen"] for m in b["metrics"]]
    # two nodes, one rule: one entry per action, a table for each member, of the same values
    members = two_nodes()
    got = O.tune_cluster(
        members, limits=per_drive(["n1", "n2"], 8.0), controls=("demote",)
    )
    assert got["values"] == {f"{B}.demote": False} and decision(got)["choices"] == {
        B: {f"{B}.demote": False}
    }
    assert (
        set(got["tables"]) == {"n1", "n2"}
        and got["tables"]["n1"] == got["tables"]["n2"]
    )
    # the order the members are given in changes nothing
    again = O.tune_cluster(
        dict(reversed(list(members.items()))),
        limits=per_drive(["n2", "n1"], 8.0),
        controls=("demote",),
    )
    assert (
        again["values"] == got["values"]
        and decision(again)["score"] == decision(got)["score"]
    )


def test_c7_the_real_estimates_on_two_nodes_the_hot_one_decides():
    """n1's drive takes three times what n2's does. One rule for both: what n2 alone would
    choose does not fit n1's drive, and the total has room."""
    members = two_nodes(hot=3.0)
    told = next(m for m in O.metrics(O.cluster(members)) if m["name"] == "ssd_writes")[
        "estimate"
    ]({})
    assert told[("device", "n1")]["value"] == pytest.approx(3 * 8.64 * TB)
    assert told[("device", "n2")]["value"] == pytest.approx(8.64 * TB)
    limits = (
        per_drive(["n1"], 21.0)
        + per_drive(["n2"], 9.0)
        + [at_most("ssd_writes", O.CLUSTER, 40 * TB, O.BYTES)]
    )
    got = O.tune_cluster(members, limits=limits, controls=("demote",))
    # n1 needs 4.92 TB less: B's 30 MB/s there (2.56 TB) is not enough, A's 90 MB/s is
    assert got["values"] == {f"{A}.demote": False}
    assert [c["scope"] for c in decision(got)["limiting"]] == [("device", "n1")]
    # 8 TB for each drive, as the case was first written down: what n1 may not touch writes
    # 15.6 TB by itself, so no table fits, and the drive that says so is n1's
    got8 = O.tune_cluster(
        members, limits=per_drive(["n1", "n2"], 8.0), controls=("demote",)
    )
    assert decision(got8)["outcome"] == "no policy fits" and got8["values"] == {}
    over = [
        c["scope"]
        for c in decision(got8)["nearest"]["checks"]
        if c["verdict"] == "over"
    ]
    assert over == [("device", "n1")]
    # n2 by itself, with the same bound for its drive, changes nothing
    assert (
        O.tune_cluster(
            {"n2": members["n2"]}, limits=per_drive(["n2"], 9.0), controls=("demote",)
        )["values"]
        == {}
    )
    # a member that is stale, missing or at another revision: its drive is not certified
    last = members["n1"]["interval"][1]
    for shape, word in (
        ({"expected": ["n1", "n2", "n3"]}, "no profile"),
        ({"generation": 5}, "generation"),
        ({"at": last + 900.0, "stale_s": 60.0}, "before the cluster's"),
    ):
        got = O.tune_cluster(members, limits=limits, controls=("demote",), **shape)
        d = decision(got)
        assert d["outcome"] == "not enough evidence" and got["values"] == {}, word
        assert any(word in g for g in d["gaps"]), word
        assert all(
            c["chosen"]["verdict"] != "over" or c["scope"] == ("device", "n1")
            for c in d["limits"]
        )
    assert copy.deepcopy(members).keys() == members.keys()


# Operator limits and shared policies
def test_r1_the_operators_allowance_stays_a_limit_beside_the_callers():
    """A caller's limit was taken INSTEAD of the allowance of `facts`: with one ssd_fill limit
    the 8 TB allowance was not checked, and the table in force (8.640 TB) was chosen."""
    got = one(
        ref(), 8, controls=("demote",), limits=[at_most("ssd_fill", NODE, 0.8, O.SHARE)]
    )
    assert sorted(c["metric"] for c in decision(got)["limits"]) == [
        "ssd_fill",
        "ssd_writes",
    ]
    assert got["values"] == {f"{B}.demote": False} and writes_at(got) == pytest.approx(
        7.786 * TB
    )
    # the caller's own limit on the same metric is one more check, not a replacement
    got = one(
        ref(),
        8,
        controls=("demote",),
        limits=[at_most("ssd_writes", DRIVE, 6.5 * TB, O.BYTES)],
    )
    assert got["values"] == {f"{A}.demote": False} and len(decision(got)["limits"]) == 2

    # what would hide a limit is refused: two metrics of one name, a bound that is no number,
    # an allowance that cannot be
    def again(clu):
        return [m for m in O.metrics(clu) if m["name"] == "ssd_writes"]

    for kw in (
        {"more_metrics": again},
        {"limits": [at_most("ssd_fill", NODE, float("nan"), O.SHARE)]},
        {"limits": [at_most("ssd_fill", NODE, "0.8", O.SHARE)]},
    ):
        got = one(ref(), 8, controls=("demote",), **kw)
        assert decision(got)["outcome"] == "cannot be asked" and got["values"] == {}, kw
    got = O.tune(
        ref(), protect=P, facts={BUDGET: -1.0, SPENT: 0.0}, controls=("demote",)
    )
    assert decision(got)["outcome"] == "cannot be asked" and got["values"] == {}
    assert any("allowance" in t for t in got["text"])


def test_r2_a_saving_that_is_inferred_is_never_the_conservative_end():
    """retain_s 32 for a class never read was taken to stop its moves (the top tier's keys stay
    95 s on average) and 6.078 TB was promised. A key is tested on its own idle time when the
    tier gives it up; a mean stay does not bound that."""
    samples = store(late20=0)
    snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
    kept = O.ssd_writes(snap, {f"{A}.retain_s": 32})
    assert kept["value"] == pytest.approx(
        6.078 * TB
    )  # the estimate, if every key waits that long
    assert kept["high"] == pytest.approx(8.64 * TB)  # nothing of it is certain
    assert "inferred" in kept["note"]
    off = O.ssd_writes(snap, {f"{A}.demote": False})
    # Stopping demotion directly avoids the inferred idle-time saving.
    assert off["value"] == off["high"] == pytest.approx(6.078 * TB)
    assert "inferred" not in off.get("note", "")
    got = one(samples, 6.5)
    assert got["values"] == {f"{A}.demote": False}
    assert (decision(got)["outcome"], got["values"]) == brute(
        samples, {BUDGET: 6.5, SPENT: 0.0}
    )
    # in a tier with room the same holds for what a rule frees: the high end counts none of it
    full = O.fill(snap, {f"{A}.retain_s": 32}, "SSD")
    assert full["high"] == pytest.approx(0.5) and full["low"] < 0.5
    assert O.fill(snap, {f"{A}.demote": False}, "SSD")["high"] == pytest.approx(0.35)


def test_r3_a_drive_is_known_only_where_its_stores_are_told_whole_and_once():
    members = two_nodes(device={"n1": "d", "n2": "d"})

    def ask(devices, **shape):
        got = O.tune_cluster(
            members,
            limits=per_drive(["d"], 10.0),
            controls=("demote",),
            devices=devices,
            **shape,
        )
        return decision(got)["outcome"], decision(got)["limits"][0]["chosen"]

    outcome, check = ask({"d": {"stores": ["n1", "n2"]}})  # the control: 17.28 TB, over
    assert outcome == "no policy fits" and check["estimate"]["value"] == pytest.approx(
        17.28 * TB
    )
    for devices, word in (
        ({"d": {"stores": ["n1"]}}, "n2 writes to it and is not among its stores"),
        ({"d": {"stores": ["n1", "n1"]}}, "n1 is among the drives' stores 2 times"),
        (
            {"d": {"stores": ["n1", "n2"]}, "e": {"stores": ["n2"]}},
            "n2 is among the drives' stores 2 times",
        ),
        (
            {"d": {"stores": ["n1", "n2", "n9"]}},
            "n9 is among its stores and is no member",
        ),
    ):
        outcome, check = ask(devices)
        assert (
            outcome == "not enough evidence" and check["verdict"] == "unresolved"
        ), word
        assert word in check["why"], check["why"]
    # a member with a profile whose drive nobody names: it may write to any of them
    bare = two_nodes()
    got = O.tune_cluster(
        bare,
        limits=per_drive(["n1"], 10.0),
        controls=("demote",),
        devices={"n1": {"stores": ["n1"]}},
    )
    assert decision(got)["outcome"] == "not enough evidence"
    assert (
        "no drive has it among its stores"
        in decision(got)["limits"][0]["chosen"]["why"]
    )
    # the single store and the two stores on their own drives, as before
    assert one(ref(), 8, controls=("demote",))["values"] == {f"{B}.demote": False}
    got = O.tune_cluster(
        bare, limits=per_drive(["n1", "n2"], 8.0), controls=("demote",)
    )
    assert got["values"] == {f"{B}.demote": False}


def test_r4_a_rule_that_changed_and_changed_back_is_two_tables_in_one_window():
    def versions(samples, rule_in_the_middle):
        for s, v in zip(samples, (0, 1, 2)):
            s["state"]["pools"]["state"]["table"] = {"version": v}
        if rule_in_the_middle:
            samples[1]["state"]["pools"]["state"]["table"]["rules"] = {
                "20": {"demote": False}
            }
        return samples

    mixed = O.snapshot(versions(middle(ref()), True), protect=P)
    assert not mixed["usable"] and "changed within the profile" in mixed["why"]
    assert O.actions(mixed) == []
    # the same table written again twice: the versions move, what is in force does not
    again = O.snapshot(versions(middle(ref()), False), protect=P)
    assert again["usable"] and again["revision"] == 2


def test_r5_what_only_fits_together_is_one_group():
    """Three switches; the limit needs two of them on. All three are chosen (more is better),
    and any one alone on the policy in force breaks the limit."""
    acts = [act(n, {}, {f"{n}.on": 1}) for n in "abc"]
    on = {
        "name": "on",
        "unit": "u",
        "horizon": "-",
        "estimate": lambda s: {"all": O.est(float(len(s)))},
    }
    left = {
        "name": "left",
        "unit": "u",
        "horizon": "-",
        "estimate": lambda s: {"all": O.est(12.0 - len(s))},
    }
    goal = [{"metric": "on", "scope": "all", "more": True, "scale": 1.0, "weight": 1.0}]
    got = O.decide(acts, [on, left], goal, [at_most("left", "all", 10.0, "u")])
    assert got["settings"] == {"a.on": 1, "b.on": 1, "c.on": 1}
    assert got["together"] == [["a", "b", "c"]]
    # with no limit every part alone fits and scores more than the policy in force: three items
    assert O.decide(acts, [on, left], goal)["together"] == [["a"], ["b"], ["c"]]
    # a part that fits and scores LESS than the policy in force keeps the change together
    dip = {
        "name": "on",
        "unit": "u",
        "horizon": "-",
        "estimate": lambda s: {"all": O.est({0: 1.0, 1: 0.0, 2: 5.0}[len(s)])},
    }
    got = O.decide(acts[:2], [dip], goal)
    assert got["settings"] == {"a.on": 1, "b.on": 1} and got["together"] == [["a", "b"]]
    # more than four actions changed: their parts are not all tried, one group
    many = [act(n, {}, {f"{n}.on": 1}) for n in "abcde"]
    assert O.decide(many, [on, left], goal)["together"] == [list("abcde")]


def test_r6_a_share_is_not_summed_over_the_nodes():
    members = two_nodes()
    told = next(m for m in O.metrics(O.cluster(members)) if m["name"] == "dram_fill")[
        "estimate"
    ]({})
    assert (
        told[("node", "n1")]["value"]
        == told[("node", "n2")]["value"]
        == pytest.approx(0.95)
    )
    assert told[O.CLUSTER]["value"] == pytest.approx(0.95)  # was 1.90
    # unequal capacities: 9.5 of 10 GB and 15 of 30 GB are 24.5 of 40 GB
    members["n2"]["tiers"]["DRAM"].update(capacity=30e9, fill=0.5)
    told = next(m for m in O.metrics(O.cluster(members)) if m["name"] == "dram_fill")[
        "estimate"
    ]({})
    assert told[O.CLUSTER]["value"] == pytest.approx(24.5 / 40)
    # one node: its own figure
    alone = O.cluster({"n1": members["n1"]})
    told = next(m for m in O.metrics(alone) if m["name"] == "dram_fill")["estimate"]({})
    assert told[O.CLUSTER] == told[("node", "n1")]
    # a node that does not tell leaves the cluster's share unknown, not a share of the rest
    gone = O.cluster(members, expected=["n1", "n2", "n3"])
    told = next(m for m in O.metrics(gone) if m["name"] == "dram_fill")["estimate"]({})
    assert told[O.CLUSTER]["value"] is None
    # a drive's other writers told as something that is no rate or no spend
    shared = two_nodes(device={"n1": "d", "n2": "d"})
    for others in (
        {"other_bytes_per_s": -1.0, "other_spent_bytes": 0.0},
        {"other_bytes_per_s": 1.0, "other_spent_bytes": "many"},
        {"other_bytes_per_s": float("nan"), "other_spent_bytes": 1.0},
    ):
        clu = O.cluster(shared, devices={"d": {"stores": ["n1", "n2"], **others}})
        told = next(m for m in O.metrics(clu) if m["name"] == "ssd_writes")["estimate"](
            {}
        )
        assert (
            told[("device", "d")]["value"] is None
            and "cannot be" in told[("device", "d")]["why"]
        ), others


def test_r7_one_policy_is_shown_by_the_tables_in_force_not_by_a_stores_own_counter():
    limits = per_drive(["d"], 17.0)
    devices = {"d": {"stores": ["n1", "n2"]}}

    def ask(members, **shape):
        got = O.tune_cluster(
            members, limits=limits, controls=("demote",), devices=devices, **shape
        )
        return decision(got)["outcome"], got

    # the same tables in force, the stores' own revision counters apart (one was restarted, or
    # had its table written again): one policy, and it is judged
    members = two_nodes(device={"n1": "d", "n2": "d"})
    members["n2"]["revision"] = 1
    outcome, got = ask(members)
    assert outcome == "chosen" and got["values"] == {f"{B}.demote": False}
    # another table in force at one member: no member is taken for the cluster's policy
    other = ref()
    for s in other:
        s["state"]["pools"]["state"]["table"] = {
            "version": 1,
            "rules": {"30": {"weight": 2}},
        }
    members["n2"] = O.snapshot(
        other, protect=P, facts={SPENT: 0.0}, name="n2", device="d"
    )
    outcome, got = ask(members)
    assert outcome == "not enough evidence" and got["values"] == {}
    assert all(
        "not under one rule table" in why for why in got["why"]["status"].values()
    )
    assert all(c["chosen"]["verdict"] == "unresolved" for c in decision(got)["limits"])

    # a generation their controller gave: every member has to tell it, and the same one
    def numbered(g1, g2):
        out = {}
        for n, g in (("n1", g1), ("n2", g2)):
            out[n] = O.snapshot(
                ref(), protect=P, facts={SPENT: 0.0}, name=n, device="d", generation=g
            )
        return out

    assert ask(numbered(4, 4), generation=4)[0] == "chosen"
    for g1, g2, word in (
        (4, 3, "generation 3"),
        (4, None, "does not tell the generation"),
    ):
        outcome, got = ask(numbered(g1, g2), generation=4)
        assert outcome == "not enough evidence" and word in got["why"]["status"]["n2"]
        assert got["why"]["status"]["n1"] is None


# Shared drives and policy generations
def test_r8_a_drive_the_mapping_leaves_out_still_answers_to_the_allowance():
    """An omitted drive still counts toward the per-drive limit of 8 TB/day.
    Here n1 writes twice as much as n2 and no policy meets both limits.
    """
    members = two_nodes(hot=2.0, device={"n1": "d1", "n2": "d2"})
    facts = {BUDGET: 8.0}

    def ask(members, **shape):
        got = O.tune_cluster(members, facts=facts, controls=("demote",), **shape)
        return (
            decision(got)["outcome"],
            got,
            {c["scope"][1]: c["chosen"]["verdict"] for c in decision(got)["limits"]},
        )

    for shape in (
        {"devices": {"d1": {"stores": ["n1"]}, "d2": {"stores": ["n2"]}}},
        {},
    ):
        outcome, got, checks = ask(
            members, **shape
        )  # the full account, given or by default
        assert outcome == "no policy fits" and checks == {"d1": "over", "d2": "over"}
    for devices, want, outcome_wanted in (
        ({}, {"d1": "unresolved", "d2": "unresolved"}, "not enough evidence"),
        (
            {"d2": {"stores": ["n2"]}},
            {"d1": "unresolved", "d2": "over"},
            "not enough evidence",
        ),
        # d1 is over whatever is cut (what n1 may not touch writes 10.4 TB): refuted by that
        # drive alone, though d2 is not known
        (
            {"d1": {"stores": ["n1"]}},
            {"d1": "over", "d2": "unresolved"},
            "no policy fits",
        ),
    ):
        outcome, got, checks = ask(members, devices=devices)
        assert outcome == outcome_wanted and got["values"] == {}, devices
        assert checks == want, devices
    # a shared drive told with half its stores: unknown; told whole: one account, over
    shared = two_nodes(device={"n1": "d", "n2": "d"})
    outcome, got, checks = ask(shared, devices={"d": {"stores": ["n2"]}})
    assert outcome == "not enough evidence" and checks == {"d": "unresolved"}
    outcome, got, checks = ask(shared, devices={"d": {"stores": ["n1", "n2"]}})
    assert outcome == "no policy fits" and checks == {"d": "over"}
    # members that name no drive, and a mapping that lists only one of them: the other's own
    # drive is carried, unknown, and the one listed may be the drive it writes to
    bare = two_nodes()
    outcome, got, checks = ask(bare, devices={"n1": {"stores": ["n1"]}})
    assert outcome == "not enough evidence" and checks == {
        "n1": "unresolved",
        "n2": "unresolved",
    }
    # the controls with every drive told: a table that fits each drive is chosen
    roomy = O.tune_cluster(two_nodes(), facts={BUDGET: 8.0}, controls=("demote",))
    assert roomy["values"] == {f"{B}.demote": False}
    assert [c["chosen"]["verdict"] for c in decision(roomy)["limits"]] == [
        "within",
        "within",
    ]


def test_r8_one_policy_by_value_and_generations_without_a_target():
    def with_rules(name, rules_, **kw):
        samples = ref()
        for s in samples:
            s["state"]["pools"]["state"]["table"] = {
                "version": 1,
                "rules": dict(rules_),
            }
        return O.snapshot(samples, protect=P, facts={SPENT: 0.0}, name=name, **kw)

    # the same rules written in another order are the same table
    a = with_rules("n1", [("20", {"weight": 2}), ("30", {"weight": 4})])
    b = with_rules("n2", [("30", {"weight": 4}), ("20", {"weight": 2})])
    assert O.cluster({"n1": a, "n2": b})["status"] == {"n1": None, "n2": None}
    # another value in one rule is another table
    c = with_rules("n2", [("30", {"weight": 8}), ("20", {"weight": 2})])
    assert all(
        "not under one rule table" in w
        for w in O.cluster({"n1": a, "n2": c})["status"].values()
    )
    # generations 4 and 3 with no target asked for: not one policy, whatever the tables say
    g4, g3 = with_rules("n1", [], generation=4), with_rules("n2", [], generation=3)
    status = O.cluster({"n1": g4, "n2": g3})["status"]
    assert all(
        "different policy generations (n1: 4, n2: 3)" in w for w in status.values()
    )
    got = O.tune_cluster(
        {"n1": g4, "n2": g3}, limits=per_drive(["n1", "n2"], 8.0), controls=("demote",)
    )
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    # the same generation, or a member that tells none, or stores whose own counters differ
    # after a restart: one policy
    same = with_rules("n2", [], generation=4)
    assert O.cluster({"n1": g4, "n2": same})["status"] == {"n1": None, "n2": None}
    untold = with_rules("n2", [])
    assert O.cluster({"n1": g4, "n2": untold})["status"] == {"n1": None, "n2": None}
    restarted = with_rules("n2", [], generation=4)
    restarted["revision"] = 0
    assert g4["revision"] != restarted["revision"]
    assert O.cluster({"n1": g4, "n2": restarted})["status"] == {"n1": None, "n2": None}


# Policy targets and the writers on a drive
def test_r9_who_the_policy_is_for_is_not_who_writes_to_the_drive():
    """Two stores on one drive, 8.64 TB a day each. With the policy asked for n1 alone, n2's
    profile at hand, the drive read 8.64 TB: n2 was left out of the drive with the policy.
    A store that is not a target keeps its table and its writes count as they are."""
    members = two_nodes(device={"n1": "d", "n2": "d"})

    def ask(**kw):
        got = O.tune_cluster(members, controls=("demote",), **kw)
        return (
            decision(got)["outcome"],
            got,
            {
                c["scope"][1]: (c["chosen"]["verdict"], c["chosen"]["estimate"])
                for c in decision(got)["limits"]
            },
        )

    for allowance in ({"limits": per_drive(["d"], 10.0)}, {"facts": {BUDGET: 10.0}}):
        outcome, got, checks = ask(expected=["n1"], **allowance)
        assert outcome == "no policy fits" and got["values"] == {}, allowance
        assert checks["d"][0] == "over" and checks["d"][1]["value"] == pytest.approx(
            17.28 * TB
        )
    # 16.5 TB: the policy for n1 alone brings the drive within (7.786 + 8.64), and only n1's
    # table is written: the action's scope is its targets
    outcome, got, checks = ask(expected=["n1"], limits=per_drive(["d"], 16.5))
    assert outcome == "chosen" and got["values"] == {f"{B}.demote": False}
    assert checks["d"][1]["value"] == pytest.approx((7.786 + 8.64) * TB, rel=1e-4)
    assert set(got["tables"]) == {"state"} and got["why"]["status"] == {"n1": None}
    # the other store's profile cannot be read: what it writes is not known, nor the drive's
    unread = dict(
        members, n2={**members["n2"], "usable": False, "why": "its counters went down"}
    )
    got = O.tune_cluster(
        unread, controls=("demote",), expected=["n1"], limits=per_drive(["d"], 16.5)
    )
    check = decision(got)["limits"][0]["chosen"]
    assert (
        decision(got)["outcome"] == "not enough evidence"
        and "its counters went down" in check["why"]
    )
    # the reads and the fills are the targets' alone
    told = next(
        m
        for m in O.metrics(O.cluster(members, expected=["n1"]))
        if m["name"] == "reads"
    )["estimate"]({})
    assert (
        set(told) == {("node", "n1"), O.CLUSTER}
        and told[O.CLUSTER] == told[("node", "n1")]
    )


def test_r9_a_store_listed_twice_leaves_the_drive_it_names_unknown_too():
    """n2 says it writes to d and is listed on e and on f: e and f were unknown and d, read
    with n1 alone, was within at 8.64 TB."""
    members = two_nodes(device={"n1": "d", "n2": "d"})
    devices = {
        "d": {"stores": ["n1"]},
        "e": {"stores": ["n2"]},
        "f": {"stores": ["n2"]},
    }
    for allowance in ({"limits": per_drive(["d"], 10.0)}, {"facts": {BUDGET: 10.0}}):
        got = O.tune_cluster(
            members, controls=("demote",), devices=devices, **allowance
        )
        checks = {c["scope"][1]: c["chosen"] for c in decision(got)["limits"]}
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
        assert checks["d"]["verdict"] == "unresolved"
        assert "n2 writes to it and is among the stores of e, f" in checks["d"]["why"]
        assert all(c["verdict"] == "unresolved" for c in checks.values())
    # a drive nothing contradictory touches keeps its figures
    third = O.snapshot(ref(), protect=P, facts={SPENT: 0.0}, name="n3", device="g")
    more = dict(members, n3=third)
    got = O.tune_cluster(
        more,
        controls=("demote",),
        devices={**devices, "g": {"stores": ["n3"]}},
        limits=per_drive(["d", "g"], 10.0),
    )
    checks = {c["scope"][1]: c["chosen"] for c in decision(got)["limits"]}
    assert checks["g"]["verdict"] == "within" and checks["g"]["estimate"][
        "value"
    ] == pytest.approx(8.64 * TB)
    assert checks["d"]["verdict"] == "unresolved"
    # the valid accounts: told whole, or by default from what the snapshots name
    for shape in ({"devices": {"d": {"stores": ["n1", "n2"]}}}, {}):
        got = O.tune_cluster(
            members, controls=("demote",), limits=per_drive(["d"], 10.0), **shape
        )
        assert decision(got)["outcome"] == "no policy fits"
        assert decision(got)["limits"][0]["chosen"]["estimate"][
            "value"
        ] == pytest.approx(17.28 * TB)


# Drives with incomplete write accounting
def test_r10_a_drive_with_other_writers_and_no_store_is_not_known_and_does_not_raise():
    """Drive e is told by its other writers alone (100 MB/s): no store of it says how much of
    the day is left, and max() of nothing raised ValueError for every question about the
    cluster."""
    members = two_nodes(device={"n1": "d", "n2": "d"})
    devices = {
        "d": {"stores": ["n1", "n2"]},
        "e": {"stores": [], "other_bytes_per_s": 1e8, "other_spent_bytes": 0},
    }

    def ask(**kw):
        got = O.tune_cluster(members, controls=("demote",), devices=devices, **kw)
        return (
            decision(got)["outcome"],
            got,
            {c["scope"][1]: c["chosen"] for c in decision(got)["limits"]},
        )

    # the allowance of facts is asked of every drive: e cannot be certified, d is measured
    outcome, got, checks = ask(facts={BUDGET: 20.0})
    assert outcome == "not enough evidence" and got["values"] == {}
    assert (
        checks["e"]["verdict"] == "unresolved"
        and "no store of it is told" in checks["e"]["why"]
    )
    assert checks["d"]["verdict"] == "within"
    assert checks["d"]["estimate"]["value"] == pytest.approx(17.28 * TB)
    # asked of d alone: measured as before, and chosen on it
    outcome, got, checks = ask(limits=per_drive(["d"], 20.0))
    assert outcome == "chosen" and got["values"] == {}
    assert checks["d"]["estimate"]["value"] == pytest.approx(17.28 * TB)
    # a drive with nothing told at all is not known either, and the cluster's total with it
    told = next(
        m
        for m in O.metrics(O.cluster(members, devices={**devices, "f": {"stores": []}}))
        if m["name"] == "ssd_writes"
    )["estimate"]({})
    assert told[("device", "f")]["value"] is None and told[O.CLUSTER]["value"] is None
    assert told[("device", "d")]["value"] == pytest.approx(17.28 * TB)
    # a drive with stores AND other writers still counts those once
    shared = {
        "d": {
            "stores": ["n1", "n2"],
            "other_bytes_per_s": 0.0,
            "other_spent_bytes": 0.3 * TB,
        }
    }
    told = next(
        m
        for m in O.metrics(O.cluster(members, devices=shared))
        if m["name"] == "ssd_writes"
    )["estimate"]({})
    assert told[("device", "d")]["value"] == pytest.approx((2 * 8.64 + 0.3) * TB)


# Time alignment across writers
def test_r11_the_writers_of_a_drive_have_to_count_the_same_day():
    """Two stores on one drive, profiles over the same 1,000 s. One says 85,400 s of the day
    are left, the other 1,000 s: their projections are of two different days, and summed they
    read 8.84 TB where the drive takes 17.28 in the day either of them means."""

    def nodes(left2, shift=0.0, spent2=0.0):
        out = {
            "n1": O.snapshot(
                ref(),
                protect=P,
                facts={SPENT: 0.0, LEFT: 85400.0},
                name="n1",
                device="d",
            )
        }
        samples = ref()
        for s in samples:
            s["t"] += shift
        out["n2"] = O.snapshot(
            samples,
            protect=P,
            facts={SPENT: spent2, LEFT: left2},
            name="n2",
            device="d",
        )
        return out

    def ask(members, **kw):
        got = O.tune_cluster(members, controls=("demote",), **kw)
        return (
            decision(got)["outcome"],
            got["values"],
            decision(got)["limits"][0]["chosen"],
        )

    for allowance in (
        {"limits": per_drive(["d"], 10.0)},
        {"facts": {BUDGET: 10.0}},
        {
            "limits": per_drive(["d"], 10.0),
            "expected": ["n1"],
        },  # n2 a writer that is no target
    ):
        outcome, values, check = ask(nodes(1000.0), **allowance)
        assert outcome == "not enough evidence" and values == {}, allowance
        assert (
            check["verdict"] == "unresolved"
            and "do not count the same day" in check["why"]
        )
        assert "84400 s before" in check["why"]
        # the same day for both: the drive's 17.28 TB, over
        outcome, values, check = ask(nodes(85400.0), **allowance)
        assert outcome == "no policy fits" and check["estimate"][
            "value"
        ] == pytest.approx(17.28 * TB)
        # a profile that starts and ends 100 s later, with 85,300 s left and 10 GB spent before
        # it: the same day's end, and the same 17.28 TB
        outcome, values, check = ask(
            nodes(85300.0, shift=100.0, spent2=1e10), **allowance
        )
        assert outcome == "no policy fits" and check["estimate"][
            "value"
        ] == pytest.approx(17.28 * TB)
    # another drive keeps its figures; the cluster's total does not
    members = nodes(1000.0)
    members["n3"] = O.snapshot(
        ref(), protect=P, facts={SPENT: 0.0, LEFT: 85400.0}, name="n3", device="g"
    )
    told = next(m for m in O.metrics(O.cluster(members)) if m["name"] == "ssd_writes")[
        "estimate"
    ]({})
    assert told[("device", "g")]["value"] == pytest.approx(8.64 * TB)
    assert told[("device", "d")]["value"] is None and told[O.CLUSTER]["value"] is None
    # within the slack (a few seconds between the writers' clocks) the day is one
    assert (
        ask(nodes(85400.0 - O.DAY_SLACK_S), limits=per_drive(["d"], 10.0))[0]
        == "no policy fits"
    )


# Clock uncertainty and missing members
def test_r12_a_bound_is_not_met_by_the_seconds_the_writers_clocks_disagree_on():
    """Two writers of one drive whose days end 5 s apart (the slack that is accepted), 17.28 TB
    allowed. Summed as they stand they read 17.2798 TB; counted to the later end, 17.2803 TB.
    The table in force was kept as within."""

    def nodes(left2):
        return {
            n: O.snapshot(
                ref(),
                protect=P,
                facts={SPENT: 4.015e10, LEFT: left},
                name=n,
                device="d",
            )
            for n, left in (("n1", 85000.0), ("n2", left2))
        }

    for allowance in (
        {"limits": per_drive(["d"], 17.28)},
        {"facts": {BUDGET: 17.28}},
        {"limits": per_drive(["d"], 17.28), "expected": ["n1"]},
    ):
        got = O.tune_cluster(nodes(84995.0), controls=("demote",), **allowance)
        now = decision(got)["limits"][0]["now"]
        assert (
            now["verdict"] == "unresolved"
        ), allowance  # not "within": 17.28 is between the ends
        assert now["estimate"]["value"] == pytest.approx(17.2798 * TB, rel=1e-6)
        assert now["estimate"]["high"] == pytest.approx(17.2803 * TB, rel=1e-6)
        assert now["estimate"]["low"] == pytest.approx(17.2793 * TB, rel=1e-6)
        # so a cut is made, as it is where both count the day to the same end
        assert got["values"] == {f"{B}.demote": False}, allowance
        same = O.tune_cluster(nodes(85000.0), controls=("demote",), **allowance)
        assert same["values"] == {f"{B}.demote": False}
        e = decision(same)["limits"][0]["now"]["estimate"]
        assert (
            e["low"] == e["value"] == e["high"] == pytest.approx(17.2803 * TB, rel=1e-6)
        )
    # with room to spare the few seconds change nothing
    got = O.tune_cluster(
        nodes(84995.0), controls=("demote",), limits=per_drive(["d"], 17.5)
    )
    assert (
        got["values"] == {} and decision(got)["limits"][0]["now"]["verdict"] == "within"
    )
    # The drive's other writers (100 MB/s, nothing spent so far, told at the end of the latest
    # profile) write on to the day's end: the latest of the stores' ends, once. Both profiles
    # end at 1,000 s here, so that is 85,000 s: 25.7798 TB, and 25.7803 TB at the high end
    # (n2 taken 5 s further). The 5 s were added to the others a second time: 25.7808 TB.
    others = {
        "d": {
            "stores": ["n1", "n2"],
            "other_bytes_per_s": 1e8,
            "other_spent_bytes": 0.0,
        }
    }
    told = next(
        m
        for m in O.metrics(O.cluster(nodes(84995.0), devices=others))
        if m["name"] == "ssd_writes"
    )["estimate"]({})[("device", "d")]
    assert told["value"] == pytest.approx(25.7798 * TB, rel=1e-7)
    assert told["high"] == pytest.approx(25.7803 * TB, rel=1e-7)
    assert told["low"] == pytest.approx(25.7788 * TB, rel=1e-7)
    got = O.tune_cluster(
        nodes(84995.0),
        controls=("demote",),
        devices=others,
        limits=per_drive(["d"], 25.7805),
    )
    assert (
        got["values"] == {} and decision(got)["limits"][0]["now"]["verdict"] == "within"
    )
    # staggered profiles that end their day at the same instant (n2 at 100..1,100 s, 85,300 s
    # left): the others' bytes so far are taken as told at 1,100 s, 85,300 s to go; the high
    # end also covers a spend that was read at 1,000 s
    late = ref()
    for sample in late:
        sample["t"] += 100.0
    staggered = {
        "n1": O.snapshot(
            ref(), protect=P, facts={SPENT: 0.0, LEFT: 85400.0}, name="n1", device="d"
        ),
        "n2": O.snapshot(
            late, protect=P, facts={SPENT: 1e10, LEFT: 85300.0}, name="n2", device="d"
        ),
    }
    told = next(
        m
        for m in O.metrics(O.cluster(staggered, devices=others))
        if m["name"] == "ssd_writes"
    )["estimate"]({})[("device", "d")]
    assert told["value"] == told["low"] == pytest.approx((17.28 + 8.53) * TB, rel=1e-7)
    assert told["high"] == pytest.approx((17.28 + 8.54) * TB, rel=1e-7)


def test_r12_a_member_named_with_no_profile_is_unknown_and_does_not_raise():
    valid = O.snapshot(ref(), protect=P, facts={SPENT: 0.0}, name="n1", device="d")
    members = {"n1": valid, "n2": None}
    # on the drive by the mapping, not a target: the drive is not known (it raised AttributeError)
    got = O.tune_cluster(
        members,
        controls=("demote",),
        limits=per_drive(["d"], 17.28),
        devices={"d": {"stores": ["n1", "n2"]}},
        expected=["n1"],
    )
    check = decision(got)["limits"][0]["chosen"]
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    assert check["verdict"] == "unresolved" and "n2: no profile from it" in check["why"]
    # no mapping (it raised TypeError): n2 is a target with no profile, on a drive of its own
    clu = O.cluster(members)
    assert clu["status"] == {"n1": None, "n2": "no profile from it"}
    assert clu["devices"] == {"d": {"stores": ["n1"]}, "n2": {"stores": ["n2"]}}
    got = O.tune_cluster(members, controls=("demote",), facts={BUDGET: 17.28})
    checks = {c["scope"][1]: c["chosen"]["verdict"] for c in decision(got)["limits"]}
    assert decision(got)["outcome"] == "not enough evidence" and checks == {
        "d": "within",
        "n2": "unresolved",
    }


# Conservative bounds and incomplete evidence
GOAL = [{"metric": "m", "scope": "g", "more": True, "scale": 1.0, "weight": 1.0}]


def verdict(e, **bound):
    """The verdict of one limit on metric m at scope s, for the policy in force."""
    rows = {"": {"g": O.est(1.0), "s": e}}
    lim = {"metric": "m", "scope": "s", "unit": "u", **bound}
    got = O.decide([], [table(rows)("m")], GOAL, [lim])
    return got["limits"][0]["now"]["verdict"]


def test_h1_a_bound_is_met_by_the_conservative_end_and_by_nothing_near_it():
    up, down = (lambda x: math.nextafter(x, math.inf)), (
        lambda x: math.nextafter(x, -math.inf)
    )
    for v in (8.64e12, 1.0, 0.0, -3.5, 1e-300):
        point = O.est(v)
        step = max(1.0, abs(v)) if abs(v) >= 1 else abs(v) or 1.0
        for bound, want in (
            (v, "within"),
            (up(v), "within"),
            (v + step, "within"),
            (down(v), "over"),
            (v - step, "over"),
        ):
            assert verdict(point, at_most=bound) == want, ("at most", v, bound)
        for bound, want in (
            (v, "within"),
            (down(v), "within"),
            (v - step, "within"),
            (up(v), "over"),
            (v + step, "over"),
        ):
            assert verdict(point, at_least=bound) == want, ("at least", v, bound)
    # an estimate with two ends: met by the conservative one, refuted by the favourable one
    low, high = 4e12, 8.64e12
    between = O.est(5e12, low, high)
    for bound, want in (
        (high, "within"),
        (up(high), "within"),
        (high - 1, "unresolved"),
        (down(high), "unresolved"),
        (low, "unresolved"),
        (down(low), "over"),
        (low - 1, "over"),
    ):
        assert verdict(between, at_most=bound) == want, ("at most", bound)
    for bound, want in (
        (low, "within"),
        (down(low), "within"),
        (low + 1, "unresolved"),
        (up(low), "unresolved"),
        (high, "unresolved"),
        (up(high), "over"),
        (high + 1, "over"),
    ):
        assert verdict(between, at_least=bound) == want, ("at least", bound)
    # the store: 8.64e12 bytes by the day's end. That cap keeps the table in force; a cap one
    # byte lower refutes it, and B's moves stop.
    exact = one(
        ref(),
        limits=[at_most("ssd_writes", DRIVE, 8.64e12, O.BYTES)],
        controls=("demote",),
    )
    assert decision(exact)["outcome"] == "chosen" and exact["values"] == {}
    assert decision(exact)["limits"][0]["now"]["estimate"]["high"] == 8.64e12
    under = one(
        ref(),
        limits=[at_most("ssd_writes", DRIVE, 8.64e12 - 1, O.BYTES)],
        controls=("demote",),
    )
    assert decision(under)["limits"][0]["now"]["verdict"] == "over"
    assert under["values"] == {f"{B}.demote": False}
    assert writes_at(under) == pytest.approx(7.786 * TB)


def two_policies(now, other, limits=()):
    """decide() over the policy in force and r.x, each told by a table of estimates."""
    rows = {"": now, "r.x=1": other}
    return O.decide([act("r", {}, {"r.x": 1})], [table(rows)("m")], GOAL, list(limits))


def test_h2_an_estimate_that_cannot_be_is_not_known():
    cap = [at_most("m", "s", 4.0, "u")]
    fits = {"g": O.est(0.5), "s": O.est(3.0)}
    nan, inf = float("nan"), float("inf")
    for bad in (
        {"value": 5.0, "low": 9.0, "high": 1.0, "why": None},  # the ends out of order
        {"value": 5.0, "low": 6.0, "high": 7.0, "why": None},  # the value outside them
        {"value": 1.0, "low": 1.0, "high": nan, "why": None},
        {"value": 1.0, "low": nan, "high": 1.0, "why": None},
        {"value": nan, "low": 1.0, "high": 1.0, "why": None},
        {"value": 1.0, "low": -inf, "high": 1.0, "why": None},
        {"value": 1.0, "low": 1.0, "high": inf, "why": None},
        {"value": "3", "low": "3", "high": "3", "why": None},
        {"value": True, "low": True, "high": True, "why": None},
        {"value": None},  # not known, and no reason given
        3.0,  # no estimate
    ):
        got = two_policies({"g": O.est(1.0), "s": bad}, fits, cap)
        check = got["limits"][0]["now"]
        assert check["verdict"] == "unresolved" and check["why"], bad
        # the policy in force is not known to fit; the other is, and is taken
        assert got["outcome"] == "chosen" and got["settings"] == {"r.x": 1}, bad
    # an objective that is no finite number: no score for that policy
    for bad in (nan, inf, -inf):
        got = two_policies({"g": O.est(bad)}, {"g": O.est(3.0)})
        assert got["outcome"] == "not enough evidence" and got["settings"] == {}, bad
        assert got["score"]["now"] is None
        got = two_policies({"g": O.est(2.0)}, {"g": O.est(bad)})
        assert got["outcome"] == "chosen" and got["settings"] == {}, bad
        assert got["score"] == {"now": 2.0, "chosen": 2.0}
    # a metric that answers nothing, or something that is no mapping of scopes
    for answer in (None, 3.0, "x", [1, 2]):
        got = O.decide(
            [act("r", {}, {"r.x": 1})],
            [{"name": "m", "unit": "u", "estimate": lambda s, a=answer: a}],
            GOAL,
            cap,
        )
        assert got["outcome"] == "not enough evidence" and got["settings"] == {}
    # control: sound estimates, the better score that fits
    got = two_policies(
        {"g": O.est(1.0), "s": O.est(3.0)}, {"g": O.est(2.0), "s": O.est(3.5)}, cap
    )
    assert got["outcome"] == "chosen" and got["settings"] == {"r.x": 1}


def test_h3_a_request_that_cannot_be_is_refused_and_does_not_raise():
    rows = {
        "": {"g": O.est(1.0), "s": O.est(1.0)},
        "r.x=1": {"g": O.est(2.0), "s": O.est(1.0)},
    }
    acts = [act("r", {}, {"r.x": 1})]
    metric = table(rows)("m")
    goal = dict(GOAL[0])
    cap = at_most("m", "s", 4.0, "u")
    assert O.decide(acts, [metric], [goal], [cap])["settings"] == {"r.x": 1}  # control

    def without(record, key):
        return {k: v for k, v in record.items() if k != key}

    nan, inf = float("nan"), float("inf")
    asked = []
    for scale in (0, 0.0, -1.0, nan, inf, "1", None, True):
        asked.append((acts, [metric], [dict(goal, scale=scale)], [cap], O.MOST))
    for weight in (nan, inf, -inf, "1", None):
        asked.append((acts, [metric], [dict(goal, weight=weight)], [cap], O.MOST))
    asked += [
        (acts, [metric], [without(goal, "scope")], [cap], O.MOST),
        (acts, [metric], [without(goal, "metric")], [cap], O.MOST),
        (acts, [metric], [dict(goal, scope=["g"])], [cap], O.MOST),
        (acts, [metric], [goal], [without(cap, "scope")], O.MOST),
        (acts, [metric], [goal], [without(cap, "unit")], O.MOST),
        (acts, [metric], [goal], [without(cap, "metric")], O.MOST),
        (acts, [metric], [goal], [dict(cap, scope={"s": 1})], O.MOST),
        (acts + [act("r", {}, {"r.y": 1})], [metric], [goal], [cap], O.MOST),
        ([{"name": "r"}], [metric], [goal], [cap], O.MOST),
        ([{"choices": [{}]}], [metric], [goal], [cap], O.MOST),
        ([{"name": "r", "choices": 3}], [metric], [goal], [cap], O.MOST),
        (acts, [without(metric, "estimate")], [goal], [cap], O.MOST),
        (acts, [dict(metric, estimate=3)], [goal], [cap], O.MOST),
        (acts, [without(metric, "unit")], [goal], [cap], O.MOST),
        (acts, [without(metric, "name")], [goal], [cap], O.MOST),
    ]
    for size in (None, -1, nan, inf, "2", True):
        sized = [{"name": "r", "choices": [{"settings": {"r.x": 1}, "size": size}]}]
        asked.append((sized, [metric], [goal], [cap], O.MOST))
    for most in (None, 0, -1, 2.5, True, "3", nan):
        asked.append((acts, [metric], [goal], [cap], most))
    for request in asked:
        got = O.decide(*request)
        assert got["outcome"] == "cannot be asked" and got["gaps"], request
        assert got["settings"] == {}


def test_h4_the_order_of_the_objectives_does_not_move_a_sum():
    """1e16 + 1 - 1e16 is 1, not 0: added one after the other in this order it was 0."""
    rows = {
        "": {"a": O.est(1e16), "b": O.est(1.0), "c": O.est(-1e16)},
        "r.x=1": {"a": O.est(0.25), "b": O.est(0.25), "c": O.est(0.0)},
    }
    goals = [
        {"metric": "m", "scope": s, "more": True, "scale": 1.0, "weight": 1.0}
        for s in "abc"
    ]
    for order in itertools.permutations(goals):
        got = O.decide([act("r", {}, {"r.x": 1})], [table(rows)("m")], list(order))
        assert got["outcome"] == "chosen" and got["settings"] == {}, order
        assert got["score"] == {"now": 1.0, "chosen": 1.0}


def klass(sample, tag, pool="state"):
    return sample["state"]["pools"][pool]["classes"][tag]


def test_h5_a_moved_count_that_falls_or_is_not_told_credits_no_cut():
    # control: three sound samples decide as two do
    got = one(middle(ref()), 8.0, controls=("demote",))
    assert got["values"] == {f"{B}.demote": False}
    assert writes_at(got) == pytest.approx(7.786 * TB)

    def higher_in_the_middle():
        s = middle(ref())
        klass(s[1], "30")["demoted_bytes"] = klass(s[2], "30")["demoted_bytes"] + 10**7
        return s

    def missing_in_one():
        s = middle(ref())
        del klass(s[1], "30")["demoted_bytes"]
        return s

    def told_by_none():
        s = ref()
        for x in s:
            for pool in x["state"]["pools"].values():
                for c in pool["classes"].values():
                    del c["demoted_bytes"]
        return s

    for make in (higher_in_the_middle, missing_in_one, told_by_none):
        got = one(make(), 8.0, controls=("demote",))
        d = decision(got)
        assert d["outcome"] == "not enough evidence" and got["values"] == {}, make
        check = d["limits"][0]["now"]
        # the table in force's own figure does not rest on that count, nor do the reads
        assert check["verdict"] == "over", make
        assert check["estimate"]["value"] == pytest.approx(8.64 * TB)
        assert d["score"]["now"] == pytest.approx(15.1)
        # a cut is credited with nothing for certain
        for cut in ({f"{B}.demote": False}, {f"{A}.demote": False}):
            snap = O.snapshot(make(), protect=P, facts={SPENT: 0.0})
            e = O.ssd_writes(snap, cut)
            assert e["high"] == pytest.approx(8.64 * TB), (make, cut)
            assert e["low"] < 8.0 * TB and e["note"], (make, cut)
        # what does not depend on it is decided as before
        spare = one(make(), 9.0, controls=("demote",))
        assert decision(spare)["outcome"] == "chosen" and spare["values"] == {}, make


def test_h5_reads_that_are_not_told_are_not_zero():
    def lower_at_the_end():
        s = ref()
        klass(s[0], "20")["reuse_by_idle"][8] = 500  # 400 at the last sample
        return s

    def missing_at_the_end():
        s = ref()
        del klass(s[-1], "20")["reuse_by_idle"]
        return s

    def dips_in_the_middle():
        s = middle(ref())
        klass(s[0], "20")["reuse_by_idle"][8] = 100
        klass(s[1], "20")["reuse_by_idle"][8] = 50
        return s

    writes_less = [
        {
            "metric": "ssd_writes",
            "scope": DRIVE,
            "more": False,
            "scale": 1e12,
            "weight": 1.0,
        }
    ]
    for make in (lower_at_the_end, missing_at_the_end, dips_in_the_middle):
        got = one(make(), 9.0, controls=("demote",))
        d = decision(got)
        assert d["outcome"] == "not enough evidence" and got["values"] == {}, make
        assert d["score"]["now"] is None
        assert any(A in g and "reuse_by_idle" in g for g in d["gaps"]), d["gaps"]
        # the drive's writes do not rest on the reads
        assert d["limits"][0]["now"]["verdict"] == "within", make
        # nor does a goal on the writes alone
        got = one(make(), controls=("demote",), objectives=writes_less)
        assert decision(got)["outcome"] == "chosen", make
        assert got["values"] == {f"{A}.demote": False, f"{B}.demote": False}

    # a store that does not count reads by tier: what stopping a class's moves loses is not
    # known, and it is not taken for nothing
    def no_reads_by_tier():
        s = ref()
        for x in s:
            for pool in x["state"]["pools"].values():
                for c in pool["classes"].values():
                    del c["reads_by_tier"]
        return s

    got = one(no_reads_by_tier(), 8.0, controls=("demote",))
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    assert decision(got)["score"]["now"] == pytest.approx(15.1)
    snap = O.snapshot(no_reads_by_tier(), protect=P, facts={SPENT: 0.0})
    assert O.reads(snap, {})["value"] == pytest.approx(15.1e6)
    assert O.reads(snap, {f"{A}.demote": False})["value"] is None
    assert O.reads(snap, {f"{A}.admit": False})["value"] == pytest.approx(11.1e6)
    got = one(no_reads_by_tier(), 9.0, controls=("demote",))
    assert decision(got)["outcome"] == "chosen" and got["values"] == {}

    # the last state tells no pools: its classes' counts are not told
    for tb in (20.0, 8.0):
        s = ref()
        s[-1]["state"].pop("pools")
        got = one(s, tb, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence", tb
        assert got["values"] == {}


def test_h6_a_profile_that_is_not_whole_does_not_raise():
    def no_page():
        s = ref()
        del s[-1]["page"]
        return s

    def page_of_none():
        s = ref()
        s[0]["page"] = None
        return s

    def no_state():
        s = ref()
        del s[-1]["state"]
        return s

    def state_of_none():
        s = ref()
        s[0]["state"] = None
        return s

    def no_record():
        s = ref()
        s[-1] = None
        return s

    for make, word in (
        (no_page, "page"),
        (page_of_none, "page"),
        (no_state, "state"),
        (state_of_none, "state"),
        (no_record, "sample"),
    ):
        snap = O.snapshot(make(), protect=P, facts={SPENT: 0.0})
        assert snap["usable"] is False and word in snap["why"], (make, snap["why"])
        got = one(make(), 8.0)
        assert decision(got)["outcome"] == "not enough evidence", make
        assert got["values"] == {}

    # a full SSD that loses keys; its state tells no idle buckets, or ones that do not go up
    def full(buckets):
        s = ref(**GRID["full"])
        for x in s:
            if buckets is None:
                del x["state"]["idle_bucket_upper_s"]
            else:
                x["state"]["idle_bucket_upper_s"] = buckets
        return s

    assert any("retain_s" in k for k in one(ref(**GRID["full"]))["values"])  # control
    for buckets in (None, [1, 2, 2, 8], [8, 4, 2, 1], ["1", "2"], [], 7):
        got = one(full(buckets))
        d = decision(got)
        assert d["outcome"] == "chosen" and got["values"] == {}, buckets
        assert any("idle" in g for g in d["gaps"]), d["gaps"]
        snap = O.snapshot(full(buckets), protect=P, facts={SPENT: 0.0})
        assert not any(
            "retain_s" in k
            for a in O.actions(snap)
            for c in a["choices"]
            for k in c["settings"]
        )

    # a drive's record with no stores, or with stores that are no list of names
    snap = O.snapshot(ref(), protect=P, facts={SPENT: 0.0}, name="n1")
    for drive in (
        {"other_bytes_per_s": 1.0, "other_spent_bytes": 0.0},
        {"stores": "n1"},
        {"stores": None},
        {"stores": [["n1"]]},
        None,
    ):
        got = O.tune_cluster(
            {"n1": snap},
            controls=("demote",),
            facts={BUDGET: 9.0},
            devices={"d": drive},
        )
        assert decision(got)["outcome"] == "not enough evidence", drive
        assert got["values"] == {}

    # a gauge that cannot be: the SSD's used bytes below zero
    s = ref()
    used = next(
        k for k in s[-1]["page"] if "capacity_used_bytes" in k and 'tier="SSD"' in k
    )
    s[-1]["page"][used] = -3e9
    got = one(s, limits=[at_most("ssd_fill", NODE, 0.4, O.SHARE)], controls=("demote",))
    check = decision(got)["limits"][0]["now"]
    assert check["verdict"] == "unresolved" and check["estimate"]["value"] is None
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}


def test_h7_a_class_not_known_to_have_been_there_one_stay_is_offered_nothing():
    def young(strip=(), every=()):
        """B's keys have been there 100 s; they stay 245 s (test_u8)."""
        s = ref()
        shift = klass(s[0], "30")["declared"] - 100
        for x in s:
            c = klass(x, "30")
            for f in ("declared", "admitted", "demoted", "dropped"):
                c[f] -= shift
            for f in strip:
                del c[f]
            for pool in x["state"]["pools"].values():
                for other in pool["classes"].values():
                    for f in every:
                        other.pop(f, None)
        return s

    def offered(samples):
        acts = {a["name"]: a for a in O.actions(O.snapshot(samples, protect=P))}
        return [c["settings"] for c in acts[B]["choices"]], acts[B].get("withheld")

    for samples in (
        young(),  # the store tells how long its keys stay
        young(strip=("mean_residency_s",)),  # it does not: the tiers' stays, 95 + 150 s
        young(every=("mean_residency_s",)),
        young(every=("mean_residency_s", "demoted_bytes")),  # no stay to be had
    ):
        choices, why = offered(samples)
        assert choices == [{}] and why, why
        got = one(copy.deepcopy(samples), 5.5, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}

    # how long the class has been there is not told
    ageless = ref()
    for x in ageless:
        for f in ("declared", "admitted"):
            del klass(x, "30")[f]
    choices, why = offered(ageless)
    assert choices == [{}] and why
    # control: the mature store, with and without mean_residency_s
    plain = ref()
    for x in plain:
        for pool in x["state"]["pools"].values():
            for c in pool["classes"].values():
                del c["mean_residency_s"]
    for samples in (ref(), plain):
        choices, why = offered(samples)
        assert {f"{B}.demote": False} in choices and why is None
        got = one(samples, 8.0, controls=("demote",))
        assert got["values"] == {f"{B}.demote": False}


def test_h8_a_store_with_no_drive_named_writes_to_its_own_by_its_member_key():
    def unnamed():
        return {
            n: O.snapshot(ref(), protect=P, facts={SPENT: 0.0}) for n in ("n1", "n2")
        }

    clu = O.cluster(unnamed())
    assert clu["devices"] == {"n1": {"stores": ["n1"]}, "n2": {"stores": ["n2"]}}
    assert clu["device_why"] == {}
    got = O.tune_cluster(unnamed(), controls=("demote",), facts={BUDGET: 9.0})
    d = decision(got)
    assert d["outcome"] == "chosen" and got["values"] == {}
    assert {c["scope"]: c["chosen"]["verdict"] for c in d["limits"]} == {
        ("device", "n1"): "within",
        ("device", "n2"): "within",
    }
    assert all(
        c["chosen"]["estimate"]["value"] == pytest.approx(8.64 * TB)
        for c in d["limits"]
    )
    # a drive that is named is shared by the stores that name it, as before
    shared = two_nodes(device={"n1": "d", "n2": "d"})
    assert O.cluster(shared)["devices"] == {"d": {"stores": ["n1", "n2"]}}
    got = O.tune_cluster(shared, controls=("demote",), facts={BUDGET: 18.0})
    assert decision(got)["limits"][0]["now"]["estimate"]["value"] == pytest.approx(
        17.28 * TB
    )
    # one named, one not: the named drive and the other's own
    mixed = two_nodes(device={"n1": "d"})
    assert O.cluster(mixed)["devices"] == {
        "d": {"stores": ["n1"]},
        "n2": {"stores": ["n2"]},
    }
    # one store through tune(): its drive is the snapshot's name, as before
    assert decision(one(ref(), 9.0))["limits"][0]["scope"] == DRIVE


def test_h9_a_list_of_stores_that_names_one_twice_is_not_summed():
    cap = [at_most("ssd_fill", O.CLUSTER, 0.9, O.SHARE)]
    got = O.tune_cluster(two_nodes(), controls=("demote",), limits=cap)
    assert decision(got)["outcome"] == "chosen"  # control
    for expected in (["n1", "n1", "n2"], ["n1", None], ["n1", 2], "n1"):
        got = O.tune_cluster(
            two_nodes(), controls=("demote",), limits=cap, expected=expected
        )
        d = decision(got)
        assert d["outcome"] == "cannot be asked" and got["values"] == {}, expected
        assert d["limits"] == [] and d["gaps"], expected


def test_h10_a_policy_that_stops_no_move_saves_nothing_at_either_end():
    """A policy that stops no moves cannot claim savings from unaccounted writes."""
    samples = ref()
    for s in samples:
        for k in (WRITE, MOVES):  # the device took, and the moves wrote, a tenth more
            s["page"][k] = s["page"][k] * 1.1
    snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
    assert "more than the classes count" in snap["unsure"]
    now = O.ssd_writes(snap, {})
    assert now["low"] == now["value"] == now["high"] == pytest.approx(9.504 * TB)
    # so a cap under it refutes it, and is not left open
    got = one(samples, 9.0, controls=("demote",))
    assert decision(got)["limits"][0]["now"]["verdict"] == "over"
    # a cut is still credited with nothing for certain, and at most with the excess too
    cut = O.ssd_writes(snap, {f"{B}.demote": False})
    assert cut["high"] == pytest.approx(9.504 * TB) and cut["low"] < cut["value"]


def test_h11_a_gauge_over_its_capacity_tells_no_fill():
    """Used bytes exceeding capacity leave fill unknown for every policy."""
    s = ref()
    used = next(
        k for k in s[-1]["page"] if "capacity_used_bytes" in k and 'tier="SSD"' in k
    )
    s[-1]["page"][used] = 45e9  # of 30 GB
    got = one(s, limits=[at_most("ssd_fill", NODE, 0.4, O.SHARE)], controls=("demote",))
    check = decision(got)["limits"][0]["now"]
    assert check["verdict"] == "unresolved" and check["estimate"]["value"] is None
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}


# Class-level evidence
DROP = object()


def test_j1_a_class_that_holds_nothing_still_writes():
    def unheld(live, moves_gb=90, device_gb=100, b_moves=True):
        """ref() where the moves wrote `moves_gb` and B holds nothing at either sample."""
        s = ref()
        for x in s:
            b = klass(x, "30")
            if live is DROP:
                del b["live"]
            else:
                b["live"] = copy.deepcopy(live)
            if not b_moves:
                # Zero moves require both the key and byte counters to stay constant.
                b["demoted_bytes"] = klass(s[0], "30")["demoted_bytes"]
                b["demoted"] = klass(s[0], "30")["demoted"]
        s[-1]["page"][MOVES] = s[0]["page"][MOVES] + moves_gb * 1e9
        s[-1]["page"][WRITE] = s[0]["page"][WRITE] + device_gb * 1e9
        return s

    nothing = {"DRAM": {"keys": 0, "bytes": 0}, "SSD": {"keys": 0, "bytes": 0}}
    for live in (DROP, {}, nothing):
        snap = O.snapshot(unheld(live), protect=P, facts={SPENT: 0.0})
        assert B not in snap["classes"]  # it has no choice to offer
        assert snap["moved"] == pytest.approx(100 * MB)  # and it is still a writer
        cut = O.ssd_writes(snap, {f"{A}.demote": False})
        assert cut["high"] == pytest.approx(6.932 * TB), live
        assert cut["low"] == pytest.approx(6.078 * TB), live
        now = O.ssd_writes(snap, {})
        assert now["low"] == now["high"] == pytest.approx(8.64 * TB)
        got = one(unheld(live), 6.5, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence", live
        assert got["values"] == {}
    # control: the store as it is
    got = one(ref(), 6.5, controls=("demote",))
    assert got["values"] == {f"{A}.demote": False}
    assert writes_at(got) == pytest.approx(6.078 * TB)
    # B holds, moves and reads nothing. This avoids estimating a read size
    # from an empty class. The moves account for all 90 GB of device writes.
    quiet = unheld(DROP, moves_gb=90, device_gb=90, b_moves=False)
    for f in ("reuse_by_idle", "reads_by_tier"):
        klass(quiet[-1], "30")[f] = copy.deepcopy(klass(quiet[0], "30")[f])
    snap = O.snapshot(quiet, protect=P, facts={SPENT: 0.0})
    cut = O.ssd_writes(snap, {f"{A}.demote": False})
    assert cut["low"] == cut["high"] == pytest.approx(5.214 * TB)
    got = one(quiet, 6.5, controls=("demote",))
    assert got["values"] == {f"{A}.demote": False}


def test_j2_a_cut_is_certain_only_as_far_as_each_interval_bears_it_out():
    def burst(b_after):
        """middle(ref()) with all the device took, all the moves wrote and every class's
        moves before the middle sample; `b_after`: B's moves after it instead."""
        s = middle(ref())
        for k in (WRITE, MOVES):
            s[1]["page"][k] = s[2]["page"][k]
        for pool, entry in s[1]["state"]["pools"].items():
            for tag, c in entry["classes"].items():
                end = s[2]["state"]["pools"][pool]["classes"][tag]
                for f in ("demoted", "demoted_bytes"):
                    c[f] = end[f]
        if b_after:
            for f in ("demoted", "demoted_bytes"):
                klass(s[1], "30")[f] = klass(s[0], "30")[f]
        return s

    # a burst that lines up is as certain as a steady store
    for samples in (middle(ref()), burst(False)):
        got = one(samples, 8.0, controls=("demote",))
        assert got["values"] == {f"{B}.demote": False}
        assert writes_at(got) == pytest.approx(7.786 * TB)
        snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
        cut = O.ssd_writes(snap, {f"{B}.demote": False})
        assert cut["low"] == cut["high"] == pytest.approx(7.786 * TB)
    # B's moves after the moves wrote: nothing bears its saving out
    snap = O.snapshot(burst(True), protect=P, facts={SPENT: 0.0})
    for cut in ({f"{B}.demote": False}, {f"{A}.demote": False}):
        e = O.ssd_writes(snap, cut)
        assert e["high"] == pytest.approx(8.64 * TB) and e["note"], cut
        assert e["low"] < 8.0 * TB
    now = O.ssd_writes(snap, {})
    assert now["low"] == now["high"] == pytest.approx(8.64 * TB)
    got = one(burst(True), 8.0, controls=("demote",))
    d = decision(got)
    assert d["outcome"] == "not enough evidence" and got["values"] == {}
    assert d["score"]["now"] == pytest.approx(15.1)
    spare = one(burst(True), 9.0, controls=("demote",))
    assert decision(spare)["outcome"] == "chosen" and spare["values"] == {}


def test_j3_an_estimate_with_one_end_is_not_known():
    assert verdict({"value": 7.0, "low": 6.0}, at_most=8.0) == "unresolved"
    assert verdict({"value": 7.0, "high": 8.0}, at_least=6.0) == "unresolved"
    for e in (
        {"value": 7.0, "low": 6.0, "why": None},
        {"value": 7.0, "high": 8.0, "why": None},
        {"value": 7.0, "low": 6.0, "high": None, "why": None},
        {"value": 7.0, "low": None, "high": 8.0, "why": None},
        {"value": 7.0},
        {"value": 7.0, "why": None},
    ):
        assert verdict(e, at_most=8.0) == "unresolved", e
        assert verdict(e, at_least=6.0) == "unresolved", e
        got = two_policies({"g": e}, {"g": O.est(3.0)})
        assert got["outcome"] == "not enough evidence" and got["score"]["now"] is None
    # est(7) is exact
    seven = O.est(7.0)
    assert verdict(seven, at_most=7.0) == verdict(seven, at_least=7.0) == "within"
    assert verdict(seven, at_most=math.nextafter(7.0, 0.0)) == "over"
    assert verdict(seven, at_least=math.nextafter(7.0, 8.0)) == "over"
    assert verdict(O.est(7.0, 6.0, 8.0), at_most=8.0) == "within"


def test_j4_class_fields_that_cannot_be_are_read_before_anything_is_made_of_them():
    # a: idle arrays that do not tell every bucket
    for length in (5, 15):
        s = ref()
        for x in s:
            c = klass(x, "20")
            c["reuse_by_idle"] = (c["reuse_by_idle"] + [0])[:length]
        got = one(s, 9.0, controls=("demote",))
        d = decision(got)
        assert d["outcome"] == "not enough evidence" and got["values"] == {}, length
        assert d["score"]["now"] is None
        assert any(A in g and "reuse_by_idle" in g for g in d["gaps"]), d["gaps"]
        assert (
            d["limits"][0]["now"]["verdict"] == "within"
        )  # the writes do not rest on it
    s = ref(**GRID["full"])
    for x in s:
        c = klass(x, "0", "kv")
        c["lost_by_idle"] = c["lost_by_idle"][:9]
    snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
    assert snap["classes"]["umbp.kv.0"]["counts_gone"] is False
    assert "lost_by_idle" in snap["classes"]["umbp.kv.0"]["untold"]

    # b: a stay that cannot be does not make a young class old
    def young(stay):
        s = ref()
        shift = klass(s[0], "30")["declared"] - 100
        for x in s:
            c = klass(x, "30")
            for f in ("declared", "admitted", "demoted", "dropped"):
                c[f] -= shift
            c["mean_residency_s"] = stay
        return s

    for stay in (-5.0, float("nan"), float("inf"), "245", True):
        acts = {a["name"]: a for a in O.actions(O.snapshot(young(stay), protect=P))}
        assert [c["settings"] for c in acts[B]["choices"]] == [{}], stay
        assert acts[B].get("withheld"), stay
        got = one(young(stay), 5.5, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    mature = ref()
    for x in mature:
        klass(x, "30")["mean_residency_s"] = float("nan")
    got = one(mature, 8.0, controls=("demote",))
    assert got["values"] == {
        f"{B}.demote": False
    }  # control: old enough by the tiers' stays
    assert writes_at(got) == pytest.approx(7.786 * TB)

    # c: counts that are no counts
    s = ref()
    for x in s:
        klass(x, "30")["declared"] = "x"
    snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
    acts = {a["name"]: a for a in O.actions(snap)}
    assert [c["settings"] for c in acts[B]["choices"]] == [{}] and acts[B]["withheld"]
    assert O.ssd_writes(snap, {})["value"] == pytest.approx(8.64 * TB)
    assert O.reads(snap, {})["value"] == pytest.approx(15.1e6)
    for live in (
        {
            "DRAM": {"keys": 95, "bytes": float("nan")},
            "SSD": {"keys": 150, "bytes": 1.5e9},
        },
        "x",
        {"DRAM": 95},
        {"DRAM": {"keys": -1, "bytes": 9.5e8}},
    ):
        s = ref()
        klass(s[-1], "30")["live"] = live
        snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
        assert snap["usable"], live
        reads = O.reads(snap, {})
        assert reads["value"] is None and B in reads["why"] and "live" in reads["why"]
        assert O.ssd_writes(snap, {})["value"] == pytest.approx(8.64 * TB), live
        got = one(s, 9.0, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
        assert decision(got)["limits"][0]["now"]["verdict"] == "within"


def test_j5_a_rule_change_for_a_class_whose_holdings_are_not_told_frees_nothing_known():
    """Unknown holdings at one sample leave the space reclaimed by a rule unknown."""
    s = ref()
    klass(s[-1], "30")["live"] = "x"
    snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
    for metric in (
        O.fill(snap, {f"{B}.demote": False}, "SSD"),
        O.ssd_writes(snap, {f"{B}.demote": False}),
    ):
        assert (
            metric["value"] is None and B in metric["why"] and "live" in metric["why"]
        )
    # the classes whose holdings are told are estimated as before
    assert O.fill(snap, {f"{A}.demote": False}, "SSD")["value"] == pytest.approx(0.35)
    assert O.ssd_writes(snap, {f"{A}.demote": False})["value"] == pytest.approx(
        6.078 * TB
    )


# Offloads outside class counters and byte-level read estimates
OFFLOADED = 'mori_umbp_client_tier_offloaded_bytes_total{node="umbp-server-1"}'


def offloaded(samples, *gb):
    """The page's count of bytes offloaded at each sample, GB (None: not on that page)."""
    for s, g in zip(samples, gb):
        if g is not None:
            s["page"][OFFLOADED] = g * 1e9
    return samples


def cut_of(samples, cls):
    snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
    return O.ssd_writes(snap, {f"{cls}.demote": False})


def test_k1_offloads_that_no_class_counts_leave_no_cut_certain():
    # 52 GB an interval where the classes count 50 and the moves wrote 50
    def gap():
        return offloaded(middle(ref()), 90.5, 142.5, 194.5)

    for cls in (B, A):
        e = cut_of(gap(), cls)
        assert e["high"] == pytest.approx(8.64 * TB), cls
        assert "no class counts" in e["note"], e["note"]
    assert cut_of(gap(), B)["low"] == pytest.approx(7.786 * TB)
    snap = O.snapshot(gap(), protect=P, facts={SPENT: 0.0})
    now = O.ssd_writes(snap, {})
    assert now["low"] == now["high"] == pytest.approx(8.64 * TB)
    got = one(gap(), 8.0, controls=("demote",))
    d = decision(got)
    assert d["outcome"] == "not enough evidence" and got["values"] == {}
    assert d["score"]["now"] == pytest.approx(15.1)
    spare = one(gap(), 9.0, controls=("demote",))
    assert decision(spare)["outcome"] == "chosen" and spare["values"] == {}
    # controls: as much offloaded as the classes count; and no such count on the page
    for samples in (offloaded(middle(ref()), 90.5, 140.5, 190.5), middle(ref())):
        e = cut_of(copy.deepcopy(samples), B)
        assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
        got = one(samples, 8.0, controls=("demote",))
        assert got["values"] == {f"{B}.demote": False}

    # one interval of the two: the other one's saving is certain, 5 of B's 10 MB/s
    def half():
        return offloaded(middle(ref()), 90.5, 142.5, 190.5)

    e = cut_of(half(), B)
    assert e["high"] == pytest.approx(8.213 * TB) and "no class counts" in e["note"]
    assert e["low"] == pytest.approx(7.786 * TB)
    assert one(half(), 8.3, controls=("demote",))["values"] == {f"{B}.demote": False}
    # At 8.2 TB only A and A+B fit. The second interval accounts for
    # 15 of A's 30 MB/s, giving upper bounds of 7.359 and 6.932 TB.
    assert cut_of(half(), A)["high"] == pytest.approx(7.359 * TB)
    assert one(half(), 8.2, controls=("demote",))["values"] == {f"{A}.demote": False}
    assert one(half(), 7.3, controls=("demote",))["values"] == {
        f"{A}.demote": False,
        f"{B}.demote": False,
    }
    assert decision(one(half(), 6.9, controls=("demote",)))["outcome"] == (
        "not enough evidence"
    )
    # the count missing on one page, or lower than on the page before
    for gb in ((90.5, None, 190.5), (90.5, 80.0, 190.5)):
        e = cut_of(offloaded(middle(ref()), *gb), B)
        assert e["high"] == pytest.approx(8.64 * TB) and e["note"], gb
    # two samples
    assert cut_of(offloaded(ref(), 90.5, 194.5), B)["high"] == pytest.approx(8.64 * TB)
    e = cut_of(offloaded(ref(), 90.5, 190.5), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)


def test_k1r_pages_over_payload_are_rounding_and_the_certain_part_carries_it():
    s = ref()
    for k in (WRITE, MOVES):  # 80 GB of payload where the classes count 100 GB of pages
        s[-1]["page"][k] = s[0]["page"][k] + 80e9
    offloaded(s, 90.5, 170.5)
    snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
    now = O.ssd_writes(snap, {})
    assert now["low"] == now["high"] == pytest.approx(6.912 * TB)
    b, a = cut_of(copy.deepcopy(s), B), cut_of(copy.deepcopy(s), A)
    assert b["high"] == pytest.approx(6.912 * TB)  # the others may have written it all
    assert a["high"] == pytest.approx(6.058 * TB)  # 10 of A's 30 MB/s are certain
    assert b["low"] == pytest.approx(6.058 * TB) and a["low"] == pytest.approx(
        4.35 * TB
    )
    for e in (a, b):
        assert "no class counts" not in (e.get("note") or "")


def measured(samples, part=1.0):
    """Every class tells its reads in bytes read as well: `part` of a 10 MB key a read."""
    for s in samples:
        for pool in s["state"]["pools"].values():
            for c in pool["classes"].values():
                n = c["reads_by_tier"]
                c["reads"] = sum(n.values())
                c["read_bytes"] = int(c["reads"] * 10**7 * part)
                c["read_bytes_by_tier"] = {
                    t: int(k * 10**7 * part) for t, k in n.items()
                }
                c["touches"] = 0
    return samples


def reads_of(samples, settings=None):
    snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
    return O.reads(snap, settings or {})


def reads_limit(samples, **bound):
    lim = {"metric": "reads", "scope": O.CLUSTER, "unit": O.BYTES_PER_S, **bound}
    got = one(samples, limits=[lim], controls=("demote",))
    return decision(got)["limits"][0]["now"]["verdict"], decision(got)["outcome"]


def test_k2_reads_are_the_bytes_read_where_the_store_tells_them():
    up, down = math.nextafter(15.1e6, math.inf), math.nextafter(15.1e6, 0.0)
    e = reads_of(measured(ref()))
    assert e["value"] == e["low"] == e["high"] == 15.1e6 and not e.get("proxy")
    got = one(measured(ref()), 8.0, controls=("demote",))
    assert got["values"] == {f"{B}.demote": False}
    assert decision(got)["score"] == {
        "now": pytest.approx(15.1),
        "chosen": pytest.approx(13.1),
    }
    assert reads_limit(measured(ref()), at_least=15.1e6)[0] == "within"
    assert reads_limit(measured(ref()), at_most=15.1e6)[0] == "within"
    assert reads_limit(measured(ref()), at_least=up)[0] == "over"
    assert reads_limit(measured(ref()), at_most=down)[0] == "over"

    # a: B holds nothing at either sample; its bytes read still count
    def unheld(byte_counts):
        s = measured(ref()) if byte_counts else ref()
        for x in s:
            klass(x, "30")["live"] = {}
        return s

    assert reads_of(unheld(True))["value"] == 15.1e6
    assert reads_limit(unheld(True), at_most=14.5e6)[0] == "over"
    snap = O.snapshot(unheld(True), protect=P, facts={SPENT: 0.0})
    assert O.class_reads(snap, {})[B] == pytest.approx(2.1e6)

    # b: B's last sample tells bytes on the SSD and no keys there
    def keyless(byte_counts):
        s = measured(ref()) if byte_counts else ref()
        del klass(s[-1], "30")["live"]["SSD"]["keys"]
        return s

    assert reads_of(keyless(True))["value"] == 15.1e6
    assert reads_limit(keyless(True), at_least=16e6)[0] == "over"

    # c: partial reads: 4 MB of every 10 MB key
    part = measured(ref(), part=0.4)
    assert reads_of(copy.deepcopy(part))["value"] == pytest.approx(6.04e6)
    for change in ("demote", "admit"):  # all of A's reads are from the SSD
        e = reads_of(copy.deepcopy(part), {f"{A}.{change}": False})
        assert e["value"] == pytest.approx(4.44e6), change

    # d: touches are no reads
    touched = measured(ref())
    klass(touched[-1], "20")["touches"] = 1000
    klass(touched[-1], "20")["reuse_by_idle"][3] += 1000
    assert reads_of(touched)["value"] == 15.1e6

    # e: missing data
    untold = measured(ref())
    for x in untold:
        del klass(x, "20")["read_bytes"]
    e = reads_of(untold)
    assert e["value"] is None and A in e["why"] and "read_bytes" in e["why"]
    lower = measured(ref())
    klass(lower[0], "20")["read_bytes"] = klass(lower[-1], "20")["read_bytes"] + 1
    e = reads_of(lower)
    assert e["value"] is None and A in e["why"] and "read_bytes" in e["why"]
    no_tier = measured(ref())
    for x in no_tier:
        del klass(x, "20")["read_bytes_by_tier"]
    assert reads_of(copy.deepcopy(no_tier))["value"] == 15.1e6
    assert reads_of(copy.deepcopy(no_tier), {f"{A}.admit": False})[
        "value"
    ] == pytest.approx(11.1e6)
    assert reads_of(copy.deepcopy(no_tier), {f"{A}.demote": False})["value"] is None

    # f: a store that tells no bytes read: keys x the mean key held, a proxy
    e = reads_of(ref())
    assert e["value"] == pytest.approx(15.1e6) and e["proxy"]
    assert one(ref(), 8.0, controls=("demote",))["values"] == {f"{B}.demote": False}
    assert reads_limit(ref(), at_least=14e6) == ("unresolved", "not enough evidence")
    assert reads_limit(ref(), at_most=16e6) == ("unresolved", "not enough evidence")
    for s in (unheld(False), keyless(False)):  # the proxy needs what the class holds
        e = reads_of(s)
        assert e["value"] is None and B in e["why"], e

    # g: what does not rest on the reads is the same with and without the byte counts
    one_, two = (
        O.snapshot(s, protect=P, facts={SPENT: 0.0}) for s in (ref(), measured(ref()))
    )
    for settings in (
        {},
        {f"{A}.demote": False},
        {f"{B}.demote": False},
        {f"{A}.admit": False},
    ):
        assert O.ssd_writes(one_, settings) == O.ssd_writes(two, settings)
        for tier in ("DRAM", "SSD"):
            assert O.fill(one_, settings, tier) == O.fill(two, settings, tier)


def test_k2h_what_freed_space_brings_back_is_in_the_unit_of_the_reads():
    """Partial reads scale the benefit of reclaiming space by the bytes read."""
    whole = reads_of(measured(ref(**GRID["full"])), {f"{A}.admit": False})
    part = reads_of(measured(ref(**GRID["full"]), part=0.4), {f"{A}.admit": False})
    now = reads_of(measured(ref(**GRID["full"]), part=0.4))
    kept = 11.1e6  # the reads the others keep, at 10 MB a read
    assert whole["value"] - kept == pytest.approx(
        3e6
    )  # what the freed space brings back
    assert part["value"] - 0.4 * kept == pytest.approx(0.4 * 3e6)
    for end in ("value", "low", "high"):
        assert part[end] == pytest.approx(0.4 * whole[end]), end
    # Measured reads set a floor. Modeled additional reads leave the upper bound open.
    assert part["open_high"] and not part.get("proxy")
    assert not now.get("open_high") and not now.get("proxy")


# Move counts, shared actions and read limits
SUCCEEDED = (
    'mori_umbp_client_tier_transitions_total{outcome="succeeded",node="umbp-server-1"}'
)
PROMOTED_BYTES = 'mori_umbp_client_tier_promoted_bytes_total{node="umbp-server-1"}'


def every_class(sample):
    return [
        c
        for pool in sample["state"]["pools"].values()
        for c in pool["classes"].values()
    ]


def moves_counted(samples, *extra):
    """The page counts the moves that succeeded: the keys the classes count as moved down,
    and `extra[i]` more by sample i. No class has moved a key up; the offloaded bytes are
    what the classes count."""
    for i, s in enumerate(samples):
        classes = every_class(s)
        s["page"][SUCCEEDED] = sum(c["demoted"] for c in classes) + extra[i]
        s["page"][PROMOTED_BYTES] = 0
        s["page"][OFFLOADED] = sum(c["demoted_bytes"] for c in classes)
        for c in classes:
            c["promoted"] = c["promoted_bytes"] = 0
    return samples


def test_l1_moves_that_no_class_counts_are_seen_in_the_counts_where_pages_hide_the_bytes():
    # control: as many moves succeeded as the classes count
    e = cut_of(moves_counted(ref(), 0, 0), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    got = one(moves_counted(ref(), 0, 0), 8.0, controls=("demote",))
    assert got["values"] == {f"{B}.demote": False}

    # 500 moves more than the classes count, and every byte count as the classes'
    def more():
        return moves_counted(ref(), 0, 500)

    for cls in (B, A):
        e = cut_of(more(), cls)
        assert e["high"] == pytest.approx(8.64 * TB), cls
        assert "no class" in e["note"], e["note"]
    assert cut_of(more(), B)["low"] == pytest.approx(7.786 * TB)
    snap = O.snapshot(more(), protect=P, facts={SPENT: 0.0})
    now = O.ssd_writes(snap, {})
    assert now["low"] == now["high"] == pytest.approx(8.64 * TB)
    got = one(more(), 8.0, controls=("demote",))
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    assert decision(got)["score"]["now"] == pytest.approx(15.1)
    # Both the class and the page account for 500 promotions and their bytes.
    up = more()
    klass(up[-1], "20").update(promoted=500, promoted_bytes=500 * 10**7)
    up[-1]["page"][PROMOTED_BYTES] += 500 * 10**7
    e = cut_of(up, B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    # three samples, the 500 in the second interval: the first one's saving stands
    e = cut_of(moves_counted(middle(ref()), 0, 0, 500), B)
    assert e["high"] == pytest.approx(8.213 * TB) and "no class" in e["note"]


def test_l1b_move_counts_that_do_not_reconcile_prove_nothing():
    fewer = moves_counted(
        ref(), 0, -100
    )  # the classes count 100 moves the page does not
    gone = moves_counted(middle(ref()), 0, 0, 0)
    del gone[1]["page"][SUCCEEDED]
    lower = moves_counted(middle(ref()), 0, 0, 0)
    lower[1]["page"][SUCCEEDED] = lower[0]["page"][SUCCEEDED] - 1
    up = moves_counted(ref(), 0, 0)  # bytes moved up, and no class tells its moves up
    up[-1]["page"][PROMOTED_BYTES] = 5e9
    for s in up:
        for c in every_class(s):
            del c["promoted"]
    for samples in (fewer, gone, lower, up):
        e = cut_of(samples, B)
        assert e["high"] == pytest.approx(8.64 * TB) and e["note"], e
    # no class tells its moves up and none happened: the counts reconcile
    none_up = moves_counted(ref(), 0, 0)
    for s in none_up:
        for c in every_class(s):
            del c["promoted"]
    e = cut_of(none_up, B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)


def test_l1c_with_no_count_of_moves_the_certain_part_says_what_it_assumes():
    e = cut_of(ref(), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)  # as before
    assert "takes every move for a class's" in e["note"]
    counted = cut_of(moves_counted(ref(), 0, 0), B)
    assert "takes every move" not in (counted.get("note") or "")


def reads_floor(scope, mb):
    return {
        "metric": "reads",
        "scope": scope,
        "unit": O.BYTES_PER_S,
        "at_least": mb * 1e6,
    }


def test_l2_one_policy_is_applied_where_the_class_holds_nothing_too():
    def nodes(zero, byte_counts=True):
        members = {}
        for n in ("n1", "n2"):
            s = measured(ref()) if byte_counts else ref()
            if n == "n2" and zero:  # B holds nothing on n2: every key it put has left
                for x in s:
                    c = klass(x, "30")
                    c["live"] = {t: {"keys": 0, "bytes": 0} for t in ("DRAM", "SSD")}
                    c["dropped"], c["dropped_bytes"] = (
                        c["admitted"],
                        c["admitted_bytes"],
                    )
            members[n] = O.snapshot(s, protect=P, name=n, facts={SPENT: 0.0})
        return members

    limits = per_drive(["n1"], 8) + [
        reads_floor(("node", "n2"), 14),
        reads_floor(O.CLUSTER, 27),
    ]
    n2 = nodes(True)["n2"]
    assert B not in n2["classes"]
    assert O.reads(n2, {})["value"] == 15.1e6
    assert O.reads(n2, {f"{B}.admit": False})["value"] == pytest.approx(13.0e6)
    assert O.reads(n2, {f"{B}.demote": False})["value"] == pytest.approx(13.1e6)
    assert (
        O.reads(n2, {f"{B}.retain_s": 64})["value"] is None
    )  # its idle times are not told
    # its moves stop like any class's
    assert O.ssd_writes(n2, {f"{B}.demote": False})["value"] == pytest.approx(
        7.786 * TB
    )
    for control, at_n2, in_all in (("admit", 13.0, 26.0), ("demote", 13.1, 26.2)):
        for zero in (True, False):  # the same answer whether n2 holds B or not
            got = O.tune_cluster(nodes(zero), controls=(control,), limits=limits)
            d = decision(got)
            assert d["outcome"] == "no policy fits" and got["values"] == {}, (
                control,
                zero,
            )
        told = {m["name"]: m for m in O.metrics(O.cluster(nodes(True)))}["reads"][
            "estimate"
        ]({f"{B}.{control}": False})
        assert told[("node", "n2")]["value"] == pytest.approx(at_n2 * 1e6)
        assert told[O.CLUSTER]["value"] == pytest.approx(in_all * 1e6)
    # the proxy has no size for a class that read keys and holds none
    got = O.tune_cluster(
        nodes(True, byte_counts=False), controls=("admit",), limits=limits
    )
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}


def test_l3a_bytes_by_tier_that_do_not_add_up_leave_what_a_cut_loses_between_two_ends():
    def short(form):
        s = measured(ref())
        if form == "missing":
            del klass(s[-1], "20")["read_bytes_by_tier"]["SSD"]
        elif form == "zero":
            klass(s[-1], "20")["read_bytes_by_tier"]["SSD"] = 0
        return s

    floor = [reads_floor(O.CLUSTER, 14)]
    for form in ("missing", "zero"):
        e = reads_of(short(form), {f"{A}.demote": False})
        assert e["low"] == e["value"] == pytest.approx(11.1e6), form
        assert e["high"] == pytest.approx(15.1e6), form
        assert reads_of(short(form))["value"] == 15.1e6  # the total does not rest on it
        got = one(short(form), 6.5, controls=("demote",), limits=floor)
        assert decision(got)["outcome"] == "not enough evidence", form
        assert got["values"] == {}
    # control: the map whole
    e = reads_of(short("whole"), {f"{A}.demote": False})
    assert e["low"] == e["value"] == e["high"] == pytest.approx(11.1e6)
    got = one(short("whole"), 6.5, controls=("demote",), limits=floor)
    assert decision(got)["outcome"] == "no policy fits"
    # more bytes by tier than bytes read: the map is no split of them
    over = measured(ref())
    klass(over[-1], "20")["read_bytes_by_tier"]["SSD"] += 10**9
    assert reads_of(over, {f"{A}.demote": False})["value"] is None


def test_l3b_what_freed_space_brings_back_leaves_the_high_end_open():
    def full(sized=True):
        s = measured(ref(**GRID["full"]))
        if not sized:
            # Simulate a store with no per-class read count to infer the read size.
            for x in s:
                for c in every_class(x):
                    c.pop("reads")
        return s

    def cap(samples, mb):
        lim = {
            "metric": "reads",
            "scope": O.CLUSTER,
            "unit": O.BYTES_PER_S,
            "at_most": mb * 1e6,
        }
        got = one(samples, 6.5, controls=("admit",), limits=[lim])
        return decision(got)["outcome"], got["values"]

    for sized in (True, False):
        e = reads_of(full(sized), {f"{A}.admit": False})
        assert e["low"] == pytest.approx(11.1e6)  # the reads that are kept are measured
        assert e["open_high"], sized
        assert cap(full(sized), 12) == ("not enough evidence", {}), sized
        got = one(
            full(sized), 6.5, controls=("admit",), limits=[reads_floor(O.CLUSTER, 11)]
        )
        assert got["values"] == {f"{A}.admit": False}, sized  # a floor they do meet
    assert reads_of(full(True), {f"{A}.admit": False})["value"] == pytest.approx(14.1e6)
    assert reads_of(full(False), {f"{A}.admit": False})["value"] == pytest.approx(
        11.1e6
    )
    # nothing is freed: nothing is open
    now = reads_of(full(True))
    assert now["low"] == now["high"] == 15.1e6 and not now.get("open_high")
    # `reads` told at the first sample and not at the last, for one class: not known
    partly = full(True)
    klass(partly[-1], "0", "kv").pop("reads")
    e = reads_of(partly, {f"{A}.admit": False})
    assert e["value"] is None and "umbp.kv.0" in e["why"] and "reads" in e["why"]


def test_l3c_bytes_shared_out_by_accesses_are_not_bytes_by_idle_time():
    def uneven():
        s = measured(ref())
        c = klass(s[-1], "20")
        c["reuse_by_idle"][7:9] = [
            200,
            200,
        ]  # half in the 128 s bucket, half in the 256 s
        c["read_bytes"] = c["read_bytes_by_tier"]["SSD"] = int(2.2e9)
        return s

    e = reads_of(uneven(), {f"{A}.retain_s": 128})
    assert e["value"] == pytest.approx(12.2e6)
    assert e["low"] == pytest.approx(11.1e6) and e["high"] == pytest.approx(13.3e6)
    for r, kept in ((256, 13.3e6), (64, 11.1e6)):  # all of its accesses, or none: exact
        e = reads_of(uneven(), {f"{A}.retain_s": r})
        assert e["low"] == e["value"] == e["high"] == pytest.approx(kept), r
    got = O.tune(
        uneven(),
        protect=P + (B,),
        facts={SPENT: 0.0},
        controls=("retain_s",),
        limits=[
            reads_floor(O.CLUSTER, 12),
            {
                "metric": "reads",
                "scope": O.CLUSTER,
                "unit": O.BYTES_PER_S,
                "at_most": 12.5e6,
            },
        ],
    )
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}


# Per-store protections and independent accounting checks
def two_stores(zero=False, protect=False, full=False, live=None):
    """Two stores with bytes read told. n2: B holding nothing (`zero`), B protected there
    (`protect`), a full store (`full`), or B's `live` told as `live` at both samples."""
    members = {}
    for n in ("n1", "n2"):
        s = measured(ref(**(GRID["full"] if full and n == "n2" else {})))
        if n == "n2" and zero:
            for x in s:
                c = klass(x, "30")
                c["live"] = {t: {"keys": 0, "bytes": 0} for t in ("DRAM", "SSD")}
                c["dropped"], c["dropped_bytes"] = c["admitted"], c["admitted_bytes"]
        if n == "n2" and live is not None:
            for x in s:
                klass(x, "30")["live"] = live
        members[n] = O.snapshot(
            s,
            protect=P + ((B,) if n == "n2" and protect else ()),
            name=n,
            facts={SPENT: 0.0},
        )
    return members


def test_m1_a_class_protected_on_one_target_is_touched_on_none_whatever_it_holds():
    limits = per_drive(["n1"], 8) + [reads_floor(("node", "n2"), 12)]
    for zero in (True, False):
        members = two_stores(zero=zero, protect=True)
        acts = {a["name"]: a for a in O.shared_actions(O.cluster(members))}
        assert [c["settings"] for c in acts[B]["choices"]] == [{}], zero
        got = O.tune_cluster(members, controls=("admit",), limits=limits)
        assert (
            decision(got)["outcome"] == "no policy fits" and got["values"] == {}
        ), zero
        assert got["tables"] == {}
    # control: not protected and holding nothing, it has no choice there and takes n1's
    members = two_stores(zero=True)
    acts = {a["name"]: a for a in O.shared_actions(O.cluster(members))}
    assert {f"{B}.admit": False} in [c["settings"] for c in acts[B]["choices"]]


def test_m2_an_interval_whose_counts_cannot_be_read_does_not_excuse_the_others():
    def gap():
        return moves_counted(middle(ref()), 0, 0, 500)

    assert cut_of(gap(), B)["high"] == pytest.approx(8.213 * TB)  # the control
    early = gap()
    del klass(early[0], "20")["demoted"]
    reset = moves_counted(middle(ref()), 0, 0, 0)
    klass(reset[1], "20")["demoted"] = klass(reset[0], "20")["demoted"] - 1
    for samples in (early, reset):
        e = cut_of(copy.deepcopy(samples), B)
        assert e["high"] == pytest.approx(8.64 * TB) and e["note"], e
        assert (
            "takes every move" not in e["note"]
        )  # not an assumption: it is not proved
        got = one(samples, 8.0, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    late = moves_counted(middle(ref()), 0, 0, 0)
    del klass(late[2], "30")["demoted"]
    assert cut_of(late, B)["high"] == pytest.approx(
        8.213 * TB
    )  # the first interval stands
    # controls of the legacy kind: no count on the page; no class telling its moves down
    untold = moves_counted(ref(), 0, 0)
    for s in untold:
        for c in every_class(s):
            del c["demoted"]
    for samples in (ref(), untold):
        e = cut_of(samples, B)
        assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
        assert "takes every move for a class's" in e["note"]


def moved_up(n, page_bytes):
    """n moves more succeeded than the classes count as moved down, and A counts n keys moved
    up (10 MB each); the page's promoted bytes go up by `page_bytes`."""
    s = moves_counted(ref(), n, 2 * n)
    s[-1]["page"][PROMOTED_BYTES] = s[0]["page"][PROMOTED_BYTES] + page_bytes
    klass(s[-1], "20").update(promoted=n, promoted_bytes=n * 10**7)
    return s


def test_m3_moves_up_are_reconciled_with_the_bytes_moved_up():
    for n, tb in ((1, 7.7865), (500, 8.0)):
        told = moved_up(n, n * 10**7)  # the bytes of n keys
        e = cut_of(copy.deepcopy(told), B)
        assert e["low"] == e["high"] == pytest.approx(7.786 * TB), n
        assert one(told, tb, controls=("demote",))["values"] == {f"{B}.demote": False}
        for page_bytes in (
            0,
            2 * n * 10**7,
        ):  # none moved up; more than the classes count
            e = cut_of(moved_up(n, page_bytes), B)
            assert e["high"] == pytest.approx(8.64 * TB) and e["note"], (n, page_bytes)
            got = one(moved_up(n, page_bytes), tb, controls=("demote",))
            assert decision(got)["outcome"] == "not enough evidence", (n, page_bytes)


def test_m4a_bytes_by_tier_that_contradict_reads_by_tier_are_no_split():
    def maps(counts, bytes_):
        s = measured(ref())
        c = klass(s[-1], "20")
        c["reads_by_tier"], c["read_bytes_by_tier"] = counts, bytes_
        return s

    floor = [reads_floor(O.CLUSTER, 14)]
    for counts, bytes_ in (
        ({"DRAM": 0, "SSD": 400}, {"DRAM": 4 * 10**9}),
        ({"DRAM": 1, "SSD": 399}, {"DRAM": 4 * 10**9}),
        ({"DRAM": 0, "SSD": 400}, {"?": 4 * 10**9}),
    ):
        e = reads_of(maps(counts, bytes_), {f"{A}.demote": False})
        assert e["low"] == e["value"] == pytest.approx(11.1e6), (counts, bytes_)
        assert e["high"] == pytest.approx(15.1e6)
        assert reads_of(maps(counts, bytes_))["value"] == 15.1e6  # the total stands
        got = one(maps(counts, bytes_), 6.5, controls=("demote",), limits=floor)
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    # control: both say DRAM
    whole = maps({"DRAM": 400, "SSD": 0}, {"DRAM": 4 * 10**9})
    e = reads_of(copy.deepcopy(whole), {f"{A}.demote": False})
    assert e["low"] == e["value"] == e["high"] == pytest.approx(15.1e6)
    got = one(whole, 6.5, controls=("demote",), limits=floor)
    assert got["values"] == {f"{A}.demote": False}


def test_m4b_accesses_that_contradict_reads_and_touches_are_no_idle_times():
    def accesses(late, early):
        s = measured(ref())
        a = klass(s[-1], "20")
        a["reuse_by_idle"][8], a["reuse_by_idle"][4] = late, early
        return s

    def capped(samples):
        cap = at_most("reads", O.CLUSTER, 11.2e6, O.BYTES_PER_S)
        got = O.tune(
            samples,
            protect=P + (B,),
            facts={SPENT: 0.0},
            controls=("retain_s",),
            limits=[cap],
        )
        return decision(got)["outcome"], got["values"]

    e = reads_of(
        accesses(1, 0), {f"{A}.retain_s": 128}
    )  # 1 access counted for 400 reads
    assert e["low"] == pytest.approx(11.1e6) and e["high"] == pytest.approx(15.1e6)
    assert capped(accesses(1, 0)) == ("not enough evidence", {})
    assert capped(accesses(1, 399)) == ("not enough evidence", {})  # a split, as before
    e = reads_of(accesses(400, 0), {f"{A}.retain_s": 128})  # control: every access told
    assert e["low"] == e["value"] == e["high"] == pytest.approx(11.1e6)
    assert capped(accesses(400, 0)) == ("chosen", {f"{A}.retain_s": 128})

    # bytes read and no read counted
    def unread(read_bytes):
        s = measured(ref())
        a = klass(s[-1], "20")
        a["reads"], a["touches"] = 0, 400
        a["reads_by_tier"] = {"DRAM": 0, "SSD": 0}
        a["read_bytes"] = read_bytes
        a["read_bytes_by_tier"] = {"DRAM": 0, "SSD": read_bytes}
        return s

    floor = [reads_floor(O.CLUSTER, 14)]
    for read_bytes in (10**7, 4 * 10**9):
        e = reads_of(unread(read_bytes))
        assert e["value"] is None and A in e["why"] and "read_bytes" in e["why"]
        got = one(unread(read_bytes), 9.0, controls=("demote",), limits=floor)
        assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
        assert O.ssd_writes(
            O.snapshot(unread(read_bytes), protect=P, facts={SPENT: 0.0}), {}
        )["value"] == pytest.approx(8.64 * TB)
    assert reads_of(unread(0))["value"] == pytest.approx(11.1e6)  # touched, not read
    got = one(unread(0), 9.0, controls=("demote",), limits=floor)
    assert decision(got)["outcome"] == "no policy fits"


def test_m4c_moves_stopped_on_a_full_tier_leave_the_high_end_open_whatever_is_held():
    def full(n):
        """The full store with B holding n keys on the SSD at the samples (A the rest)."""
        s = measured(ref(**GRID["full"]))
        for x in s:
            b, a = klass(x, "30"), klass(x, "20")
            b["live"]["SSD"] = {"keys": n, "bytes": n * 10**7}
            b["dropped"] = b["demoted"] - n
            b["dropped_bytes"] = b["demoted_bytes"] - n * 10**7
            a["live"]["SSD"]["keys"] += 280 - n
            a["live"]["SSD"]["bytes"] += (280 - n) * 10**7
            a["dropped"] -= 280 - n
            a["dropped_bytes"] -= (280 - n) * 10**7
        return s

    cap = [at_most("reads", O.CLUSTER, 13.2e6, O.BYTES_PER_S)]
    for n in (0, 1, 280):
        e = reads_of(full(n), {f"{B}.demote": False})
        assert e["open_high"] and e["low"] == pytest.approx(13.1e6), n
        got = one(full(n), 8.0, controls=("demote",), limits=cap)
        assert (
            decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
        ), n
    # the same through two stores, n2 full with B holding nothing
    got = O.tune_cluster(
        two_stores(zero=True, full=True),
        controls=("demote",),
        limits=per_drive(["n1"], 8)
        + [at_most("reads", ("node", "n2"), 13.2e6, O.BYTES_PER_S)],
    )
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    # a tier with room: nothing to bring back, the reads are a figure
    spare = reads_of(measured(ref()), {f"{B}.demote": False})
    assert not spare.get("open_high") and spare["low"] == spare["high"]


def test_m4d_holdings_that_cannot_be_read_are_not_no_holdings():
    fill = {
        "metric": "ssd_fill",
        "unit": O.SHARE,
        "scope": ("node", "n2"),
        "at_least": 0.49,
    }
    limits = per_drive(["n1"], 8) + [fill]
    got = O.tune_cluster(two_stores(live="x"), controls=("demote",), limits=limits)
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}
    n2 = two_stores(live="x")["n2"]
    e = O.fill(n2, {f"{B}.demote": False}, "SSD")
    assert e["value"] is None and B in e["why"] and "live" in e["why"]
    assert O.fill(n2, {}, "SSD")["value"] == pytest.approx(0.5)  # as it is: the page's
    # control: holdings told
    got = O.tune_cluster(two_stores(), controls=("demote",), limits=limits)
    assert decision(got)["outcome"] == "no policy fits"


# Target configuration and missing evidence
def configured(absent, veto):
    """Two stores under one policy with a rule for B in both tables. n2: its states tell no
    class of B's tag (`absent`: the records are under another), B protected there or `state`
    a chain pool there (`veto`)."""
    members = {}
    for n in ("n1", "n2"):
        s = measured(ref())
        for x in s:
            table = x["state"]["pools"]["state"].setdefault("table", {})
            table.setdefault("rules", {})["30"] = dict(O.rules.RULE, weight=2)
        if n == "n2" and absent:
            for x in s:
                classes = x["state"]["pools"]["state"]["classes"]
                classes["31"] = classes.pop("30")
        members[n] = O.snapshot(
            s,
            name=n,
            facts={SPENT: 0.0},
            chain=("kv", "state") if n == "n2" and veto == "chain" else ("kv",),
            protect=P + ((B,) if n == "n2" and veto == "protect" else ()),
        )
    return members


def test_n1_what_may_not_be_touched_is_said_by_the_target_not_by_its_rows():
    limits = per_drive(["n1"], 8) + [reads_floor(("node", "n2"), 12)]
    off = {f"{B}.admit": False}

    def rule_on_n2(got):
        return got["tables"].get("n2", {}).get("state", {}).get("rules", {}).get("30")

    for absent in (True, False):
        for veto in ("protect", "chain"):
            members = configured(absent, veto)
            acts = {a["name"]: a for a in O.shared_actions(O.cluster(members))}
            assert [c["settings"] for c in acts[B]["choices"]] == [{}], (absent, veto)
            got = O.tune_cluster(members, controls=("admit",), limits=limits)
            assert decision(got)["outcome"] == "no policy fits", (absent, veto)
            assert got["values"] == {} and got["tables"] == {}, (absent, veto)
        # control: kept nowhere, it is chosen and written on both, told on n2 or not
        got = O.tune_cluster(
            configured(absent, "none"), controls=("admit",), limits=limits
        )
        assert got["values"] == off, absent
        assert rule_on_n2(got)["admit"] is False and set(got["tables"]) == {"n1", "n2"}
    # a target whose profile cannot be read still says what may not be touched on it
    for veto in ("protect", "chain", "none"):
        members = configured(False, veto)
        s = measured(ref())[:1]
        members["n2"] = O.snapshot(
            s,
            name="n2",
            facts={SPENT: 0.0},
            chain=("kv", "state") if veto == "chain" else ("kv",),
            protect=P + ((B,) if veto == "protect" else ()),
        )
        assert not members["n2"]["usable"]
        acts = {a["name"]: a for a in O.shared_actions(O.cluster(members))}
        offered = [c["settings"] for c in acts[B]["choices"]]
        assert (offered == [{}]) == (veto != "none"), veto
        assert (off in offered) == (veto == "none"), veto


def test_n1_a_table_is_checked_against_every_target_apart_from_the_candidates(
    monkeypatch,
):
    limits = per_drive(["n1"], 8) + [reads_floor(("node", "n2"), 12)]
    off = {f"{B}.admit": False}
    for veto, word in (("protect", "protected"), ("chain", "chain")):
        members = configured(True, veto)
        clu = O.cluster(members)
        why = O.kept(clu, off)
        assert len(why) == 1 and "n2" in why[0] and B in why[0] and word in why[0]
        # A is protected only when the whole state pool is a chain on n2.
        assert bool(O.kept(clu, {f"{A}.admit": False})) == (veto == "chain")
        assert O.kept(clu, {}) == []
        # candidates that offer B all the same (n1's own): nothing is written
        with monkeypatch.context() as patch:
            patch.setattr(
                O,
                "shared_actions",
                lambda clu, controls=O.CONTROLS: O.actions(
                    clu["members"]["n1"], controls
                ),
            )
            got = O.tune_cluster(members, controls=("admit",), limits=limits)
        assert decision(got)["outcome"] == "cannot be asked", veto
        assert got["values"] == {} and got["tables"] == {}
        assert any("n2" in t and B in t for t in got["text"])
    assert O.kept(O.cluster(configured(True, "none")), off) == []


def uncertain(samples, tb=8.0):
    """A cut of B is credited with nothing for certain, and is not approved at `tb`."""
    e = cut_of(copy.deepcopy(samples), B)
    got = one(copy.deepcopy(samples), tb, controls=("demote",))
    return (
        e["value"] is not None
        and e["high"] == pytest.approx(8.64 * TB)
        and decision(got)["outcome"] == "not enough evidence"
        and got["values"] == {}
    )


def test_n2_moves_up_are_certain_only_where_bytes_and_keys_are_told_at_both_ends():
    aligned = moved_up(500, 5 * 10**9)  # the control
    e = cut_of(copy.deepcopy(aligned), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    assert one(aligned, 8.0, controls=("demote",))["values"] == {f"{B}.demote": False}
    # the page's bytes moved up at one end of the interval only
    for at in (0, 1):
        for amount in (0, 5 * 10**9):
            s = moved_up(500, amount)
            del s[at]["page"][PROMOTED_BYTES]
            assert uncertain(s), (at, amount)
    # ... at no sample, where a class counts keys moved up
    s = moved_up(500, 0)
    for x in s:
        del x["page"][PROMOTED_BYTES]
    assert uncertain(s)
    # control: no key moved up and no bytes told: nothing to check
    s = moves_counted(ref(), 0, 0)
    for x in s:
        del x["page"][PROMOTED_BYTES]
    e = cut_of(s, B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    assert "takes every move" not in (e.get("note") or "")


def test_n2_a_class_that_does_not_tell_its_bytes_moved_up_checks_nothing():
    def excess():
        return moved_up(500, 10**10)  # 5 GB more on the page than the classes count

    assert uncertain(excess())
    missing = excess()
    del klass(missing[0], "1")["promoted_bytes"]
    reset = excess()
    klass(reset[0], "1")["promoted_bytes"] = 10**7
    never = excess()
    for x in never:
        del klass(x, "1")["promoted_bytes"]
    nobody = excess()
    for x in nobody:
        for c in every_class(x):
            del c["promoted_bytes"]
    for name, s in (
        ("missing", missing),
        ("reset", reset),
        ("never", never),
        ("nobody", nobody),
    ):
        assert uncertain(s), name


def test_n2_counts_that_cannot_both_be_true_prove_nothing():
    for page_bytes in (64, 499):  # fewer bytes than keys moved up
        assert uncertain(moved_up(500, page_bytes)), page_bytes
    own = moved_up(500, 64)  # A itself: 500 keys and 64 bytes
    klass(own[-1], "20")["promoted_bytes"] = 64
    assert uncertain(own)
    # moves down: fewer bytes offloaded than keys moved down
    few = moves_counted(ref(), 0, 0)
    few[-1]["page"][OFFLOADED] = few[0]["page"][OFFLOADED] + 64
    assert uncertain(few)
    # B counts bytes moved down and no key (the page's count of moves agrees with the keys)
    keyless = moves_counted(ref(), 0, 0)
    b0, b1 = klass(keyless[0], "30"), klass(keyless[-1], "30")
    keyless[-1]["page"][SUCCEEDED] -= b1["demoted"] - b0["demoted"]
    b1["demoted"] = b0["demoted"]
    assert uncertain(keyless)
    # controls: the counts as they were; the legacy kinds keep their answer and their note
    e = cut_of(moves_counted(ref(), 0, 0), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    untold = moves_counted(ref(), 0, 0)
    for s in untold:
        for c in every_class(s):
            del c["demoted"]
    for samples in (ref(), untold):
        e = cut_of(samples, B)
        assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
        assert "takes every move for a class's" in e["note"]


# What A counts in the profile, said as what its last record is over its first: the same
# evidence whatever the class counted before (`before`).
def strange_tier(s=None):
    """All of what A read is on a tier the store does not have."""
    s = s or measured(ref())
    first, c = klass(s[0], "20"), klass(s[-1], "20")
    c["read_bytes_by_tier"] = {
        **first["read_bytes_by_tier"],
        "?": c["read_bytes"] - first["read_bytes"],
    }
    return s


def crossed(s=None):
    """M4a: A's reads are from the SSD and its bytes read on DRAM."""
    s = s or measured(ref())
    first, c = klass(s[0], "20"), klass(s[-1], "20")
    was, was_bytes = first["reads_by_tier"], first["read_bytes_by_tier"]
    c["reads_by_tier"] = {
        "DRAM": was["DRAM"],
        "SSD": was["SSD"] + c["reads"] - first["reads"],
    }
    c["read_bytes_by_tier"] = {
        "DRAM": was_bytes["DRAM"] + c["read_bytes"] - first["read_bytes"],
        "SSD": was_bytes["SSD"],
    }
    return s


def crowded(s=None):
    """1,000 accesses within 128 s where A read 400 times and was touched 0 times."""
    s = s or measured(ref())
    first, a = klass(s[0], "20"), klass(s[-1], "20")
    a["reuse_by_idle"][8] = first["reuse_by_idle"][8]
    a["reuse_by_idle"][4] = first["reuse_by_idle"][4] + 1000
    return s


def unread(s=None):
    """M4b: A read bytes (from the SSD) and counts no read; it was touched 400 times."""
    s = s or measured(ref())
    first, a = klass(s[0], "20"), klass(s[-1], "20")
    a["reads"], a["touches"] = first["reads"], first["touches"] + 400
    a["reads_by_tier"] = dict(first["reads_by_tier"])
    a["read_bytes_by_tier"] = {
        "DRAM": first["read_bytes_by_tier"]["DRAM"],
        "SSD": first["read_bytes_by_tier"]["SSD"]
        + a["read_bytes"]
        - first["read_bytes"],
    }
    return s


def split_reads(e):
    return e["low"] == pytest.approx(11.1e6) and e["high"] == pytest.approx(15.1e6)


def test_n3_a_count_map_that_is_taken_away_is_not_a_check_passed():
    cut = {f"{A}.demote": False}
    floor = [reads_floor(O.CLUSTER, 14)]

    for make in (strange_tier, crossed):
        assert split_reads(reads_of(make(), cut))
        for where in ((0,), (1,), (0, 1)):  # at one sample; A never, others do
            s = make()
            for i in where:
                del klass(s[i], "20")["reads_by_tier"]
            assert split_reads(reads_of(copy.deepcopy(s), cut)), (make, where)
            got = one(s, 6.5, controls=("demote",), limits=floor)
            assert decision(got)["outcome"] == "not enough evidence", (make, where)
            assert got["values"] == {}

    # legacy control: no class tells reads_by_tier: the bytes by tier are all there is
    def legacy(samples):
        for x in samples:
            for c in every_class(x):
                del c["reads_by_tier"]
        return samples

    e = reads_of(legacy(measured(ref())), cut)
    assert e["low"] == e["value"] == e["high"] == pytest.approx(11.1e6)
    assert split_reads(reads_of(legacy(strange_tier()), cut))  # still no tier


def test_n3_touches_and_reads_that_are_taken_away_are_not_checks_passed():
    keep = {f"{A}.retain_s": 128}

    assert split_reads(reads_of(crowded(), keep))
    for i in (0, 1):
        s = crowded()
        del klass(s[i], "20")["touches"]
        assert split_reads(reads_of(s, keep)), i
    s = crowded()  # legacy control: no class tells touches
    for x in s:
        for c in every_class(x):
            del c["touches"]
    e = reads_of(s, keep)
    assert e["low"] == e["value"] == e["high"] == pytest.approx(15.1e6)

    assert reads_of(unread())["value"] is None
    for i in (0, 1):
        s = unread()
        del klass(s[i], "20")["reads"]
        e = reads_of(s)
        assert e["value"] is None and A in e["why"], i
    s = unread()  # legacy control: no class tells reads: the bytes read stand
    for x in s:
        for c in every_class(x):
            del c["reads"]
    assert reads_of(s)["value"] == pytest.approx(15.1e6)


KEYS_BEFORE = 5000


def before(samples, keys=KEYS_BEFORE):
    """Every class counted `keys` keys (10 MB each) put, moved, read back from the SSD and
    asked for again before the profile: the same more at every sample."""
    for x in samples:
        for c in every_class(x):
            for f in (
                "reads",
                "admitted",
                "declared",
                "demoted",
                "promoted",
                "dropped",
            ):
                if f in c:
                    c[f] += keys
            for f in (
                "read_bytes",
                "admitted_bytes",
                "demoted_bytes",
                "promoted_bytes",
                "dropped_bytes",
            ):
                if f in c:
                    c[f] += keys * 10**7
            c["reads_by_tier"]["SSD"] += keys
            if "read_bytes_by_tier" in c:
                c["read_bytes_by_tier"]["SSD"] += keys * 10**7
            c["reuse_by_idle"][8] += keys
    return samples


def test_n4_a_collection_that_is_not_told_is_not_an_empty_one():
    def without(what):
        s = before(measured(ref()))
        state = s[0]["state"]
        if what == "classes":
            del state["pools"]["state"]["classes"]
        elif what == "pools":
            del state["pools"]
        elif what == "classes: {}":
            state["pools"]["state"]["classes"] = {}
        elif what == "pool":
            del state["pools"]["state"]
        elif what == "class":
            del state["pools"]["state"]["classes"]["20"]
        return s

    assert reads_of(without(None))["value"] == pytest.approx(15.1e6)
    for what in ("classes", "pools"):
        e = reads_of(without(what))
        assert e["value"] is None and "sample 1" in e["why"], what
        # Missing holdings also leave the writes under a change to B unknown.
        e = cut_of(without(what), B)
        assert e["value"] is None and B in e["why"] and "sample 1" in e["why"], what
        got = one(without(what), 8.0, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence", what
        assert got["values"] == {}
    # controls: a told collection without the class is a new class: all it counts is the
    # profile's (three classes of the pool, the pool's, A alone: 50 MB/s each)
    for what, mb in (("classes: {}", 165.1), ("pool", 165.1), ("class", 65.1)):
        assert reads_of(without(what))["value"] == pytest.approx(mb * 1e6), what

    # A read 20 GB before the profile. Require 30 MB/s with a 9 TB budget.
    def read_before(missing):
        s = measured(ref())
        for x in s:
            c = klass(x, "20")
            c["read_bytes"] += 20_000_000_000
            c["reads"] += 2000
            c["read_bytes_by_tier"]["SSD"] += 20_000_000_000
            c["reads_by_tier"]["SSD"] += 2000
            c["reuse_by_idle"][8] += 2000
        if missing == "classes":
            del s[0]["state"]["pools"]["state"]["classes"]
        if missing == "pools":
            del s[0]["state"]["pools"]
        return s

    floor = [reads_floor(O.CLUSTER, 30)]
    got = one(read_before(None), 9.0, controls=("demote",), limits=floor)
    assert decision(got)["outcome"] == "no policy fits"
    for missing in ("classes", "pools"):
        got = one(read_before(missing), 9.0, controls=("demote",), limits=floor)
        assert decision(got)["outcome"] == "not enough evidence", missing
        assert got["values"] == {}


def test_n4_holdings_that_are_not_told_are_not_no_holdings():
    cut = {f"{B}.demote": False}

    def held(at, live=None):
        s = measured(ref())
        for i in at:
            if live is None:
                del klass(s[i], "30")["live"]
            else:
                klass(s[i], "30")["live"] = live
        return s

    def snap(samples, name="store"):
        return O.snapshot(samples, protect=P, facts={SPENT: 0.0}, name=name)

    assert O.fill(snap(held(())), cut, "SSD")["value"] == pytest.approx(0.45)
    for at in ((1,), (0,), (0, 1)):
        e = O.fill(snap(held(at)), cut, "SSD")
        assert e["value"] is None and B in e["why"] and "live" in e["why"], at
        assert O.fill(snap(held(at)), {}, "SSD")["value"] == pytest.approx(0.5)
    # controls: an empty `live` is told: nothing held at that sample, or at any
    assert O.fill(snap(held((1,), {})), cut, "SSD")["value"] == pytest.approx(0.475)
    assert O.fill(snap(held((0, 1), {})), cut, "SSD")["value"] == pytest.approx(0.5)
    # a sample that does not tell the pool's classes does not tell what they held then
    for i in (0, 1):
        s = measured(ref(**GRID["full"]))
        assert O.fill(snap(s), cut, "SSD")["low"] == pytest.approx(0.84)
        del s[i]["state"]["pools"]["state"]["classes"]
        e = O.fill(snap(s), cut, "SSD")
        assert e["value"] is None and B in e["why"], i
    # two stores: the fill on n2 under a cut of B is not known
    fill = {
        "metric": "ssd_fill",
        "unit": O.SHARE,
        "scope": ("node", "n2"),
        "at_least": 0.49,
    }
    limits = per_drive(["n1"], 8) + [fill]
    for at in ((1,), (0, 1)):
        members = {"n1": snap(measured(ref()), "n1"), "n2": snap(held(at), "n2")}
        got = O.tune_cluster(members, controls=("demote",), limits=limits)
        assert decision(got)["outcome"] == "not enough evidence", at
        assert got["values"] == {}
    # ... and where n2's last sample does not tell the pool's classes at all
    for i in (0, 1):
        s = measured(ref())
        del s[i]["state"]["pools"]["state"]["classes"]
        members = {"n1": snap(measured(ref()), "n1"), "n2": snap(s, "n2")}
        got = O.tune_cluster(members, controls=("demote",), limits=limits)
        assert decision(got)["outcome"] == "not enough evidence", i
        assert got["values"] == {}


def one_thing_less(samples):
    """(what was taken away, the profile without it): one field of one class at one sample,
    one series of one page, one pool's `classes`, the state's `pools`, one other field of a
    state. Not a whole class record or pool entry: at the first sample that is a new class
    or pool."""
    for i, s in enumerate(samples):
        for series in s["page"]:
            t = copy.deepcopy(samples)
            del t[i]["page"][series]
            yield f"sample {i + 1}: page {series}", t
        for pool, entry in s["state"]["pools"].items():
            for tag, c in entry["classes"].items():
                for f in c:
                    t = copy.deepcopy(samples)
                    del t[i]["state"]["pools"][pool]["classes"][tag][f]
                    yield f"sample {i + 1}: {pool}.{tag}.{f}", t
            t = copy.deepcopy(samples)
            del t[i]["state"]["pools"][pool]["classes"]
            yield f"sample {i + 1}: the classes of {pool}", t
        for k in s["state"]:
            t = copy.deepcopy(samples)
            del t[i]["state"][k]
            yield f"sample {i + 1}: state {k}", t


def test_n5_taking_one_thing_away_never_makes_a_figure_more_certain():
    def one_end():
        s = moved_up(500, 0)
        del s[0]["page"][PROMOTED_BYTES]
        return s

    # a cut of B: the high end of the day's writes (bytes), which may not go down
    written = {
        "no bytes moved up": lambda: moved_up(500, 0),
        "bytes moved up at one end": one_end,
        "more bytes moved up": lambda: moved_up(500, 10**10),
        "fewer bytes than keys": lambda: moved_up(500, 64),
        "moves no class counts": lambda: moves_counted(middle(ref()), 0, 0, 500),
        "offloads no class counts": lambda: offloaded(
            middle(ref()), 90.5, 142.5, 194.5
        ),
    }
    worse = []
    for name, make in written.items():
        base = cut_of(before(make()), B)["high"]
        for what, t in one_thing_less(before(make())):
            e = cut_of(t, B)
            if e["value"] is not None and e["high"] < base - 1e6:
                worse.append((name, what, e["high"] / TB))
    # the reads a policy keeps: the low end (bytes a second), which may not go up; a figure
    # that is not known stays not known
    read = {
        "bytes on a tier the store does not have": (
            strange_tier,
            {f"{A}.demote": False},
        ),
        "reads and bytes on different tiers": (crossed, {f"{A}.demote": False}),
        "more accesses than reads and touches": (crowded, {f"{A}.retain_s": 128}),
        "bytes read and no read counted": (unread, {}),
    }
    for name, (make, settings) in read.items():
        base = reads_of(make(before(measured(ref()))), settings)
        for what, t in one_thing_less(make(before(measured(ref())))):
            e = reads_of(t, settings)
            if e["value"] is not None and (
                base["value"] is None or e["low"] > base["low"] + 1
            ):
                worse.append((name, what, e["low"] / 1e6))
    assert worse == []


# Series continuity, move sizes and configuration
EVICTED = EVICT.format("SSD")
TORN = ("lost", "lower", "replaced")


def labelled(series, **more):
    return series[:-1] + "".join(f',{k}="{v}"' for k, v in more.items()) + "}"


def backends(samples, series, kind, amount=11 * 10**9):
    """`series` is backend file0's on every page, with a second backend's beside it:
    "stable" (`amount` at every sample: it counted nothing in the profile), "reordered"
    (the same, its labels in another order on the last page), "lost" (not on the last
    page), "lower" (a count that started again there), "replaced" (file2's there instead),
    "new" (on the last page only); "single": no second backend."""
    for i, x in enumerate(samples):
        page, last = x["page"], i == len(samples) - 1
        page[labelled(series, backend="file0")] = page.pop(series)
        if (
            kind == "single"
            or (kind == "lost" and last)
            or (kind == "new" and not last)
        ):
            continue
        other = labelled(series, backend="file1")
        if kind == "reordered" and last:
            other = series.replace("{", '{backend="file1",')
        if kind == "replaced" and last:
            other = labelled(series, backend="file2")
        page[other] = amount // 11 if last and kind in ("lower", "replaced") else amount
    return samples


def test_p1_a_drive_whose_backends_series_are_torn_is_not_summed():
    def drive(kind):
        got = one(
            backends(moves_counted(ref(), 0, 0), WRITE, kind), 8, controls=("demote",)
        )
        return (
            decision(got)["limits"][0]["now"],
            decision(got)["outcome"],
            got["values"],
        )

    for kind in ("single", "stable", "reordered"):  # controls
        now, outcome, values = drive(kind)
        assert now["verdict"] == "over", kind
        assert now["estimate"]["high"] == pytest.approx(8.64 * TB), kind
        assert values == {f"{B}.demote": False}, kind
    for kind in TORN:
        now, outcome, values = drive(kind)
        assert now["verdict"] == "unresolved" and now["estimate"]["value"] is None, kind
        assert "file1" in now["estimate"]["why"], kind
        assert outcome == "not enough evidence" and values == {}, kind
    # control: a series that is new on the last page counts from nothing
    now, _, _ = drive("new")
    assert now["estimate"]["high"] == pytest.approx(9.5904 * TB)


def test_p1_a_cut_is_not_credited_on_counts_whose_series_are_torn():
    for series, amount in (
        (MOVES, 11 * 10**9),
        (OFFLOADED, 11 * 10**9),
        (FAILED, 1100),
        (SUCCEEDED, 1100),
        (PROMOTED_BYTES, 11 * 10**9),
    ):
        e = cut_of(backends(moves_counted(ref(), 0, 0), series, "stable", amount), B)
        assert e["low"] == e["high"] == pytest.approx(7.786 * TB), series  # control
        for kind in TORN:
            torn = backends(moves_counted(ref(), 0, 0), series, kind, amount)
            assert uncertain(torn), (series, kind)


def test_p1_whether_a_tier_is_short_of_room_is_not_read_from_torn_counts():
    cut = {f"{B}.demote": False}

    def full(series, kind, amount):
        s = backends(measured(ref(**GRID["full"])), series, kind, amount)
        snap = O.snapshot(s, protect=P, facts={SPENT: 0.0})
        return (
            snap["tiers"]["SSD"]["short"],
            O.reads(snap, cut),
            O.fill(snap, cut, "SSD"),
        )

    took = next(k for k in ref()[0]["page"] if "local_evict_total" in k)
    for series in (EVICTED, took):
        short, r, f = full(series, "stable", 110000)  # control
        assert (
            short is True
            and r["open_high"]
            and f["high"] == pytest.approx(0.9333, 1e-3)
        )
        for kind in TORN:
            short, r, f = full(series, kind, 110000)
            assert short is None, (series, kind)
            assert r["open_high"] and r["low"] == pytest.approx(13.1e6), (series, kind)
            assert f["low"] == pytest.approx(0.84), (series, kind)
            assert f["high"] == pytest.approx(0.9333, 1e-3), (series, kind)
    # a capacity gauge with a member that is not on the last page: no fill
    for word in ("capacity_used_bytes", "capacity_total_bytes"):
        gauge = next(k for k in ref()[0]["page"] if word in k and 'tier="SSD"' in k)

        def filled(kind):
            s = backends(measured(ref()), gauge, kind, 10**9)
            return O.fill(O.snapshot(s, protect=P, facts={SPENT: 0.0}), {}, "SSD")

        assert filled("stable")["value"] is not None, word
        for kind in ("lost", "replaced"):
            e = filled(kind)
            assert e["value"] is None and "file1" in e["why"], (word, kind)


def test_p1_tearing_any_series_of_the_page_never_makes_a_figure_more_certain():
    cut = {f"{B}.demote": False}

    def figures(samples):
        snap = O.snapshot(samples, protect=P, facts={SPENT: 0.0})
        return (
            O.ssd_writes(snap, {}),
            O.ssd_writes(snap, cut),
            O.reads(snap, cut),
            O.fill(snap, cut, "SSD"),
        )

    def room():
        return moves_counted(measured(ref()), 0, 0)

    def full():
        return moves_counted(measured(ref(**GRID["full"])), 0, 0)

    worse = []
    for name, make in (("room", room), ("full", full)):
        for series in sorted(make()[0]["page"]):
            counter = series.split("{")[0].endswith("_total")
            amount = 10**9 if not counter else 11 * 10**9 if "bytes" in series else 1100
            base = figures(backends(make(), series, "stable", amount))
            for kind in TORN if counter else ("lost", "replaced"):
                got = figures(backends(make(), series, kind, amount))
                for what, was, now in zip(
                    ("writes", "writes under the cut", "reads", "fill"), base, got
                ):
                    if now["value"] is None:
                        continue
                    # A missing series cannot improve the lower bound on reads
                    # or turn an open upper bound into a finite guarantee.
                    if (
                        was["value"] is None
                        or (
                            what != "reads"
                            and now["high"] < was["high"] - 1e-9 * abs(was["high"])
                        )
                        or (
                            what in ("reads", "fill") and now["low"] > was["low"] + 1e-9
                        )
                        or (was.get("open_high") and not now.get("open_high"))
                    ):
                        worse.append(
                            (name, series, kind, what, now["low"], now["high"])
                        )
    assert worse == []


def test_p2_a_class_whose_keys_and_bytes_moved_up_disagree_proves_nothing():
    def claimed(amount, page):
        """A counts no key moved up and `amount` bytes; the page counts `page` bytes."""
        s = moved_up(0, page)
        klass(s[-1], "20")["promoted_bytes"] += amount
        return s

    e = cut_of(claimed(0, 0), B)  # control: nothing moved up
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    assert one(claimed(0, 0), 8.0, controls=("demote",))["values"] == {
        f"{B}.demote": False
    }
    assert uncertain(claimed(5 * 10**9, 0))
    assert uncertain(claimed(5 * 10**9, 1))  # as before
    unpaged = claimed(5 * 10**9, 0)  # the page does not tell the bytes moved up
    for x in unpaged:
        del x["page"][PROMOTED_BYTES]
    assert uncertain(unpaged)
    keyless = claimed(5 * 10**9, 0)  # no class tells its keys moved up
    for x in keyless:
        for c in every_class(x):
            del c["promoted"]
    assert uncertain(keyless)


def kept_by(veto, form):
    """configured(), with what n2 keeps given as `form` makes it of the one name."""
    members = configured(False, "none")
    s = measured(ref())
    for x in s:
        table = x["state"]["pools"]["state"].setdefault("table", {})
        table.setdefault("rules", {})["30"] = dict(O.rules.RULE, weight=2)
    given = {"protect": form(B)} if veto == "protect" else {"chain": form("state")}
    members["n2"] = O.snapshot(s, name="n2", facts={SPENT: 0.0}, **given)
    return members


def test_p3_a_list_of_names_is_a_list_and_a_string_is_refused_not_split():
    limits = per_drive(["n1"], 8) + [reads_floor(("node", "n2"), 12)]
    for veto in ("protect", "chain"):
        # a single string: refused; nothing may be touched on n2
        members = kept_by(veto, str)
        n2 = members["n2"]
        assert not n2["usable"] and veto in n2["why"] and "list" in n2["why"], veto
        acts = O.shared_actions(O.cluster(members))
        assert acts and all(
            [c["settings"] for c in a["choices"]] == [{}] for a in acts
        ), veto
        got = O.tune_cluster(members, controls=("admit",), limits=limits)
        assert got["values"] == {} and got["tables"] == {}, veto
        assert decision(got)["outcome"] != "chosen", veto
        # controls: a list of the one name, in any of its forms
        for form in (lambda n: (n,), lambda n: [n], lambda n: {n}):
            members = kept_by(veto, form)
            assert members["n2"]["usable"], veto
            got = O.tune_cluster(members, controls=("admit",), limits=limits)
            assert decision(got)["outcome"] == "no policy fits", veto
            assert got["values"] == {} and got["tables"] == {}, veto


def test_p3_configuration_that_cannot_be_read_is_refused_and_does_not_raise():
    for field, given in (
        ("protect", 5),
        ("protect", ["umbp.state.1", 5]),
        ("chain", None),
        ("chain", "kv"),
        ("tiers", "SSD"),
        ("tiers", ("DRAM", 7)),
        ("weights", "no"),
        ("weights", None),
    ):
        snap = O.snapshot(
            measured(ref()), name="n2", facts={SPENT: 0.0}, **{field: given}
        )
        assert not snap["usable"] and field in snap["why"], (field, given)
        members = {
            "n1": O.snapshot(measured(ref()), name="n1", facts={SPENT: 0.0}),
            "n2": snap,
        }
        clu = O.cluster(members)
        assert O.kept(clu, {f"{B}.admit": False}), (field, given)  # kept there
        assert all(
            [c["settings"] for c in a["choices"]] == [{}] for a in O.shared_actions(clu)
        ), (field, given)
    # controls
    for controls in ("demote", "demote,admit", 5, None, ("demote", 3)):
        got = one(measured(ref()), 8.0, controls=controls)
        assert decision(got)["outcome"] == "cannot be asked", controls
        assert got["values"] == {} and "control" in " ".join(got["text"]), controls
        snap = O.snapshot(measured(ref()), protect=P, facts={SPENT: 0.0})
        for acts in (
            O.actions(snap, controls),
            O.shared_actions(O.cluster({"store": snap}), controls),
        ):
            assert all([c["settings"] for c in a["choices"]] == [{}] for a in acts)
    for controls in (("demote",), ["demote"], {"demote"}):
        got = one(measured(ref()), 8.0, controls=controls)
        assert got["values"] == {f"{B}.demote": False}, controls
    # An unknown control in a well-formed list offers no actions.
    got = one(measured(ref()), 8.0, controls=("demotes",))
    assert decision(got)["outcome"] == "no policy fits" and got["values"] == {}
    # Malformed cluster mappings are rejected.
    snap = O.snapshot(measured(ref()), protect=P, facts={SPENT: 0.0}, name="n1")
    cap = per_drive(["n1"], 8)
    for shape in (
        {"members": [snap]},
        {"members": {"n1": "x"}},
        {"devices": "d"},
        {"devices": ["d"]},
        {"facts": "x"},
    ):
        got = O.tune_cluster(
            shape.get("members", {"n1": snap}),
            controls=("demote",),
            limits=cap,
            **{k: v for k, v in shape.items() if k != "members"},
        )
        assert decision(got)["outcome"] == "cannot be asked", shape
        assert got["values"] == {} and got["tables"] == {}, shape
    bad = O.snapshot(measured(ref()), protect=P, facts="x")
    assert not bad["usable"] and "facts" in bad["why"]
    # the lists that refused a string already do, by the same rule
    snap = O.snapshot(measured(ref()), protect=P, facts={SPENT: 0.0}, name="n1")
    got = O.tune_cluster({"n1": snap}, controls=("demote",), expected="n1")
    assert decision(got)["outcome"] == "cannot be asked"
    got = O.tune_cluster(
        {"n1": snap},
        controls=("demote",),
        facts={BUDGET: 9.0},
        devices={"d": {"stores": "n1"}},
    )
    assert decision(got)["outcome"] == "not enough evidence" and got["values"] == {}


def capable(case, **n2):
    """Two stores under one policy with a rule for B in both tables. n2: B "held", holding
    nothing ("empty": `live: {}`) or not told ("absent"), and what snapshot() is told of
    n2 (`weights`, `tiers`)."""
    members = {}
    for n in ("n1", "n2"):
        s = measured(ref())
        for x in s:
            pool = x["state"]["pools"]["state"]
            pool.setdefault("table", {}).setdefault("rules", {})["30"] = dict(
                O.rules.RULE, weight=2
            )
            if n == "n2" and case == "absent":
                pool["classes"]["31"] = pool["classes"].pop("30")
            if n == "n2" and case == "empty":
                pool["classes"]["30"]["live"] = {}
        members[n] = O.snapshot(
            s, name=n, protect=P, facts={SPENT: 0.0}, **(n2 if n == "n2" else {})
        )
    return members


def rule_on_n2(got):
    tables = got["tables"] if isinstance(got["tables"], dict) else {}
    return tables.get("n2", {}).get("state", {}).get("rules", {}).get("30", {})


def weight_pays(clu):
    """A goal that only a weight for B raises: whether the choice is there, nothing else."""
    return [
        {
            "name": "gain",
            "unit": "u",
            "horizon": "-",
            "estimate": lambda values: {
                O.CLUSTER: O.est(float(f"{B}.weight" in values))
            },
        }
    ]


GAIN = [
    {"metric": "gain", "scope": O.CLUSTER, "more": True, "scale": 1.0, "weight": 1.0}
]


def test_p4_what_a_target_cannot_honour_is_not_offered_whatever_it_sampled():
    for case in ("held", "empty", "absent"):
        # weights
        for weights in (True, False):
            got = O.tune_cluster(
                capable(case, weights=weights),
                controls=("weight",),
                more_metrics=weight_pays,
                objectives=GAIN,
            )
            assert decision(got)["outcome"] == "chosen", (case, weights)
            if weights:  # control
                assert got["values"] == {f"{B}.weight": 16.0}, case
                assert rule_on_n2(got)["weight"] == 16.0, case
            else:
                assert got["values"] == {} and rule_on_n2(got) == {}, case
        # a tier below
        for tiers in (None, ("DRAM",)):
            members = capable(case, tiers=tiers)
            assert members["n2"]["usable"], (case, tiers)
            acts = {
                a["name"]: [c["settings"] for c in a["choices"]]
                for a in O.shared_actions(O.cluster(members), ("demote", "retain_s"))
            }
            got = O.tune_cluster(
                members, controls=("demote",), limits=per_drive(["n1"], 8)
            )
            if tiers is None:  # control
                assert {f"{B}.demote": False} in acts[B], case
                assert got["values"] == {f"{B}.demote": False}, case
                assert rule_on_n2(got)["demote"] is False, case
            else:
                assert acts[B] == [{}], case
                assert decision(got)["outcome"] == "no policy fits", case
                assert got["values"] == {} and got["tables"] == {}, case
    # a target that cannot be read still says what it cannot honour
    for weights in (True, False):
        members = capable("held")
        members["n2"] = O.snapshot(
            measured(ref())[:1],
            name="n2",
            protect=P,
            facts={SPENT: 0.0},
            weights=weights,
        )
        assert not members["n2"]["usable"]
        acts = {
            a["name"]: [c["settings"] for c in a["choices"]]
            for a in O.shared_actions(O.cluster(members), ("weight",))
        }
        assert ({f"{B}.weight": 16.0} in acts[B]) == weights, weights


def test_p4_a_table_is_checked_against_what_every_target_can_honour(monkeypatch):
    heavier = {f"{B}.weight": 16.0}
    members = capable("absent", weights=False)
    clu = O.cluster(members)
    why = O.barred(clu, heavier)
    assert len(why) == 1 and "n2" in why[0] and "weight" in why[0]
    assert O.barred(clu, {f"{B}.admit": False}) == [] and O.barred(clu, {}) == []
    assert O.barred(O.cluster(capable("absent")), heavier) == []
    with monkeypatch.context() as patch:
        patch.setattr(
            O,
            "shared_actions",
            lambda clu, controls=O.CONTROLS: O.actions(clu["members"]["n1"], controls),
        )
        got = O.tune_cluster(
            members, controls=("weight",), more_metrics=weight_pays, objectives=GAIN
        )
    assert decision(got)["outcome"] == "cannot be asked"
    assert got["values"] == {} and got["tables"] == {}
    assert any("n2" in t and "weight" in t for t in got["text"])


# Independent checks, tier order and control names
def nothing_up(claimed=False):
    """No key and no byte moved up, and the page counts none; `claimed`: A counts 5 GB
    moved up all the same, and no key."""
    s = moved_up(0, 0)
    if claimed:
        klass(s[-1], "20")["promoted_bytes"] += 5 * 10**9
    return s


def certain(samples, assumed=False):
    """A cut of B is certain (7.786 TB) and approved at 8 TB; `assumed`: with the note
    that says what an older store's reading takes for granted."""
    e = cut_of(copy.deepcopy(samples), B)
    got = one(copy.deepcopy(samples), 8.0, controls=("demote",))
    return (
        e["low"] == e["high"] == pytest.approx(7.786 * TB)
        and got["values"] == {f"{B}.demote": False}
        and ("takes every move for a class's" in (e.get("note") or "")) == assumed
    )


def without_moves(samples):
    for x in samples:
        del x["page"][SUCCEEDED]
    return samples


def without_keys_down(samples):
    for x in samples:
        for c in every_class(x):
            del c["demoted"]
    return samples


def half_told(samples, how):
    """A's `promoted_bytes` told at one end only ("first", "last": the sample it is missing
    from), or lower at the last sample than at the first ("reset")."""
    if how == "first":
        del klass(samples[0], "20")["promoted_bytes"]
    elif how == "last":
        del klass(samples[-1], "20")["promoted_bytes"]
    else:
        klass(samples[0], "20")["promoted_bytes"] = 6 * 10**9
    return samples


def test_q1_a_check_is_not_switched_off_by_evidence_another_check_lacks():
    # controls: nothing moved up, and the two older kinds of store
    assert certain(nothing_up())
    assert certain(without_moves(nothing_up()), assumed=True)
    assert certain(without_keys_down(nothing_up()), assumed=True)
    # A counts 5 GB moved up and no key: that is A's own pair, whatever else is told
    assert uncertain(nothing_up(True))
    assert uncertain(without_moves(nothing_up(True)))
    assert uncertain(without_keys_down(nothing_up(True)))
    for how in ("first", "last", "reset"):
        assert uncertain(half_told(nothing_up(True), how)), how
        # a pair told by half is a check that cannot be made, with nothing else to see
        assert uncertain(half_told(nothing_up(), how)), how
    # a sum that is not whole, where no class tells its keys moved down
    for claimed in (False, True):
        torn = without_keys_down(backends(nothing_up(claimed), SUCCEEDED, "lost", 1))
        assert uncertain(torn), claimed


def keyless_down():
    """B counts bytes moved down and no key; the page's count of moves agrees with the
    keys."""
    s = moves_counted(ref(), 0, 0)
    b0, b1 = klass(s[0], "30"), klass(s[-1], "30")
    s[-1]["page"][SUCCEEDED] -= b1["demoted"] - b0["demoted"]
    b1["demoted"] = b0["demoted"]
    return s


def few_offloaded():
    """Fewer bytes offloaded on the page than keys the classes count as moved down."""
    s = moves_counted(ref(), 0, 0)
    s[-1]["page"][OFFLOADED] = s[0]["page"][OFFLOADED] + 64
    return s


def test_q1_moves_down_are_checked_without_the_count_of_moves():
    for make in (keyless_down, few_offloaded):
        assert uncertain(make()), make  # as before
        assert uncertain(without_moves(make())), make

    # B holds nothing. Increasing its demotion count by 1,000 keys with no
    # corresponding bytes is inconsistent even when the page omits the count.
    def quiet(keys_too):
        s = ref()
        for x in s:
            b = klass(x, "30")
            del b["live"]
            b["demoted_bytes"] = klass(s[0], "30")["demoted_bytes"]
            if keys_too:
                b["demoted"] = klass(s[0], "30")["demoted"]
        for series in (MOVES, WRITE):
            s[-1]["page"][series] = s[0]["page"][series] + 90e9
        for f in ("reuse_by_idle", "reads_by_tier"):
            klass(s[-1], "30")[f] = copy.deepcopy(klass(s[0], "30")[f])
        return O.ssd_writes(
            O.snapshot(s, protect=P, facts={SPENT: 0.0}), {f"{A}.demote": False}
        )

    cut = quiet(keys_too=True)
    assert cut["low"] == cut["high"] == pytest.approx(5.214 * TB)
    cut = quiet(keys_too=False)
    assert cut["low"] == pytest.approx(5.214 * TB)
    assert cut["high"] == pytest.approx(7.776 * TB)
    assert "1000 keys and 0 bytes moved down" in cut["note"]


def test_q1_taking_a_kind_of_evidence_away_everywhere_clears_only_what_it_made():
    """One kind at a time: a field from every class, a series from every page. `own`: the
    kinds the contradiction itself is made of, which an older store does not have."""
    bases = (
        ("no key and 5 GB moved up", lambda: nothing_up(True), {"promoted_bytes"}),
        ("no bytes moved up for 500 keys", lambda: moved_up(500, 0), set()),
        ("more bytes moved up", lambda: moved_up(500, 10**10), set()),
        ("fewer bytes moved up than keys", lambda: moved_up(500, 64), set()),
        ("bytes moved down and no key", keyless_down, {"demoted"}),
        ("fewer bytes offloaded than keys", few_offloaded, {"demoted", OFFLOADED}),
        (
            "moves no class counts",
            lambda: moves_counted(middle(ref()), 0, 0, 500),
            {"demoted", SUCCEEDED},
        ),
        (
            "offloads no class counts",
            lambda: offloaded(middle(ref()), 90.5, 142.5, 194.5),
            {OFFLOADED},
        ),
    )
    worse = []
    for name, make, own in bases:
        base = cut_of(make(), B)["high"]
        kinds = sorted({f for s in make() for c in every_class(s) for f in c})
        kinds += sorted({k for s in make() for k in s["page"]})
        for kind in kinds:
            if kind in own:
                continue
            s = make()
            for x in s:
                x["page"].pop(kind, None)
                for c in every_class(x):
                    c.pop(kind, None)
            e = cut_of(s, B)
            if e["value"] is not None and e["high"] < base - 1e6:
                worse.append((name, kind, e["high"] / TB))
    assert worse == []


def hbm_over_dram(sparse=False):
    """The reference store with HBM over DRAM in place of DRAM over SSD (and no SSD to
    write to). `sparse`: no watermarks in the state, the classes telling fewer fields.
    """
    import json

    s = measured(ref())
    for x in s:
        del x["page"][WRITE]
    s = json.loads(
        json.dumps(s)
        .replace("DRAM", "HBM")
        .replace("SSD", "DRAM")
        .replace("dram", "hbm")
        .replace("ssd", "dram")
        .replace("umbp-server-1", "umbp-server-2")
    )
    if sparse:
        for x in s:
            del x["state"]["eviction_watermarks"]
            for c in every_class(x):
                for f in (
                    "touches",
                    "lost",
                    "lost_by_idle",
                    "declined",
                    "declined_bytes",
                    "refused",
                    "refused_bytes",
                    "mean_residency_s",
                ):
                    c.pop(f, None)
    return s


def test_q2_the_tiers_are_top_first_whatever_form_they_are_given_in():
    cut = {f"{B}.demote": False}
    limits = per_drive(["n1"], 8) + [reads_floor(("node", "n2"), 14)]
    n1 = O.snapshot(measured(ref()), name="n1", protect=P, facts={SPENT: 0.0})
    for tiers in (
        None,
        ("HBM", "DRAM"),
        ["HBM", "DRAM"],
        {"HBM", "DRAM"},
        frozenset({"HBM", "DRAM"}),
        {"DRAM", "HBM"},
    ):
        n2 = O.snapshot(hbm_over_dram(), name="n2", protect=P, tiers=tiers)
        assert n2["usable"] and n2["media"] == ("HBM", "DRAM"), tiers
        assert O.reads(n2, cut)["low"] == pytest.approx(13.1e6), tiers
        got = O.tune_cluster({"n1": n1, "n2": n2}, controls=("demote",), limits=limits)
        assert decision(got)["outcome"] == "no policy fits", tiers
        assert got["values"] == {} and got["tables"] == {}, tiers
    # a normal profile and a sparse one: every form of the same tiers reads the same
    for sparse in (False, True):
        seen = []
        for tiers in (
            ("HBM", "DRAM"),
            ["HBM", "DRAM"],
            {"HBM", "DRAM"},
            frozenset({"HBM", "DRAM"}),
        ):
            snap = O.snapshot(hbm_over_dram(sparse), name="n2", protect=P, tiers=tiers)
            assert snap["usable"], (sparse, tiers)
            r = O.reads(snap, cut)
            offered = sorted(
                _text(c["settings"])
                for a in O.actions(snap, ("demote", "retain_s"))
                if a["name"] == B
                for c in a["choices"]
            )
            seen.append((snap["media"], r["value"], r["low"], r["high"], offered))
        assert all(s == seen[0] for s in seen), (sparse, seen)
        assert seen[0][0] == ("HBM", "DRAM"), sparse


def _text(settings):
    return ";".join(f"{k}={settings[k]!r}" for k in sorted(settings))


def test_q2_tiers_named_twice_or_out_of_order_are_refused():
    for tiers in (
        ("HBM", "HBM"),
        ["HBM", "DRAM", "HBM"],
        {"HBM", "NVME"},
        ("DRAM", "HBM"),
        ["DRAM", "HBM"],
    ):
        snap = O.snapshot(hbm_over_dram(), name="n2", protect=P, tiers=tiers)
        assert not snap["usable"] and "tiers" in snap["why"], tiers
    for tiers in (("DRAM", "DRAM"), ("SSD", "DRAM")):
        members = capable("absent", tiers=tiers)
        assert not members["n2"]["usable"] and "tiers" in members["n2"]["why"], tiers
        got = O.tune_cluster(members, controls=("demote",), limits=per_drive(["n1"], 8))
        assert decision(got)["outcome"] != "chosen", tiers
        assert got["values"] == {} and got["tables"] == {}, tiers
    # controls: one tier, and two
    got = O.tune_cluster(
        capable("absent", tiers=("DRAM",)),
        controls=("demote",),
        limits=per_drive(["n1"], 8),
    )
    assert decision(got)["outcome"] == "no policy fits" and got["tables"] == {}
    got = O.tune_cluster(
        capable("absent", tiers=("DRAM", "SSD")),
        controls=("demote",),
        limits=per_drive(["n1"], 8),
    )
    assert (
        got["values"] == {f"{B}.demote": False} and rule_on_n2(got)["demote"] is False
    )


def test_q3_a_name_that_is_no_control_is_ignored_and_named():
    def named(got):
        return got["why"]["ignored_controls"], [
            t for t in got["text"] if "ignored" in t
        ]

    got = one(measured(ref()), 8.0, controls=("demotes",))
    assert decision(got)["outcome"] == "no policy fits" and got["values"] == {}
    ignored, said = named(got)
    assert ignored == ["demotes"] and len(said) == 1 and "demotes" in said[0]
    got = one(measured(ref()), 8.0, controls=("bogus", "demote", "bogus"))
    assert got["values"] == {f"{B}.demote": False}
    ignored, said = named(got)
    assert ignored == ["bogus"] and len(said) == 1 and "bogus" in said[0]
    assert (
        "demote," not in said[0].split("(")[0]
    )  # the name that is a control is not named
    snap = O.snapshot(measured(ref()), protect=P, facts={SPENT: 0.0})
    for acts in (
        O.actions(snap, ("bogus", "demote")),
        O.shared_actions(O.cluster({"store": snap}), ("bogus", "demote")),
    ):
        assert acts and all(a["ignored_controls"] == ["bogus"] for a in acts)
        assert any(
            {f"{B}.demote": False} in [c["settings"] for c in a["choices"]]
            for a in acts
        )
    assert O.unknown_controls(("bogus", "demote", "weights")) == ["bogus", "weights"]
    # controls: nothing to name
    for controls in (("demote",), (), O.CONTROLS):
        got = one(measured(ref()), 8.0, controls=controls)
        assert named(got) == ([], []), controls
        assert all("ignored_controls" not in a for a in O.actions(snap, controls))


# Minimum number of successful moves
def succeeded(samples, moves, at=-1):
    """The page's count of moves that succeeded goes up by `moves` in the interval that
    ends at sample `at`."""
    samples[at]["page"][SUCCEEDED] = samples[at - 1]["page"][SUCCEEDED] + moves
    return samples


def test_v1_v2_v3_the_count_of_moves_has_a_floor_where_it_cannot_be_reconciled():
    # controls: aligned with everything told; the older store's reading; nothing moved up
    assert certain(moved_up(500, 5 * 10**9))
    assert certain(without_keys_down(moved_up(500, 5 * 10**9)), assumed=True)
    assert certain(nothing_up())
    # no class tells its keys moved down. A counts 500 keys moved up and four classes
    # count bytes moved down: at least 504 moves succeeded
    for moves in (0, 499, 500, 503):
        s = succeeded(without_keys_down(moved_up(500, 5 * 10**9)), moves)
        assert uncertain(s), moves
    s = succeeded(without_keys_down(moved_up(500, 5 * 10**9)), 504)
    assert certain(s, assumed=True)  # a floor, not a reconciliation
    # no key moved up: one move down for each of the four classes
    for moves in (0, 3):
        assert uncertain(succeeded(without_keys_down(nothing_up()), moves)), moves
    assert certain(succeeded(without_keys_down(nothing_up()), 4), assumed=True)


def test_v4_the_payload_offloaded_has_the_same_floor_in_bytes():
    def offloaded_by(amount):
        s = without_keys_down(moved_up(500, 5 * 10**9))
        s[-1]["page"][OFFLOADED] = s[0]["page"][OFFLOADED] + amount
        return s

    for amount in (0, 3):  # four moves down are at least four bytes of payload
        assert uncertain(offloaded_by(amount)), amount
    # Four offloaded bytes and 500 promoted keys could account for at
    # most 504 moves, well below the reported 10,500.
    assert uncertain(offloaded_by(4))
    # the aligned control: 4 bytes, 500 keys moved up, 504 moves (W2)
    assert certain(succeeded(offloaded_by(4), 504), assumed=True)


def test_v5_v6_an_interval_under_its_floor_is_unproved_and_the_next_one_stands():
    def flat(i, keys_down=False):
        """Three samples; the count of moves does not go up in interval `i` (0: in none)."""
        s = moves_counted(middle(ref()), 0, 0, 0)
        if not keys_down:
            without_keys_down(s)
        if i:
            delta = s[i]["page"][SUCCEEDED] - s[i - 1]["page"][SUCCEEDED]
            for x in s[i:]:
                x["page"][SUCCEEDED] -= delta
        return s

    assert certain(flat(0), assumed=True)  # control
    for i in (1, 2):
        e = cut_of(flat(i), B)
        assert e["high"] == pytest.approx(8.213 * TB), i  # the other interval's share
        assert e["low"] == pytest.approx(7.786 * TB), i
        # Protect A so only B can stop demoting.
        got = O.tune(
            flat(i),
            protect=P + (A,),
            facts={SPENT: 0.0, BUDGET: 8.0},
            controls=("demote",),
        )
        assert decision(got)["outcome"] == "not enough evidence", i
        assert got["values"] == {}, i

    # Freeze the middle count at the initial value while retaining both endpoints.
    def middle_flat(keys_down):
        s = moves_counted(middle(ref()), 0, 0, 0)
        s[1]["page"][SUCCEEDED] = s[0]["page"][SUCCEEDED]
        return s if keys_down else without_keys_down(s)

    for keys_down, tb in ((False, 8.213), (True, 8.64)):
        assert cut_of(middle_flat(keys_down), B)["high"] == pytest.approx(tb * TB)
        got = O.tune(
            middle_flat(keys_down),
            protect=P + (A,),
            facts={SPENT: 0.0, BUDGET: 8.0},
            controls=("demote",),
        )
        assert decision(got)["outcome"] != "chosen" and got["values"] == {}, keys_down


def test_v7_v8_the_floor_needs_a_count_of_moves_and_nothing_else_from_the_page():
    def unpaged(series, moves=None):
        s = without_keys_down(moves_counted(ref(), 0, 0))
        if moves is not None:
            succeeded(s, moves)
        for x in s:
            del x["page"][series]
        return s

    # no bytes offloaded on any page: the classes' own bytes are enough for the floor
    assert uncertain(unpaged(OFFLOADED, 0))
    assert uncertain(unpaged(OFFLOADED, 3))
    assert certain(unpaged(OFFLOADED), assumed=True)  # control: the count as it was
    # controls of the older kinds: no count of moves on any page has no floor to meet
    assert certain(unpaged(SUCCEEDED), assumed=True)
    assert certain(without_moves(moves_counted(ref(), 0, 0)), assumed=True)


def test_v9_a_class_with_keys_moved_down_and_no_bytes_stays_a_contradiction():
    def quiet(keys):
        """J1's control with B counting `keys` keys moved down and no bytes."""
        s = ref()
        first, last = klass(s[0], "30"), klass(s[-1], "30")
        for x in s:
            del klass(x, "30")["live"]
        for f in ("demoted_bytes", "reuse_by_idle", "reads_by_tier"):
            last[f] = copy.deepcopy(first[f])
        last["demoted"] = first["demoted"] + keys
        for series in (WRITE, MOVES):
            s[-1]["page"][series] = s[0]["page"][series] + 90 * 10**9
        return s

    e = cut_of(quiet(0), A)
    assert e["low"] == e["high"] == pytest.approx(5.214 * TB)
    assert one(quiet(0), 6.5, controls=("demote",))["values"] == {f"{A}.demote": False}
    for keys in (1, 1000):
        e = cut_of(quiet(keys), A)
        assert e["low"] == pytest.approx(5.214 * TB), keys
        assert e["high"] == pytest.approx(7.776 * TB), keys
        got = one(quiet(keys), 6.5, controls=("demote",))
        assert decision(got)["outcome"] == "not enough evidence", keys
        assert got["values"] == {}, keys


def test_v5_where_only_the_cut_of_b_is_on_offer_and_where_a_is_too():
    """One valid interval supports a cut of A at 7.359 TB. Without A,
    stopping B alone cannot establish compliance with the 8 TB limit.
    """

    def flat(i):
        s = without_keys_down(moves_counted(middle(ref()), 0, 0, 0))
        delta = s[i]["page"][SUCCEEDED] - s[i - 1]["page"][SUCCEEDED]
        for x in s[i:]:
            x["page"][SUCCEEDED] -= delta
        return s

    for i in (1, 2):
        # only B's moves may stop: its cut is credited with one interval of two
        got = O.tune(
            flat(i),
            protect=P + (A,),
            facts={SPENT: 0.0, BUDGET: 8.0},
            controls=("demote",),
        )
        assert decision(got)["outcome"] == "not enough evidence", i
        assert got["values"] == {}, i
        # A's may stop too: the interval that holds is enough for A's cut
        e = cut_of(flat(i), A)
        assert e["high"] == pytest.approx(7.359 * TB) and e["high"] < 8 * TB, i
        got = one(flat(i), 8.0, controls=("demote",))
        assert got["values"] == {f"{A}.demote": False}, i


# Maximum number of moves attributable to the classes
def paid(keys_up, payload=4, moves=None):
    """No class tells its keys moved down. `keys_up` keys moved up (10 MB each, the page's
    bytes agreeing); `payload` bytes offloaded on the page; `moves`: the page's count of
    moves that succeeded in the interval (None: as the store counted them, every move).
    """
    s = without_keys_down(moved_up(keys_up, keys_up * 10**7))
    s[-1]["page"][OFFLOADED] = s[0]["page"][OFFLOADED] + payload
    return s if moves is None else succeeded(s, moves)


def test_w1_w2_w3_w4_the_count_of_moves_has_a_ceiling_as_well():
    # W1 claims 10,500 moves on four offloaded bytes and 500 promotions.
    assert uncertain(paid(500))
    assert uncertain(paid(0))  # 10,000 on 4 bytes
    # W2: the aligned controls
    assert certain(paid(500, moves=504), assumed=True)
    assert certain(paid(0, moves=4), assumed=True)
    # W3: one move either side
    for keys_up, moves in ((500, 503), (500, 505), (0, 3), (0, 5), (0, 10000)):
        assert uncertain(paid(keys_up, moves=moves)), (keys_up, moves)
    # W4: 5 GB of payload moved up carry the 500 keys moved up, not a fifth move down
    assert uncertain(paid(500, moves=600))


def test_w5_w6_a_bound_that_is_not_told_is_not_used():
    # W5: no count of moves on any page: the older store's reading
    for keys_up in (0, 500):
        assert certain(
            without_moves(paid(keys_up, payload=10**11)), assumed=True
        ), keys_up
        # no bytes offloaded on any page: the classes' capacity is the ceiling
        s = without_keys_down(moved_up(keys_up, keys_up * 10**7))
        for x in s:
            del x["page"][OFFLOADED]
        assert certain(s, assumed=True), keys_up

    # W6: ... and it is one: more moves than bytes of capacity the classes count
    def unpaged(over):
        s = without_keys_down(nothing_up())
        total = sum(c["demoted_bytes"] for c in every_class(s[-1])) - sum(
            c["demoted_bytes"] for c in every_class(s[0])
        )
        for x in s:
            del x["page"][OFFLOADED]
        return succeeded(s, total + over)

    assert certain(unpaged(0), assumed=True)  # as many moves as bytes: not refuted
    assert uncertain(unpaged(1))


def test_w7_each_interval_has_its_own_payload():
    def split(first):
        """Three samples, 5,000 moves in each interval, 10,000 bytes of payload offloaded
        in all: `first` of them in the first interval."""
        s = without_keys_down(moves_counted(middle(ref()), 0, 0, 0))
        base = s[0]["page"][OFFLOADED]
        s[1]["page"][OFFLOADED], s[2]["page"][OFFLOADED] = base + first, base + 10000
        return s

    def only_b(samples):
        got = O.tune(
            samples,
            protect=P + (A,),
            facts={SPENT: 0.0, BUDGET: 8.0},
            controls=("demote",),
        )
        return decision(got)["outcome"], got["values"]

    s = split(5000)  # the fixture: 5,000 moves an interval
    moves = [b["page"][SUCCEEDED] - a["page"][SUCCEEDED] for a, b in zip(s, s[1:])]
    assert moves == [5000, 5000]
    e = cut_of(split(5000), B)
    assert e["low"] == e["high"] == pytest.approx(7.786 * TB)
    assert only_b(split(5000)) == ("chosen", {f"{B}.demote": False})
    for first in (4999, 5001):  # one interval has more moves than payload, either one
        e = cut_of(split(first), B)
        assert e["high"] == pytest.approx(8.213 * TB), first
        assert e["low"] == pytest.approx(7.786 * TB), first
        assert only_b(split(first)) == ("not enough evidence", {}), first


def test_w8_w9_what_must_not_move_and_a_store_that_tells_nothing_of_moves_up():
    # W8: controls
    assert certain(moved_up(500, 5 * 10**9))
    assert certain(without_keys_down(moved_up(500, 5 * 10**9)), assumed=True)
    e = cut_of(moves_counted(middle(ref()), 0, 0, 500), B)
    assert e["high"] == pytest.approx(8.213 * TB)
    assert "500 moves succeeded in an interval that no class counts" in e["note"]

    # W9: no class tells keys or bytes moved up, and the page no bytes moved up
    def silent_up(samples):
        for x in samples:
            x["page"].pop(PROMOTED_BYTES, None)
            for c in every_class(x):
                c.pop("promoted", None)
                c.pop("promoted_bytes", None)
        return samples

    assert certain(
        silent_up(without_keys_down(moves_counted(ref(), 0, 0))), assumed=True
    )
    assert certain(silent_up(paid(0, moves=4)), assumed=True)
    assert uncertain(silent_up(paid(0, moves=5)))
