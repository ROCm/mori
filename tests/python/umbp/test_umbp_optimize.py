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
"""Single-store policy selection by cache read rate under an SSD write budget."""

import copy
import itertools
import math

import pytest

from mori.umbp_tuning import optimize, rules

MB, GB, TB = 10**6, 10**9, 10**12
KEY = 10 * MB
EDGES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
A, B = "umbp.state.20", "umbp.state.30"
PROTECTED = ("umbp.state.1",)

BUDGET = "umbp.ssd_write_budget_tb_per_day"
SPENT = "umbp.ssd_write_spent_bytes"
LEFT = "umbp.ssd_write_left_s"
OTHER_RATE = "umbp.ssd_write_other_bytes_per_s"
OTHER_SPENT = "umbp.ssd_write_other_spent_bytes"

WRITE = 'mori_umbp_backend_medium_bytes_total{tier="SSD",event="device_write"}'
MOVES = 'mori_umbp_client_tier_move_write_bytes_total{medium="SSD"}'
FAILED = 'mori_umbp_client_tier_transitions_total{outcome="failed"}'
SUCCEEDED = 'mori_umbp_client_tier_transitions_total{outcome="succeeded"}'
OFFLOADED = 'mori_umbp_client_tier_offloaded_bytes_total{node="store"}'
PROMOTED = 'mori_umbp_client_tier_promoted_bytes_total{node="store"}'
EVICTIONS = 'mori_umbp_client_local_evict_total{event="key"}'


def idle(**at):
    """reuse_by_idle / lost_by_idle with `count` at the bucket whose upper edge is the name's
    number of seconds: idle(s512=40) is 40 keys asked for again after 256 to 512 s."""
    out = [0] * rules.IDLE_BUCKETS
    for name, count in at.items():
        out[EDGES.index(int(name[1:]))] = count
    return out


def profile(*, full=False, a=400, b=200, read_size=KEY, times=(0, 1000)):
    """10 keys/s of 10 MB each. Every key leaving DRAM is demoted once.

    The 30 GB SSD is half full or under eviction pressure. In the latter case
    the store sees 350 chain keys again in the (256, 512] second idle bucket.
    a and b count reads served from SSD per 1,000 seconds.
    """
    # Pool, tag, keys arriving per second, DRAM reads, SSD reads.
    workload = [
        ("kv", "0", 1, 500, 0),
        ("state", "1", 5, 400, 0),
        ("state", "20", 3, 0, a),
        ("state", "30", 1, 10, b),
    ]
    used = {"DRAM": 950, "SSD": 3000 if full else 1500}
    samples = []
    for t in times:
        pools = {}
        for pool, tag, rate, early, late in workload:
            held = {tier: n * rate // 10 for tier, n in used.items()}
            put = (1000 + t) * rate
            moved = put - held["DRAM"]
            dram, ssd = early * t // 1000, late * t // 1000
            lost = 350 * t // 1000 if full and pool == "kv" else 0
            entry = pools.setdefault(pool, {"table": {"version": 0}, "classes": {}})
            entry["classes"][tag] = {
                "declared": put,
                "admitted": put,
                "admitted_bytes": put * KEY,
                "demoted": moved,
                "demoted_bytes": moved * KEY,
                "promoted": 0,
                "promoted_bytes": 0,
                "reads": dram + ssd,
                "touches": 0,
                "reads_by_tier": {"DRAM": dram, "SSD": ssd},
                "read_bytes": (dram + ssd) * read_size,
                "read_bytes_by_tier": {
                    "DRAM": dram * read_size,
                    "SSD": ssd * read_size,
                },
                "reuse_by_idle": idle(s128=dram, s256=ssd),
                "mean_residency_s": sum(held.values()) / rate,
                "live": {
                    tier: {"keys": n, "bytes": n * KEY} for tier, n in held.items()
                },
                "lost": lost,
                "lost_by_idle": idle(s512=lost),
            }
        moved = (1000 + t) * 10 - used["DRAM"]
        page = {
            WRITE: moved * KEY,
            MOVES: moved * KEY,
            FAILED: 0,
            SUCCEEDED: moved,
            OFFLOADED: moved * KEY,
            PROMOTED: 0,
            EVICTIONS: moved + (4 * t if full else 0),
        }
        for tier, cap in (("DRAM", 10), ("SSD", 30)):
            label = f'{{tier="{tier}",node="store"}}'
            page["mori_umbp_client_capacity_total_bytes" + label] = cap * GB
            page["mori_umbp_client_capacity_used_bytes" + label] = used[tier] * KEY
            page[
                f'mori_umbp_backend_ops_total{{tier="{tier}",op="evict",status="ok"}}'
            ] = (moved if tier == "DRAM" else moved - used["SSD"])
        state = {
            "idle_bucket_upper_s": EDGES.copy(),
            "started_unix_s": 1_000_000,
            "now_unix_s": 1_001_000 + t,
            "pools": pools,
            "eviction_watermarks": {
                tier.lower(): {"tier": tier, "high": 0.95, "low": 0.9} for tier in used
            },
        }
        samples.append({"t": t, "state": state, "page": page})
    return samples


def tune(
    samples, budget=None, *, spent=0, controls=("demote",), protect=PROTECTED, **kwargs
):
    facts = {SPENT: spent}
    if budget is not None:
        facts[BUDGET] = budget
    return optimize.tune(
        samples, facts=facts, protect=protect, controls=controls, **kwargs
    )


def decision(result):
    return result["why"]["decision"]


def assert_insufficient(result):
    assert decision(result)["outcome"] == "not enough evidence"
    assert result["values"] == result["tables"] == {}


@pytest.mark.parametrize(
    "budget, stopped, reads, writes",
    [
        (9, (), 15.1, 8.640),
        (8, (B,), 13.1, 7.786),
        (6.5, (A,), 11.1, 6.078),
        (5.5, (A, B), 9.1, 5.224),
    ],
)
def test_spare_capacity(budget, stopped, reads, writes):
    """With room to spare, favor the fewest lost reads that fit the budget."""
    result = tune(profile(), budget)
    d = decision(result)
    assert d["outcome"] == "chosen"
    assert d["search"] == {"kind": "all", "tried": 4, "of": 4}
    assert result["values"] == {f"{name}.demote": False for name in stopped}
    assert d["score"] == pytest.approx({"now": 15.1, "chosen": reads})
    assert d["metrics"][0]["chosen"]["recovered"] == 0
    assert d["limits"][0]["chosen"]["estimate"]["high"] == pytest.approx(writes * TB)


@pytest.mark.parametrize("read_size", [KEY, 4 * MB])
def test_recovery_changes_the_winner_under_pressure(read_size):
    """The PR example. A frees 30% of SSD space, B only 10%."""
    samples = profile(full=True, read_size=read_size)
    result = tune(samples, 8)
    assert result["values"] == {f"{A}.demote": False}
    d = decision(result)
    reads = d["metrics"][0]["chosen"]
    assert reads["retained"] == 1110 * read_size / 1000
    assert reads["recovered"] == 350 * read_size / 1000
    assert d["score"]["chosen"] == pytest.approx(14.6 * read_size / KEY)
    assert d["limits"][0]["chosen"]["estimate"]["high"] == 6.078 * TB

    # With A fixed, B only extends the stay from 395 to 428.33 seconds.
    other = tune(samples, 8, protect=PROTECTED + (A,))
    assert other["values"] == {f"{B}.demote": False}
    reach = 95 + 300 / 0.9
    fraction = math.log(reach / 395) / math.log(512 / 395)
    assert decision(other)["score"]["chosen"] == pytest.approx(
        (13.1 + 3.5 * fraction) * read_size / KEY
    )


def test_full_capacity_alone_does_not_earn_recovery():
    samples = profile(full=True)
    for sample in samples:
        sample["page"][EVICTIONS] = sample["page"][SUCCEEDED]  # DRAM evictions only
    assert tune(samples, 8)["values"] == {f"{B}.demote": False}


def test_recovery_uses_live_key_size_when_no_reads_succeed():
    samples = profile(full=True)
    for sample in samples:
        for pool in sample["state"]["pools"].values():
            for row in pool["classes"].values():
                row.update(
                    reads=0,
                    read_bytes=0,
                    reads_by_tier={},
                    read_bytes_by_tier={},
                    reuse_by_idle=idle(),
                )
    result = tune(samples)
    assert result["values"] == {f"{A}.demote": False}
    reads = decision(result)["metrics"][0]["chosen"]
    assert reads["retained"] == 0 and reads["recovered"] == 350 * KEY / 1000
    assert "live" in reads["proxy"]
    for sample in samples:
        sample["state"]["pools"]["kv"]["classes"]["0"]["live"] = {}
    assert decision(tune(samples))["score"]["chosen"] == 0


def test_legacy_profiles_flag_reads_estimated_from_key_size():
    samples = profile()
    for sample in samples:
        for pool in sample["state"]["pools"].values():
            for row in pool["classes"].values():
                for field in ("read_bytes", "read_bytes_by_tier", "reads", "touches"):
                    del row[field]
    d = decision(tune(samples, 8))
    assert d["metrics"][0]["chosen"]["proxy"]
    assert d["score"]["chosen"] == pytest.approx(13.1)


def test_chain_protected_and_young_classes_are_fixed():
    samples = profile()
    for sample in samples:
        # B has only 1,000 seconds of observed history.
        sample["state"]["pools"]["state"]["classes"]["30"]["mean_residency_s"] = 1200
    result = tune(samples, 8)
    assert result["values"] == {f"{A}.demote": False}
    # Only A may change its weight. The existing policy wins the tie.
    d = decision(tune(samples, controls=("weight",)))
    assert d["search"]["of"] == len(optimize.WEIGHTS)
    assert d["outcome"] == "chosen" and d["settings"] == {}


@pytest.mark.parametrize("field", ["admit", "demote"])
def test_chain_conflict_uses_the_effective_rule(field):
    samples = profile()
    for sample in samples:
        sample["state"]["pools"]["kv"]["table"]["default"] = {field: False}
    result = tune(samples, 8)
    assert_insufficient(result)
    assert not result["items"] and "umbp.kv.0" in decision(result)["gaps"][0]
    for sample in samples:
        sample["state"]["pools"]["kv"]["table"]["rules"] = {"0": {field: True}}
    assert tune(samples, 8)["values"] == {f"{B}.demote": False}


@pytest.mark.parametrize("tiers", [None, ("DRAM", "SSD")])
def test_three_tiers_cannot_be_scored_as_two(tiers):
    samples = profile()
    for sample in samples:
        sample["state"]["eviction_watermarks"]["hbm"] = {
            "tier": "HBM",
            "high": 0.95,
            "low": 0.9,
        }
    result = tune(samples, 8, tiers=tiers)
    assert_insufficient(result)
    assert not result["items"] and "two tiers" in decision(result)["gaps"][0]


def test_ssd_only_eviction_ignores_weights():
    samples = profile(full=True)
    for sample in samples:
        del sample["state"]["eviction_watermarks"]["dram"]
        for pool in sample["state"]["pools"].values():
            for row in pool["classes"].values():
                del row["live"]["DRAM"]
                row["reads_by_tier"] = {"SSD": row["reads"]}
                row["read_bytes_by_tier"] = {"SSD": row["read_bytes"]}
                row["demoted"] = row["demoted_bytes"] = 0
    result = tune(samples, controls=("weight",))
    assert decision(result)["outcome"] == "chosen"
    assert result["values"] == {} and not result["items"]
    snap = optimize.snapshot(samples)
    assert optimize.reads(snap, {f"{A}.weight": 16})["value"] is None
    assert tune(samples, controls=("admit",))["items"]


@pytest.mark.parametrize(
    "counts", [(1000, 1100, 11000), (1000, 11000, 11100), (1000,) * 3]
)
def test_observed_class_age_survives_demand_steps_and_idle(counts):
    samples = profile(times=(0, 500, 1000))
    for sample, count in zip(samples, counts):
        row = sample["state"]["pools"]["state"]["classes"]["30"]
        row["admitted"] = row["admitted_bytes"] = 0  # Entered by retagging.
        row["declared"] = count
        row["mean_residency_s"] = 1000
    row = optimize.snapshot(samples)["classes"][B]
    assert row["age"] == 1000 and row["fixed"] is None


@pytest.mark.parametrize("legacy", [True, False])
def test_class_age_starts_at_first_positive_observation(legacy):
    samples = profile(times=(0, 860, 1000))
    del samples[0]["state"]["pools"]["state"]["classes"]["30"]
    if legacy:
        for sample in samples[1:]:
            del sample["state"]["pools"]["state"]["classes"]["30"]["declared"]
    row = optimize.snapshot(samples)["classes"][B]
    assert row["age"] == 140 and row["fixed"] == optimize.YOUNG


@pytest.mark.parametrize("value", [0, None, -1])
def test_invalid_or_reset_declaration_count_blocks_the_class(value):
    samples = profile()
    samples[-1]["state"]["pools"]["state"]["classes"]["30"]["declared"] = value
    row = optimize.snapshot(samples)["classes"][B]
    assert row["age"] is None and row["fixed"] == optimize.NO_AGE


def test_all_controls_export_a_table_without_changing_the_profile():
    samples = profile(full=True)
    for sample in samples:
        sample["state"]["pools"]["state"]["table"]["rules"] = {
            "1": {"promote": "never"}
        }
    before = copy.deepcopy(samples)
    result = optimize.tune(samples, protect=PROTECTED, facts={SPENT: 0, BUDGET: 8})
    assert result["values"] == {f"{A}.retain_s": 256, f"{B}.demote": False}
    assert set(result["tables"]) == {"state"}
    rules = result["tables"]["state"]["rules"]
    assert rules["1"]["promote"] == "never"
    assert rules["20"]["retain_s"] == 256
    assert rules["30"]["demote"] is False
    assert samples == before


def test_exhaustive_search_matches_independent_costs():
    """Check all four demotion policies on 600 combinations, including ties."""
    counts = (0, 10, 200, 400, 499)
    budgets = (None, 0, 5.224, 5.5, 6.5, 8, 8.64, 11)
    for a, b, spent, budget in itertools.product(
        counts, counts, (0, 214 * GB, 2 * TB), budgets
    ):
        result = tune(profile(a=a, b=b), budget, spent=spent)
        d = decision(result)
        feasible = []
        for stop_a, stop_b in itertools.product((False, True), repeat=2):
            rate = (100 - 30 * stop_a - 10 * stop_b) * MB
            projected = spent + 100 * GB + 85_400 * rate
            if budget is None or projected <= budget * TB:
                stopped = tuple(key for key, off in ((A, stop_a), (B, stop_b)) if off)
                feasible.append((a * stop_a + b * stop_b, len(stopped), stopped))
        if not feasible:
            assert d["outcome"] == "no policy fits"
            assert result["values"] == result["tables"] == {}
            continue
        lost, _, stopped = min(feasible)
        assert d["outcome"] == "chosen"
        assert result["values"] == {f"{key}.demote": False for key in stopped}
        assert d["score"]["chosen"] == pytest.approx(9.1 + (a + b - lost) / 100)


@pytest.mark.parametrize("controls", [("admit", "demote"), ("demote", "admit")])
def test_tie_keeps_current_policy_then_prefers_the_milder_change(controls):
    samples = profile(a=0, b=0)
    current = tune(samples, controls=controls)
    assert current["values"] == current["tables"] == {}
    assert decision(current)["limits"] == []
    assert tune(samples, 8, controls=controls)["values"] == {f"{A}.demote": False}


def test_bounded_search_reports_incomplete_coverage():
    for budget in (5, 8):
        result = optimize.tune(
            profile(), protect=PROTECTED, facts={SPENT: 0, BUDGET: budget}, most=16
        )
        d = decision(result)
        assert d["search"]["kind"] == "bounded"
        assert d["search"]["tried"] < d["search"]["of"]
        if budget == 5:
            assert d["outcome"] == "search ended"
            assert result["values"] == result["tables"] == {}
        else:
            assert d["outcome"] == "chosen"
            assert d["limits"][0]["chosen"]["estimate"]["high"] <= budget * TB


@pytest.mark.parametrize("extra, expected", [(0, B), (1, A)])
def test_other_writers_count_down_to_the_last_byte(extra, expected):
    # 300 GB already spent + 100 GB in the profile + 80,000 s at 95 MB/s = 8 TB.
    facts = {
        BUDGET: 8,
        SPENT: 100 * GB,
        LEFT: 80_000,
        OTHER_RATE: 5 * MB,
        OTHER_SPENT: 200 * GB + extra,
    }
    result = optimize.tune(
        profile(), facts=facts, protect=PROTECTED, controls=("demote",)
    )
    assert result["values"] == {f"{expected}.demote": False}
    limit = decision(result)["limits"][0]["chosen"]
    assert limit["verdict"] == "within"
    assert limit["estimate"]["high"] == (8 * TB if extra == 0 else 6.4 * TB + 1)


def test_inferred_retention_savings_cannot_certify_the_budget():
    # A mean stay of 95 s does not prove individual keys will be idle for 32 s.
    assert_insufficient(tune(profile(a=0), 6.5, controls=("retain_s",)))


def test_rounded_move_counters_cannot_overstate_guaranteed_savings():
    samples = profile()
    # If moves wrote 95 GB for 100 GB of pages, B might only save 5 of its
    # 10 GB. The resulting 8.213 TB/day upper projection exceeds the budget.
    samples[-1]["page"][MOVES] -= 5 * GB
    assert_insufficient(tune(samples, 8, protect=PROTECTED + (A,)))


def test_missing_write_counter_only_blocks_a_budgeted_recommendation():
    samples = profile()
    del samples[-1]["page"][WRITE]
    assert_insufficient(tune(samples, 8))
    unbounded = decision(tune(samples))
    assert unbounded["outcome"] == "chosen"
    assert unbounded["score"]["chosen"] == pytest.approx(15.1)


@pytest.mark.parametrize(
    "facts", [{}, {SPENT: 0, OTHER_RATE: 10}, {SPENT: 0, OTHER_SPENT: 1}]
)
def test_missing_spend_or_other_writer_facts_prevent_a_budgeted_choice(facts):
    result = optimize.tune(profile(), protect=PROTECTED, facts={BUDGET: 8, **facts})
    assert_insufficient(result)


@pytest.mark.parametrize(
    "metric,delta",
    [
        (FAILED, 1),
        (MOVES, GB),
        (SUCCEEDED, 1),
        (SUCCEEDED, -1),
        (OFFLOADED, GB),
        (PROMOTED, GB),
    ],
)
def test_unattributed_moves_cannot_prove_write_savings(metric, delta):
    samples = profile()
    samples[-1]["page"][metric] += delta
    assert_insufficient(tune(samples, 8))


@pytest.mark.parametrize(
    "metric", [WRITE, MOVES, SUCCEEDED, FAILED, OFFLOADED, PROMOTED]
)
def test_counter_gap_invalidates_write_savings(metric):
    samples = profile(times=(0, 500, 1000))
    del samples[1]["page"][metric]
    result = tune(samples, 8)
    assert_insufficient(result)
    assert decision(result)["gaps"]


def test_unknown_tier_split_explains_why_no_change_was_chosen():
    samples = profile()
    del samples[-1]["state"]["pools"]["state"]["classes"]["30"]["read_bytes_by_tier"]
    result = tune(samples, 8, protect=PROTECTED + (A,))
    assert_insufficient(result)
    assert any(B in reason and "tier" in reason for reason in decision(result)["gaps"])


@pytest.mark.parametrize("metric", [WRITE, MOVES])
def test_apparently_monotone_totals_cannot_hide_a_counter_reset(metric):
    samples = profile(times=(0, 500, 1000))
    assert tune(samples, 8)["values"] == {f"{B}.demote": False}
    samples[1]["page"][metric] = 0
    assert_insufficient(tune(samples, 8))


def test_counters_from_different_backends_cannot_be_subtracted():
    samples = profile()
    for i, sample in enumerate(samples):
        page = sample["page"]
        page[WRITE[:-1] + f',backend="ssd{i}"}}'] = page.pop(WRITE)
    assert_insufficient(tune(samples, 8))


@pytest.mark.parametrize("field, value", [("t", 0), ("page", None), ("state", None)])
def test_invalid_profile(field, value):
    samples = profile()
    samples[-1][field] = value
    assert_insufficient(tune(samples, 8))


def test_store_restart_invalidates_the_profile():
    samples = profile()
    samples[-1]["state"]["started_unix_s"] += 1
    assert_insufficient(tune(samples, 8))


def test_rule_change_in_the_middle_invalidates_the_profile():
    samples = profile(times=(0, 500, 1000))
    samples[1]["state"]["pools"]["state"]["table"]["rules"] = {"20": {"demote": False}}
    assert_insufficient(tune(samples, 8))


@pytest.mark.parametrize("field", ["read_bytes", "demoted_bytes", "live"])
def test_missing_class_data_cannot_make_a_policy_fit(field):
    samples = profile()
    del samples[-1]["state"]["pools"]["state"]["classes"]["30"][field]
    assert_insufficient(tune(samples, 8, protect=PROTECTED + (A,)))


@pytest.mark.parametrize("budget", [-1, "8", True, math.nan, math.inf])
def test_invalid_budget_is_rejected(budget):
    result = tune(profile(), budget)
    assert decision(result)["outcome"] == "cannot be asked"
    assert result["values"] == result["tables"] == {}


@pytest.mark.parametrize("most", [0, -1, 1.5, True])
def test_search_requires_a_positive_integer(most):
    result = tune(profile(), 8, most=most)
    assert decision(result)["outcome"] == "cannot be asked"
    assert decision(result)["search"]["tried"] == 0


@pytest.mark.parametrize("arg", ["objectives", "limits", "more_metrics"])
def test_fixed_scoring_api_rejects_custom_objectives(arg):
    with pytest.raises(TypeError, match=arg):
        optimize.tune(profile(), **{arg: None})


def test_ranked_policies_share_the_standalone_score_and_budget():
    samples = profile(full=True)
    top = tune(samples, 8, top_k=1)
    ranked = tune(samples, 8, top_k=5)
    assert top["items"] == ranked["items"][:1]
    assert ranked["values"] == top["values"] == top["items"][0]["values"]
    assert [i["values"] for i in ranked["items"]] == [
        {f"{A}.demote": False},
        {f"{B}.demote": False},
        {f"{A}.demote": False, f"{B}.demote": False},
    ]
    assert all(i["projected_bytes"] <= 8 * TB for i in ranked["items"])
    assert tune(samples, 5)["items"] == []
    assert tune(samples, top_k=0)["items"] == []


def test_current_policy_can_win_while_replay_gets_whole_alternatives():
    samples = profile()
    result = tune(samples, controls=("weight", "demote"))
    assert result["values"] == result["tables"] == {}
    expanded = tune(samples, controls=("weight", "demote"), top_k=100)
    choices = [i["values"] for i in expanded["items"]]
    for w in (2, 4, 8, 16):
        assert {f"{A}.demote": False, f"{A}.weight": w} in choices
    assert len({tuple(item["values"]) for item in result["items"]}) == 5
    assert all(item["projected_bytes"] is None for item in result["items"])


def test_replay_covers_the_last_reuse_bucket_within_top_tier_turnover():
    samples = profile(b=0)
    for s in samples:
        row = s["state"]["pools"]["state"]["classes"]["30"]
        row["reuse_by_idle"] = idle(s16=row["reads"])
    result = tune(samples, controls=optimize.CONTROLS, protect=PROTECTED + (A,))
    # DRAM turns over in 95 s. At 4x, 16 s fits. At 8x it does not.
    changes = [item["values"] for item in result["items"]]
    assert {f"{B}.demote": False, f"{B}.weight": 4} in changes
    assert {f"{B}.admit": False} in changes
    assert result["values"] == {}


def test_admission_cannot_guarantee_savings_for_existing_keys():
    samples = profile()
    result = tune(samples, 8, controls=("admit",))
    assert not result["items"] and not result["values"]
    snap = optimize.snapshot(samples, facts={SPENT: 0, LEFT: 1})
    current = optimize.ssd_writes(snap, {})
    estimate = optimize.ssd_writes(snap, {f"{A}.admit": False})
    assert estimate["value"] < estimate["high"] == current["high"]
    for sample in samples:
        sample["state"]["pools"]["state"]["classes"]["20"]["admitted_bytes"] = 0
    snap = optimize.snapshot(samples, facts={SPENT: 0})
    assert optimize.ssd_writes(snap, {f"{A}.admit": False})["high"] is None
