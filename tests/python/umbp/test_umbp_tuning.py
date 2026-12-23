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
"""mori.umbp_tuning: the catalogue, state helpers and write helpers.
Pure Python: none of these tests needs the native module or a store."""

import subprocess
import sys
import textwrap

import pytest

from mori.umbp_tuning import catalog, rules, state, writes


def a_state(**over):
    """A pool-rules state as GetPoolRulesState gives it, with the fields a store with run-time
    watermarks and the extra counters (refusals, lost keys, reads by tier) adds."""
    cls = lambda **kw: {  # noqa: E731
        "admitted": 10,
        "admitted_bytes": 1000,
        "declined": 0,
        "declined_bytes": 0,
        "refused": 0,
        "lost": 0,
        "reads_by_tier": {"DRAM": 2, "SSD": 1},
        "demoted": 4,
        "demoted_bytes": 400,
        "dropped": 3,
        "reuse_by_idle": [1] * rules.IDLE_BUCKETS,
        "mean_residency_s": 120.0,
        "live": {"DRAM": {"keys": 3, "bytes": 300}, "SSD": {"keys": 4, "bytes": 400}},
        **kw,
    }
    st = {
        "now_unix_s": 100.0,
        "started_unix_s": 7,
        "eviction_watermarks": {
            "dram": {"tier": "DRAM", "high": 0.95, "low": 0.9},
            "ssd": {"tier": "SSD", "high": 0.95, "low": 0.9},
        },
        "pools": {
            "kv": {"table": {"version": 0}, "classes": {"10": cls(), "20": cls()}},
            "state": {
                "table": {
                    "version": 3,
                    "default": {"weight": 2},
                    "rules": {"1": {"demote": False}},
                },
                "classes": {"1": cls(), "12": cls(refused=5)},
            },
        },
    }
    st.update(over)
    return st


def test_imports_without_the_native_module():
    code = textwrap.dedent(
        """
        import sys
        import mori.umbp_tuning
        loaded = [m for m in sys.modules if m.startswith("mori.cpp") or m == "mori.umbp" or "pybinds" in m]
        assert not loaded, loaded
    """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_state_reads_tiers_tables_and_counters():
    st = a_state()
    assert state.tiers(st) == ("DRAM", "SSD") and state.marks(st)["DRAM"] == (0.95, 0.9)
    assert state.pools(st) == {"kv": ("10", "20"), "state": ("1", "12")}
    params, versions = state.read(st, chain=("kv",))
    assert versions == {"umbp.kv": 0, "umbp.state": 3}
    assert (
        params["umbp.state.1.demote"] is False
        and params["umbp.state.12.demote"] is True
    )
    assert params["umbp.state.12.weight"] == 2 and params["umbp.kv.10.weight"] == 1
    # a chain pool's admit and demote are fixed, so they are not values; the last tier's pair is not either
    assert "umbp.kv.10.admit" not in params and "umbp.kv.10.demote" not in params
    assert (
        params["umbp.watermarks.DRAM.low"] == 0.9
        and "umbp.watermarks.SSD.low" not in params
    )
    flat = {name: value for name, _, value in state.flat(st)}
    assert flat["kv.10.admitted"] == 10 and flat["state.12.live.SSD.bytes"] == 400
    assert flat["state.12.reuse_by_idle.13"] == 1 and flat["state.12.puts"] == 15


def test_a_state_without_the_extra_fields_is_read_too():
    st = a_state()
    del st["eviction_watermarks"]
    for pool in st["pools"].values():
        for c in pool["classes"].values():
            del c["refused"]
    assert state.marks(st) == {} and state.tiers(st) == ("DRAM", "SSD")
    assert not any(name.endswith(".puts") for name, _, _ in state.flat(st))
    params, _ = state.read(st, chain=("kv",))
    assert not any(".watermarks." in name for name in params)
    cat = catalog.catalog(state.facts(st))
    assert not any(k.group == "umbp.watermarks" for k in cat.knobs)
    assert state.Demotable().series(st) == []


def test_two_stores_read_as_one():
    one, two = a_state(), a_state(now_unix_s=90.0)
    two["pools"]["state"]["table"]["rules"]["1"]["demote"] = True
    joined = state.join([one, two])
    assert joined["pools"]["kv"]["classes"]["10"]["admitted"] == 20
    assert joined["pools"]["kv"]["classes"]["10"]["mean_residency_s"] == 120.0
    assert (
        joined["pools"]["state"]["table"]["split"] is True
        and joined["now_unix_s"] == 90.0
    )
    assert set(joined["eviction_watermarks"]) == {"0:dram", "0:ssd", "1:dram", "1:ssd"}
    # a table the stores do not agree on is not read back
    assert not any(name.startswith("umbp.state.") for name in state.read(joined)[0])
    with pytest.raises(ValueError, match="split"):
        writes.table_write(joined, "state", {"umbp.state.12.weight": 4}, "me")


def test_join_weights_residency_by_dropped_keys():
    stores = [a_state() for _ in range(3)]
    for st, (drops, mean) in zip(stores, [(10, 80), (0, 0), (2, 20)]):
        classes = st["pools"]["kv"]["classes"]
        classes["10"].update(dropped=drops, mean_residency_s=mean)
        classes["20"].update(dropped=0, mean_residency_s=0)
    for order in (stores, stores[::-1]):
        classes = state.join(order)["pools"]["kv"]["classes"]
        assert classes["10"]["dropped"] == 12
        assert classes["10"]["mean_residency_s"] == 70
        assert classes["20"]["mean_residency_s"] == 0
    del stores[0]["pools"]["kv"]["classes"]["10"]["dropped"]
    assert "mean_residency_s" not in state.join(stores)["pools"]["kv"]["classes"]["10"]


def test_refusals_count_only_while_the_class_may_demote():
    d, st = state.Demotable(), a_state()
    assert dict((n, v) for n, _, v in d.series(st))["state.12.refused_demotable"] == 0
    st["pools"]["state"]["classes"]["12"]["refused"] = 9
    assert dict((n, v) for n, _, v in d.series(st))["state.12.refused_demotable"] == 4
    st["pools"]["state"]["table"]["rules"]["12"] = {"demote": False}
    st["pools"]["state"]["classes"]["12"]["refused"] = 30
    assert dict((n, v) for n, _, v in d.series(st))["state.12.refused_demotable"] == 4
    st["started_unix_s"] = 8  # the store restarted: from zero
    assert dict((n, v) for n, _, v in d.series(st))["state.12.refused_demotable"] == 0


def test_catalogue_of_a_two_tier_store():
    facts = {**state.facts(a_state()), "umbp.ssd_write_budget_tb_per_day": 20}
    cat = catalog.catalog(facts)
    names = {k.name for k in cat.knobs}
    assert {
        "umbp.state.12.weight",
        "umbp.state.12.retain_s",
        "umbp.state.12.promote",
    } <= names
    assert {"umbp.state.12.demote", "umbp.state.12.admit"} <= names
    assert "umbp.kv.10.admit" not in names and "umbp.kv.10.demote" not in names
    assert (
        "umbp.watermarks.DRAM.high" in names and "umbp.watermarks.SSD.high" not in names
    )
    metrics = {m.name: m for m in cat.metrics}
    assert metrics["umbp.kv.10.admitted_per_s"].raw == "kv.10.admitted"
    assert (
        metrics["umbp.DRAM.fill"].fn(
            {"umbp.DRAM.used_bytes": 5.0, "umbp.DRAM.capacity_bytes": 10.0}
        )
        == 0.5
    )
    assert [s.name for s in cat.shapes] == ["umbp.kv.shape", "umbp.state.shape"]
    assert {x.name for x in cat.limits} >= {
        "ssd_write_budget",
        "umbp_no_refused.state.12",
    }
    assert (
        "umbp.DRAM.write_bytes_per_s",
        "umbp.kv.10.admitted_bytes_per_s",
    ) in cat.same

    weight = next(k for k in cat.knobs if k.name == "umbp.state.12.weight")
    assert (weight.lo, weight.hi, weight.log, weight.baseline) == (
        rules.W_MIN,
        rules.W_MAX,
        True,
        1,
    )
    busy = {catalog.HIT_SHARE: 0.5, "umbp.DRAM.fill": 0.93}
    assert weight.active(busy, {}) == ""
    assert "below its eviction watermark" in weight.active(
        {**busy, "umbp.DRAM.fill": 0.2}, {}
    )
    assert "under 5%" in weight.active({**busy, catalog.HIT_SHARE: 0.01}, {})
    # a deployment that says its rules matter whatever the hit share
    always = catalog.catalog({**facts, "umbp.acts_from": 0})
    w0 = next(k for k in always.knobs if k.name == "umbp.state.12.weight")
    assert w0.active({"umbp.DRAM.fill": 0.93}, {}) == ""


def test_watermark_offload_uses_the_pair_but_ignores_weights():
    facts = state.facts(a_state(), trigger={"DRAM": "watermark"})
    knobs = {k.name: k for k in catalog.catalog(facts).knobs}
    busy = {catalog.HIT_SHARE: 0.5, "umbp.DRAM.fill": 0.93}
    for mark in ("high", "low"):
        knob = knobs[f"umbp.watermarks.DRAM.{mark}"]
        assert knob.active(busy, {}) == ""
        assert knob.active({catalog.HIT_SHARE: 0.01}, {})
    assert knobs["umbp.state.12.weight"].active(busy, {})


def test_a_table_no_class_of_which_reaches_the_lower_tier_is_refused():
    cat = catalog.catalog(state.facts(a_state()))
    values = {
        "umbp.state.1.admit": False,
        "umbp.state.12.admit": True,
        "umbp.state.12.demote": False,
    }
    assert cat.validate(values) == ["umbp.state: no class can reach the lower tier"]
    assert cat.validate({**values, "umbp.state.12.demote": True}) == []
    assert cat.validate({"umbp.kv.10.admit": False}) == [
        "umbp.kv.10.admit: chain classes are always admitted and demoted"
    ]
    assert (
        cat.validate(
            {"umbp.watermarks.DRAM.high": 0.5, "umbp.watermarks.DRAM.low": 0.6}
        )
        != []
    )


def test_shape_moves_every_weight_of_a_pool():
    cat = catalog.catalog(state.facts(a_state()))
    shape = next(s for s in cat.shapes if s.name == "umbp.state.shape")
    cur = {"umbp.state.1.weight": 1.0, "umbp.state.12.weight": 1.0}
    out = shape.expand(
        {"umbp.state.shape.band": 1.0, "umbp.state.shape.level": 0.0}, cur
    )
    assert out == {
        "umbp.state.1.weight": 1.0,
        "umbp.state.12.weight": 2.0,
    }  # band 0 and band 1
    assert shape.expand({}, cur) == cur
    manual = {"umbp.state.1.weight": 1 / 32, "umbp.state.12.weight": 32}
    assert shape.expand({}, manual) == manual
    assert shape.expand({"umbp.state.shape.level": 1.0}, manual) == manual


def test_table_write_keeps_the_other_rules_and_skips_what_is_in_force():
    st = a_state()
    assert writes.table_write(st, "state", {"umbp.state.12.weight": 2}, "me") is None
    new = writes.table_write(
        st, "state", {"umbp.state.12.weight": 4.0, "umbp.state.12.retain_s": 64.0}, "me"
    )
    assert new["policy"] == "me" and new["default"]["weight"] == 2
    assert new["rules"]["12"] == {**rules.RULE, "weight": 4.0, "retain_s": 64}
    assert new["rules"]["1"]["demote"] is False


def test_a_watermark_drops_by_one_step_at_most():
    st = a_state()
    assert writes.marks_plan(st, {"umbp.watermarks.DRAM.low": 0.89}) == (
        "",
        {"DRAM": [0.95, 0.89]},
    )
    assert writes.marks_plan(st, {"umbp.watermarks.DRAM.low": 0.9}) == ("", {})
    error, plan = writes.marks_plan(st, {"umbp.watermarks.DRAM.low": 0.8})
    assert "at most 0.02" in error and plan == {}
    assert "missing" in writes.marks_plan(st, {"umbp.watermarks.HBM.low": 0.8})[0]


def plain_state():
    """The state of a store without the extra fields: no watermarks, no counts of refusals, of
    lost keys or of reads by tier."""
    st = a_state()
    del st["eviction_watermarks"]
    for pool in st["pools"].values():
        for c in pool["classes"].values():
            for name in ("refused", "lost", "reads_by_tier"):
                del c[name]
    return st


def test_a_table_takes_the_values_of_its_pool_only():
    st = a_state()
    mixed = {"umbp.kv.10.retain_s": 32, "umbp.state.12.retain_s": 64}
    with pytest.raises(ValueError, match="umbp.kv.10.retain_s"):
        writes.table_write(st, "state", mixed, "t")
    split = writes.by_pool({**mixed, "umbp.watermarks.DRAM.low": 0.8})
    assert split == {
        "kv": {"umbp.kv.10.retain_s": 32},
        "state": {"umbp.state.12.retain_s": 64},
    }
    tables = {
        pool: writes.table_write(st, pool, v, "t", chain=("kv",))
        for pool, v in split.items()
    }
    assert tables["kv"]["rules"]["10"]["retain_s"] == 32
    assert tables["state"]["rules"]["12"]["retain_s"] == 64
    assert "10" not in tables["state"]["rules"]


def test_a_store_without_the_extra_fields_still_gets_effects_and_says_what_it_lacks():
    st = plain_state()
    # the state shows both tiers here (keys live on each); it has no watermark to give
    bare = catalog.catalog(state.facts(st))
    weight = next(k for k in bare.knobs if k.name == "umbp.state.12.weight")
    busy = {catalog.HIT_SHARE: 0.5, "umbp.DRAM.fill": 0.6}
    assert "eviction watermark of tier DRAM is unknown" in weight.active(busy, {})
    # the deployment's word for the watermarks: 0.6 full is below 0.9, not "evicting"
    start = {"umbp.watermarks.DRAM.high": 0.95, "umbp.watermarks.DRAM.low": 0.9}
    facts = state.facts(st, start=start)
    assert facts["umbp.watermarks"] == {"DRAM": (0.95, 0.9)}
    cat = catalog.catalog(facts)
    weight = next(k for k in cat.knobs if k.name == "umbp.state.12.weight")
    assert "below its eviction watermark" in weight.active(busy, {})
    assert weight.active({**busy, "umbp.DRAM.fill": 0.93}, {}) == ""
    # a class's share of the bytes put, with no refused bytes counted anywhere
    v = {}
    for c in ("kv.10", "kv.20", "state.1", "state.12"):
        v[f"umbp.{c}.admitted_bytes_per_s"] = 1e6
        v[f"umbp.{c}.declined_bytes_per_s"] = 0.0
    retain = next(k for k in cat.knobs if k.name == "umbp.state.12.retain_s")
    assert retain.effect(0, 64, v) == pytest.approx(0.25)
    del v["umbp.kv.10.admitted_bytes_per_s"]  # what is stored has to be known
    assert retain.effect(0, 64, v) is None
    # reads by tier are not counted: unknown, not "never read below"
    promote = next(k for k in cat.knobs if k.name == "umbp.state.12.promote")
    v = {catalog.HIT_SHARE: 0.5}
    assert "unknown" in promote.active(v, {})
    assert "not read from a lower tier" in promote.active(
        {**v, "umbp.state.12.reads_per_s.SSD": 0.0}, {}
    )


def test_the_deployment_names_the_tiers_of_a_store_that_has_not_demoted_yet():
    st = plain_state()
    for pool in st["pools"].values():
        for c in pool["classes"].values():
            c["live"] = {"DRAM": {"keys": 3, "bytes": 300}}
    assert state.facts(st)["umbp.tiers"] == ("DRAM",)  # what the state alone shows
    facts = state.facts(st, tiers=("DRAM", "SSD"))
    assert facts["umbp.tiers"] == ("DRAM", "SSD")
    assert facts["umbp.offload_trigger"] == {"DRAM": "on_evict", "SSD": "on_evict"}
    demote = next(
        k for k in catalog.catalog(facts).knobs if k.name == "umbp.state.12.demote"
    )
    assert "no lower tier" not in demote.active({catalog.HIT_SHARE: 0.5}, {})


def test_a_shape_parameter_is_no_rule_field():
    st = a_state()
    cat = catalog.catalog(state.facts(st))
    name = f"{cat.shapes[0].name}.{cat.shapes[0].params[0].name.rsplit('.', 1)[-1]}"
    assert writes.rule_name(name) is None
    assert writes.rule_name("umbp.state.12.retain_s") == ("state", "12", "retain_s")
    with pytest.raises(ValueError, match="not a rule field"):
        writes.by_pool({name: 0.5, "umbp.state.12.retain_s": 64})
    with pytest.raises(ValueError, match="not rule fields"):
        writes.table_write(st, name.split(".")[1], {name: 0.5}, "t")
    with pytest.raises(ValueError, match="not a rule field"):
        writes.by_pool({"umbp.state.12.color": 1})
    assert writes.by_pool({"umbp.watermarks.DRAM.low": 0.8}) == {}


def test_a_store_that_counts_no_refusals_has_no_limit_on_them():
    full = state.facts(a_state())
    assert full["umbp.counts_refusals"] is True
    cat = catalog.catalog(full)
    assert "umbp_no_refused.state.12" in {x.name for x in cat.limits}
    assert "umbp.state.12.refused_share" in {m.name for m in cat.metrics}
    facts = state.facts(plain_state())
    assert facts["umbp.counts_refusals"] is False
    cat = catalog.catalog(facts)
    assert not any(x.name.startswith("umbp_no_refused") for x in cat.limits)
    names = {m.name for m in cat.metrics}
    assert not any(n.endswith(".refused_share") for n in names)
    assert all(
        x.metric in names for x in cat.limits
    )  # no limit on a metric that is not there
    # facts that do not say (a caller's own): taken as counting them, as before
    assert any(
        x.name.startswith("umbp_no_refused")
        for x in catalog.catalog(
            {k: v for k, v in facts.items() if k != "umbp.counts_refusals"}
        ).limits
    )
