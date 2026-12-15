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
"""mori.umbp_tuning.autotune: a rule table from a recorded profile of a store. Pure Python, no
store: the profiles are written out by hand."""

import json

import pytest

from mori import umbp_entry
from mori.umbp_tuning import autotune, catalog, rules, state

GB = 10**9
EDGES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def idle(**at):
    """reuse_by_idle / lost_by_idle with `count` at the bucket whose upper edge is the name's
    number of seconds: idle(s512=40) is 40 keys asked for again after 256 to 512 s."""
    out = [0] * rules.IDLE_BUCKETS
    for name, count in at.items():
        out[EDGES.index(int(name[1:]))] = count
    return out


def sample(t, classes, used=(9.5, 28.0), cap=(10.0, 30.0), tables=None, lost=True):
    """One sample of a profile at second t. classes: (pool, tag) -> (GB put so far, keys put,
    reuse_by_idle, lost_by_idle, keys read from the SSD). used / cap: GB of DRAM and of the SSD.
    """
    pools = {}
    for (pool, tag), (put_gb, keys, reuse, gone, below) in classes.items():
        c = {
            "admitted": keys,
            "admitted_bytes": int(put_gb * GB),
            "declined": 0,
            "declined_bytes": 0,
            "refused": 0,
            "refused_bytes": 0,
            "demoted": keys,
            "demoted_bytes": int(put_gb * GB),
            "reuse_by_idle": reuse,
            "reads_by_tier": {"DRAM": sum(reuse) - below, "SSD": below},
            "live": {"DRAM": {"keys": 1, "bytes": 1}, "SSD": {"keys": 1, "bytes": 1}},
        }
        if lost:
            c.update(lost=sum(gone), lost_by_idle=gone)
        pools.setdefault(
            pool,
            {"table": {"version": 0, **(tables or {}).get(pool, {})}, "classes": {}},
        )["classes"][str(tag)] = c
    page = {}
    for tier, u, c in zip(("DRAM", "SSD"), used, cap):
        node = f'tier="{tier}",node="umbp-server-1"'
        page[f"mori_umbp_client_capacity_total_bytes{{{node}}}"] = c * GB
        page[f"mori_umbp_client_capacity_used_bytes{{{node}}}"] = u * GB
    return {
        "t": float(t),
        "state": {
            "idle_bucket_upper_s": EDGES,
            "eviction_watermarks": {
                "dram": {"tier": "DRAM", "high": 0.95, "low": 0.9},
                "ssd": {"tier": "SSD", "high": 0.95, "low": 0.9},
            },
            "pools": pools,
        },
        "page": page,
    }


def a_profile(**kw):
    """1,000 s of a store of 10 + 30 GB that takes 100 MB/s, so it lasts 400 s, while the keys
    that are asked for again are asked after up to 1,024 s:
      kv.0      10 GB, 500 reuses    a chain class
      state.1   10 GB, 400 reuses    earns most
      state.20  30 GB,   0 reuses
      state.30  50 GB,  10 reuses"""
    zero = idle()
    first = {
        ("kv", 0): (0, 0, zero, zero, 0),
        ("state", 1): (0, 0, zero, zero, 0),
        ("state", 20): (0, 0, zero, zero, 0),
        ("state", 30): (0, 0, zero, zero, 0),
    }
    last = {
        ("kv", 0): (10, 1000, idle(s512=500), idle(s1024=300), 100),
        ("state", 1): (10, 1000, idle(s512=400), idle(s1024=100), 100),
        ("state", 20): (30, 3000, zero, zero, 0),
        ("state", 30): (50, 5000, idle(s512=10), zero, 5),
    }
    return [sample(0, first, **kw), sample(1000, last, **kw)]


def test_the_classes_that_earn_least_are_shed_until_the_store_lasts():
    got = autotune.tune(a_profile())
    assert got["values"] == {
        "umbp.state.20.admit": False,
        "umbp.state.30.admit": False,
    }
    why = got["why"]
    assert why["demand_idle_s"] == 1024 and why["asked_again"] == 1310
    assert why["store_lasts_s"] == pytest.approx(400.0)
    assert why["shed"] == ["umbp.state.20", "umbp.state.30"]
    assert why["shed_share"] == pytest.approx(0.8)
    assert why["store_lasts_after_s"] == pytest.approx(2000.0)
    # the table is the pool's whole table, ready for `mori umbp apply`
    table = got["tables"]["state"]
    assert table["policy"] == "autotune"
    assert (
        table["rules"]["20"]["admit"] is False
        and table["rules"]["30"]["admit"] is False
    )
    assert "1" not in table["rules"] and "kv" not in got["tables"]
    ops = [json.loads(line) for line in autotune.ops(got["tables"])]
    assert ops == [{"pool": "state", "table": table}]


def test_only_as_much_is_shed_as_the_store_is_short_of():
    """Keys asked for again within 512 s need the store to last 512 s: 22 GB of the 100 too many,
    and the class that earns nothing covers them. The one that earns a little stays."""
    prof = a_profile()
    for c in prof[1]["state"]["pools"].values():
        for x in c["classes"].values():
            x["reuse_by_idle"] = idle(
                s512=sum(x["reuse_by_idle"]) + sum(x["lost_by_idle"])
            )
            x["lost_by_idle"], x["lost"] = idle(), 0
    got = autotune.tune(prof)
    assert got["values"] == {"umbp.state.20.admit": False}
    assert got["why"]["store_lasts_after_s"] == pytest.approx(40 / 0.07)


def test_a_chain_class_and_a_class_that_earns_more_than_the_store_stay():
    """Where what earns least is the chain pool, nothing is shed: a gap in a chain loses what
    follows it. The table says the store stays too small."""
    zero = idle()
    first = {("kv", 0): (0, 0, zero, zero, 0), ("state", 1): (0, 0, zero, zero, 0)}
    last = {
        ("kv", 0): (90, 9000, idle(s1024=90), zero, 0),
        ("state", 1): (10, 1000, idle(s1024=400), zero, 0),
    }
    got = autotune.tune([sample(0, first), sample(1000, last)])
    assert got["values"] == {} and got["tables"] == {}
    assert any("a larger store" in line for line in got["text"])


def test_a_store_that_does_not_evict_or_lasts_long_enough_keeps_its_table():
    idle_store = a_profile(used=(4.0, 0.0))
    got = autotune.tune(idle_store)
    assert got["values"] == {} and "never at its eviction watermark" in got["text"][0]
    roomy = autotune.tune(a_profile(cap=(100.0, 3000.0), used=(95.0, 2800.0)))
    assert roomy["values"] == {}
    assert any("lasts long enough" in line for line in roomy["text"])
    assert autotune.tune(a_profile()[:1])["values"] == {}


def test_a_protected_class_keeps_its_rule_and_a_pool_keeps_a_way_down():
    got = autotune.tune(a_profile(), protect=("umbp.state.20",))
    assert got["values"] == {"umbp.state.30.admit": False}
    # every class of the pool earns less than the chain pool: the last one that can still reach
    # the lower tier is not shed, or the pool could not be written (rules.structural)
    zero = idle()
    first = {
        (p, t): (0, 0, zero, zero, 0)
        for p, t in (("kv", 0), ("state", 20), ("state", 30))
    }
    last = {
        ("kv", 0): (10, 1000, idle(s1024=900), zero, 0),
        ("state", 20): (40, 4000, zero, zero, 0),
        ("state", 30): (50, 5000, idle(s1024=10), zero, 0),
    }
    got = autotune.tune([sample(0, first), sample(1000, last)])
    assert got["values"] == {"umbp.state.20.admit": False}


def test_a_window_reads_rates_last_values_and_series_with_more_labels():
    prof = a_profile()
    facts = state.facts(prof[-1]["state"])
    v, seconds = autotune.window(catalog.catalog(facts), prof[0], prof[-1])
    assert seconds == 1000.0
    assert v["umbp.state.30.admitted_bytes_per_s"] == pytest.approx(50e6)
    assert v["umbp.kv.0.reuse_by_idle_per_s.9"] == pytest.approx(0.5)
    assert (
        v["umbp.DRAM.capacity_bytes"] == 10 * GB
    )  # the page's series has a node label too
    assert v["umbp.DRAM.fill"] == pytest.approx(0.95)
    # a counter that went down: the store restarted, the window cannot tell
    back = a_profile()
    back[0]["state"]["pools"]["state"]["classes"]["30"]["admitted_bytes"] = 60 * GB
    v, _ = autotune.window(catalog.catalog(facts), back[0], back[-1])
    assert v["umbp.state.30.admitted_bytes_per_s"] is None


def test_a_store_that_does_not_count_lost_keys_is_tuned_on_its_reuses():
    """An older state has no lost_by_idle: the idle time is of the reuses alone (the keys it kept
    long enough to give back), which reads the store's own lifetime at the most."""
    got = autotune.tune(a_profile(lost=False))
    assert got["why"]["demand_idle_s"] == 512 and got["why"]["asked_again"] == 910
    assert got["values"] == {"umbp.state.20.admit": False}


def test_a_profile_is_recorded_and_read_back(tmp_path):
    prof, clock, lines = a_profile(), [0.0], []

    def read_state():
        return json.dumps(prof[min(1, int(clock[0] // 30))]["state"])

    def read_page():
        if clock[0] == 30.0:
            raise OSError("the page did not answer")
        return "# HELP x\n" + "\n".join(f"{k} {v}" for k, v in prof[0]["page"].items())

    n = autotune.record(
        read_state,
        read_page,
        seconds=90,
        every_s=30,
        write=lines.append,
        clock=lambda: clock[0],
        sleep=lambda s: clock.__setitem__(0, clock[0] + s),
    )
    assert (
        n == 3 and len(lines) == 3
    )  # 0, 60 and 90 s: the read at 30 s failed and is left out
    path = tmp_path / "profile.jsonl"
    path.write_text("".join(lines))
    back = autotune.load(str(path))
    assert [s["t"] for s in back] == [0.0, 60.0, 90.0]
    assert back[0]["page"] == prof[0]["page"]
    # the other layout: a log of states and a log of pages, each {"t", "d"} a line
    states, pages = tmp_path / "state.jsonl", tmp_path / "pages.jsonl"
    states.write_text(
        "".join(json.dumps({"t": s["t"], "d": s["state"]}) + "\n" for s in prof)
    )
    pages.write_text(
        "".join(json.dumps({"t": s["t"] + 1, "d": s["page"]}) + "\n" for s in prof)
    )
    assert autotune.tune(autotune.load(str(states), str(pages)))["values"] == {
        "umbp.state.20.admit": False,
        "umbp.state.30.admit": False,
    }


def test_two_profiles_are_compared():
    before = a_profile()
    after = a_profile()
    for tag in (
        "20",
        "30",
    ):  # the tuned table: the two classes are declined, the others earn more
        c = after[1]["state"]["pools"]["state"]["classes"][tag]
        c.update(admitted=0, admitted_bytes=0, declined=1000, declined_bytes=40 * GB)
        c.update(reuse_by_idle=idle(), demoted=0, demoted_bytes=0)
    after[1]["state"]["pools"]["kv"]["classes"]["0"]["reuse_by_idle"] = idle(s1024=1500)
    got = autotune.compare(before, after)
    assert got["before"]["store_lasts_s"] == pytest.approx(400.0)
    assert got["after"]["store_lasts_s"] == pytest.approx(2000.0)
    assert got["ratio"]["reuses_per_s"] == pytest.approx(1900 / 910)
    assert got["ratio"]["stored_bytes_per_s"] == pytest.approx(0.2)


def test_the_command_line_tunes_a_profile_without_a_store(tmp_path, capsys):
    path = tmp_path / "profile.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in a_profile()))
    umbp_entry.main(["tune", "--profile", str(path)])
    out = capsys.readouterr()
    ops = [json.loads(line) for line in out.out.splitlines()]
    assert [op["pool"] for op in ops] == ["state"]
    assert ops[0]["table"]["rules"]["30"]["admit"] is False
    assert "umbp.state.30 is no longer stored" in out.err
