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


KEY = 10**7  # the size of every key of the profiles below


def sample(t, classes, used=(9.5, 28.0), cap=(10.0, 30.0), tables=None, lost=True):
    """One sample of a profile at second t. classes: (pool, tag) -> (GB put so far, keys put,
    reuse_by_idle, lost_by_idle, keys read from the SSD, GB held[, keys re-tagged into it]).
    A quarter of what a class holds is in DRAM. used / cap: GB of DRAM and of the SSD.
    """
    pools = {}
    for (pool, tag), (
        put_gb,
        keys,
        reuse,
        gone,
        below,
        held_gb,
        *more,
    ) in classes.items():
        c = {
            "admitted": keys,
            "admitted_bytes": int(put_gb * GB),
            "declared": keys + (more[0] if more else 0),
            "declined": 0,
            "declined_bytes": 0,
            "refused": 0,
            "refused_bytes": 0,
            "demoted": keys,
            "demoted_bytes": int(put_gb * GB),
            "reuse_by_idle": reuse,
            "reads_by_tier": {"DRAM": sum(reuse) - below, "SSD": below},
            "mean_residency_s": 400.0,
            "live": {
                tier: {
                    "keys": int(share * held_gb * GB / KEY),
                    "bytes": int(share * held_gb * GB),
                }
                for tier, share in (("DRAM", 0.25), ("SSD", 0.75))
            },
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


def profile(last, **kw):
    """1,000 s of a store: `last` as sample() reads it; the first sample holds the same and has
    counted nothing yet."""
    zero = idle()
    first = {
        c: (0, 0, zero, zero, 0, x[5], *([0] * len(x[6:]))) for c, x in last.items()
    }
    return [sample(0, first, **kw), sample(1000, last, **kw)]


def a_profile(**kw):
    """1,000 s of a store of 10 + 30 GB that takes 100 MB/s, so a key stays 400 s; keys of
    10 MB. It held 40 GB and gave back 9.1 GB of keys asked for again, all idle 256 to 512 s.
      kv.0      held 20 GB, 500 keys given back    a chain class
      state.1   held  5 GB, 400 keys given back    half of the bytes put (its keys leave early)
      state.20  held 10 GB,   0
      state.30  held  5 GB,  10"""
    zero = idle()
    return profile(
        {
            ("kv", 0): (10, 1000, idle(s512=500), idle(s1024=300), 100, 20),
            ("state", 1): (50, 5000, idle(s512=400), idle(s1024=100), 100, 5),
            ("state", 20): (30, 3000, zero, zero, 0, 10),
            ("state", 30): (10, 1000, idle(s512=10), zero, 5, 5),
        },
        **kw,
    )


def test_a_class_whose_space_gives_nothing_back_is_no_longer_stored():
    got = autotune.tune(a_profile())
    assert got["values"] == {
        "umbp.state.20.admit": False,
        "umbp.state.30.admit": False,
    }
    why = got["why"]
    assert why["held_bytes"] == pytest.approx(40 * GB)
    assert why["given_bytes_per_s"] == pytest.approx(9.1e6)
    assert 1 / why["average_per_s"] == pytest.approx(40e9 / 9.1e6)
    # a key stays 400 s (40 GB at 100 MB/s): the keys asked for again after 256 to 512 s are
    # what the last of those seconds brings, 9.1 MB/s over 256 s, for 100 MB of space
    assert why["life_s"] == pytest.approx(400.0)
    assert why["price_per_s"] == pytest.approx(9.1e6 / 256 / 1e8)
    # asked for again: the reads, and the chain's keys put again after a drop
    assert why["demand_idle_s"] == 1024 and why["asked_again"] == 1210
    assert why["store_lasts_s"] == pytest.approx(400.0)
    assert why["cut"] == ["umbp.state.20", "umbp.state.30"]
    assert why["freed_share"] == pytest.approx(15 / 40)
    # state.1 puts half of the bytes and holds an eighth of the store: it pays for what it holds
    one = why["classes"]["umbp.state.1"]
    assert one["held_share"] == pytest.approx(0.125) and one["hold_s"] == 512
    assert why["classes"]["umbp.state.30"]["hold_s"] == 0
    assert why["classes"]["umbp.kv.0"]["hold_s"] is None  # a chain class is not judged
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


def test_keys_retagged_into_a_class_that_gives_nothing_back_leave_first():
    """state.9 takes no put: keys of state.1 are re-tagged into it. Declining it would decline
    nothing; it is taken out of the top tier first and not written below."""
    zero = idle()
    got = autotune.tune(
        profile(
            {
                ("kv", 0): (50, 5000, idle(s512=500), zero, 100, 20),
                ("state", 1): (50, 5000, idle(s512=400), zero, 100, 5),
                ("state", 9): (0, 0, zero, zero, 0, 15, 4000),
            }
        )
    )
    assert got["values"] == {
        "umbp.state.9.demote": False,
        "umbp.state.9.weight": rules.W_MAX,
    }
    assert got["tables"]["state"]["rules"]["9"] == {
        "weight": 16.0,
        "demote": False,
        "admit": True,
        "retain_s": 0,
        "promote": "tier",
    }


def test_a_class_that_pays_only_while_fresh_is_held_that_long():
    """state.5 is asked for again within 16 s and never later: the top tier turns over in 100 s
    (10 GB at 100 MB/s), so it is not written below and leaves that tier 4 times as soon
    (100 / 16, the power of two below). state.6 is asked for within 256 s and its keys stay
    400 s: it is dropped, not written below, once it has been idle 256 s."""
    zero = idle()
    got = autotune.tune(
        profile(
            {
                ("kv", 0): (40, 4000, idle(s512=500), zero, 100, 20),
                ("state", 1): (20, 2000, idle(s512=400), zero, 100, 5),
                ("state", 5): (20, 2000, idle(s16=300), zero, 0, 8),
                ("state", 6): (20, 2000, idle(s256=300), zero, 0, 7),
            }
        )
    )
    assert got["values"] == {
        "umbp.state.5.demote": False,
        "umbp.state.5.weight": 4.0,
        "umbp.state.6.retain_s": 256,
    }
    assert got["why"]["classes"]["umbp.state.5"]["hold_s"] == 16
    assert got["why"]["classes"]["umbp.state.6"]["hold_s"] == 256


def test_a_chain_class_a_protected_class_and_a_small_class_keep_their_rule():
    """Nothing is given back by the chain class, by state.20 or by state.40: a gap in a chain
    loses what follows it, the caller protects state.20, and state.40 holds 0.1 GB of 45.
    """
    zero = idle()
    prof = profile(
        {
            ("kv", 0): (40, 4000, zero, zero, 0, 20),
            ("state", 1): (20, 2000, idle(s512=400), zero, 100, 5),
            ("state", 20): (30, 3000, zero, zero, 0, 10),
            ("state", 30): (10, 1000, zero, zero, 0, 10),
            ("state", 40): (1, 100, zero, zero, 0, 0.1),
        }
    )
    got = autotune.tune(prof, protect=("umbp.state.20",))
    assert got["values"] == {"umbp.state.30.admit": False}
    assert autotune.tune(prof, chain=("kv", "state"))["values"] == {}


def test_a_pool_keeps_a_class_that_reaches_the_lower_tier():
    """Neither class of the pool pays for its space: the one that gives back more keeps its
    rule, or the pool's table could not be written (rules.structural)."""
    zero = idle()
    got = autotune.tune(
        profile(
            {
                ("kv", 0): (10, 1000, idle(s512=900), zero, 0, 10),
                ("state", 20): (40, 4000, zero, zero, 0, 15),
                ("state", 30): (50, 5000, idle(s512=10), zero, 0, 15),
            }
        )
    )
    assert got["values"] == {"umbp.state.20.admit": False}


def test_a_store_that_does_not_evict_or_whose_classes_all_pay_keeps_its_table():
    idle_store = a_profile(used=(4.0, 0.0))
    got = autotune.tune(idle_store)
    assert got["values"] == {} and "never at its eviction watermark" in got["text"][0]
    zero = idle()
    even = autotune.tune(
        profile(
            {
                ("kv", 0): (50, 5000, idle(s512=500), zero, 100, 20),
                ("state", 1): (50, 5000, idle(s512=400), zero, 100, 20),
            }
        )
    )
    assert even["values"] == {}
    assert any("no class is cut" in line for line in even["text"])
    assert autotune.tune(a_profile()[:1])["values"] == {}


def test_a_key_put_again_after_a_drop_was_asked_for_only_in_a_chain():
    """state.40 is never read: its keys are put again 512 to 1,024 s later, when the store (a
    key stays 400 s) has dropped them, as a checkpoint is whenever its prompt is computed
    again. That is no reason to hold it. The chain's keys put again are: they count in the
    idle time the store is asked to last for, and in the share it lost."""
    zero = idle()
    last = {
        ("kv", 0): (50, 5000, idle(s512=500), idle(s1024=600), 100, 20),
        ("state", 1): (30, 3000, idle(s512=400), zero, 100, 10),
        ("state", 40): (20, 2000, zero, idle(s1024=600), 0, 10),
    }
    got = autotune.tune(profile(last))
    assert got["values"] == {"umbp.state.40.admit": False}
    assert got["why"]["asked_again"] == 1500 and got["why"]["demand_idle_s"] == 1024
    assert got["why"]["lost_share"] == pytest.approx(600 / 1100)
    assert autotune.tune(profile(last, lost=False))["values"] == {
        "umbp.state.40.admit": False
    }


def test_a_window_reads_rates_last_values_and_series_with_more_labels():
    prof = a_profile()
    facts = state.facts(prof[-1]["state"])
    v, seconds = autotune.window(catalog.catalog(facts), prof[0], prof[-1])
    assert seconds == 1000.0
    assert v["umbp.state.30.admitted_bytes_per_s"] == pytest.approx(10e6)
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


def test_a_store_too_small_for_its_load_is_told_so():
    """Three eighths of the chain keys asked for again had been dropped by then (300 of 800).
    The two classes that are cut hold 15 GB of 40: a key then stays 640 s, not 400, which is
    past a quarter of the bucket those 300 are in (512 to 1,024 s); the rest stays lost, and
    the table says that no rule makes up for the space.
    """
    got = autotune.tune(a_profile())
    assert got["why"]["lost_share"] == pytest.approx(300 / 800)
    assert got["why"]["stays_after_s"] == pytest.approx(640.0)
    assert got["why"]["lost_share_after"] == pytest.approx(300 * 0.75 / 800)
    assert any(
        "38% of the chain keys asked for again had been dropped" in line
        and "a key stays about 640 s" in line
        and "28% of them had been idle longer" in line
        and "too small" in line
        for line in got["text"]
    )
    # a store that keeps nearly all it is asked for says nothing of it
    zero = idle()
    roomy = autotune.tune(
        profile(
            {
                ("kv", 0): (50, 5000, idle(s256=950), idle(s1024=50), 100, 30),
                ("state", 1): (50, 5000, idle(s256=400), zero, 100, 10),
            }
        )
    )
    assert roomy["why"]["lost_share"] == pytest.approx(0.05)
    assert not any("dropped by then" in line for line in roomy["text"])
    # a store that does not count the keys it dropped cannot tell
    assert autotune.tune(a_profile(lost=False))["why"]["lost_share"] is None


def test_a_short_store_weighs_whole_classes_against_the_chain_keys_they_displace():
    """A key stays 400 s and the chain's keys are asked for again after 512 to 1,024 s: the last
    second the store holds a key brings nothing, so a class with any read pays that price, and
    state.32, read within 256 s, would only be dropped from then on. It holds half of the
    store for those few reads; without it a key stays 800 s and more than half of the chain
    keys put again would have been there: it is cut whole. (state.1 is the caller's.)"""
    zero = idle()
    got = autotune.tune(
        profile(
            {
                ("kv", 0): (40, 4000, idle(s256=100), idle(s1024=2000), 0, 12),
                ("state", 1): (20, 2000, idle(s256=900), zero, 0, 8),
                ("state", 32): (40, 4000, idle(s256=20), zero, 0, 20),
            }
        ),
        protect=("umbp.state.1",),
    )
    assert got["values"] == {"umbp.state.32.admit": False}
    assert got["why"]["short_cut"] == ["umbp.state.32"]
    assert got["why"]["stays_after_s"] == pytest.approx(800.0)
    assert any(
        "umbp.state.32 held 20.0 GB" in line and "the store is short of space" in line
        for line in got["text"]
    )
    # with room for what is asked for again there is nothing to weigh: the class pays its way
    roomy = autotune.tune(
        profile(
            {
                ("kv", 0): (40, 4000, idle(s256=2100), zero, 0, 12),
                ("state", 1): (20, 2000, idle(s256=900), zero, 0, 8),
                ("state", 32): (40, 4000, idle(s512=200), zero, 0, 20),
            }
        ),
        protect=("umbp.state.1",),
    )
    assert roomy["values"] == {} and "short_cut" not in roomy["why"]


def test_a_store_that_gives_nothing_back_is_judged_by_the_chain_keys_put_again():
    """Full thrash: no key is read at all, and every chain key is put again after it was dropped.
    That is what was asked of the store: the checkpoint class that holds half of it for no read
    is cut, and the result says how long a key stays then. With no key asked for again in any
    way there is nothing to judge by."""
    zero = idle()
    got = autotune.tune(
        profile(
            {
                ("kv", 0): (40, 4000, zero, idle(s1024=2000), 0, 12),
                ("state", 1): (20, 2000, zero, zero, 0, 8),
                ("state", 32): (40, 4000, zero, zero, 0, 20),
            }
        ),
        protect=("umbp.state.1",),
    )
    assert got["values"] == {"umbp.state.32.admit": False}
    assert got["why"]["lost_share"] == 1.0
    assert got["why"]["stays_after_s"] == pytest.approx(800.0)
    assert any("none of what it held" in line for line in got["text"])
    silent = autotune.tune(
        profile(
            {
                ("kv", 0): (40, 4000, zero, zero, 0, 12),
                ("state", 32): (40, 4000, zero, zero, 0, 20),
            }
        )
    )
    assert silent["values"] == {} and "no key was asked for again" in silent["text"][0]


def test_a_store_that_does_not_count_lost_keys_reports_the_idle_time_of_its_reuses():
    """An older state has no lost_by_idle: the idle time is of the reuses alone (the keys it kept
    long enough to give back), which reads the store's own lifetime at the most."""
    got = autotune.tune(a_profile(lost=False))
    assert got["why"]["demand_idle_s"] == 512 and got["why"]["asked_again"] == 910
    # it has seen no key idle longer than its keys stay: the 9.1 MB/s are of 256 to 400 s
    assert got["why"]["price_per_s"] == pytest.approx(9.1e6 / 144 / 1e8)
    assert got["values"] == {
        "umbp.state.20.admit": False,
        "umbp.state.30.admit": False,
    }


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
    assert got["after"]["store_lasts_s"] == pytest.approx(40 / 0.06)
    assert got["ratio"]["reuses_per_s"] == pytest.approx(1900 / 910)
    assert got["ratio"]["stored_bytes_per_s"] == pytest.approx(0.6)


def test_the_command_line_tunes_a_profile_without_a_store(tmp_path, capsys):
    path = tmp_path / "profile.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in a_profile()))
    umbp_entry.main(["tune", "--profile", str(path)])
    out = capsys.readouterr()
    ops = [json.loads(line) for line in out.out.splitlines()]
    assert [op["pool"] for op in ops] == ["state"]
    assert ops[0]["table"]["rules"]["30"]["admit"] is False
    assert "umbp.state.30 held 5.0 GB" in out.err and "no longer stored" in out.err
    # a protected class keeps its rule
    umbp_entry.main(["tune", "--profile", str(path), "--protect", "umbp.state.30"])
    ops = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "30" not in ops[0]["table"]["rules"] and "20" in ops[0]["table"]["rules"]
