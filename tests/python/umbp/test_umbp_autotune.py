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
"""Store-free checks of the profile, optimizer and CLI interfaces."""

import json

import pytest

from mori import umbp_entry
from mori.umbp_tuning import autotune, catalog, optimize, state
from test_umbp_optimize import BUDGET, GB, PROTECTED, SPENT, idle, profile


@pytest.mark.parametrize("full, tag", [(True, "20"), (False, "30")])
def test_tune_returns_the_same_decision_and_tables_as_the_optimizer(full, tag):
    samples = profile(full=full)
    options = dict(
        tiers=("DRAM", "SSD"),
        protect=PROTECTED,
        controls=("demote",),
        policy="review",
        top_k=2,
        facts={BUDGET: 8, SPENT: 0},
    )
    got = autotune.tune(samples, **options)
    assert got == optimize.tune(samples, **options)
    assert got["values"] == {f"umbp.state.{tag}.demote": False}
    assert got["tables"]["state"]["policy"] == "review"


def test_tune_writes_nothing_for_missing_evidence_or_only_chain_classes():
    samples = profile(full=True)
    for result in (
        autotune.tune(samples[:1]),
        autotune.tune(samples, facts={BUDGET: 8}),
        autotune.tune(samples, chain=("kv", "state")),
    ):
        assert result["values"] == result["tables"] == {}
        assert not list(autotune.ops(result["tables"]))


def test_tune_keeps_a_path_to_the_lower_tier_even_under_a_tight_budget():
    # Stopping every non-chain class from spilling would fit this budget,
    # but the state pool must keep at least one class able to reach SSD.
    result = autotune.tune(
        profile(full=True), controls=("demote",), facts={BUDGET: 1, SPENT: 0}
    )
    assert result["why"]["decision"]["outcome"] == "no policy fits"
    assert result["values"] == result["tables"] == {}
    assert not result["items"]


def test_a_window_reads_rates_last_values_and_series_with_more_labels():
    prof = profile(full=True)
    facts = state.facts(prof[-1]["state"])
    v, seconds = autotune.window(catalog.catalog(facts), prof[0], prof[-1])
    assert seconds == 1000.0
    assert v["umbp.state.30.admitted_bytes_per_s"] == pytest.approx(10e6)
    assert v["umbp.kv.0.reuse_by_idle_per_s.7"] == pytest.approx(0.5)
    assert (
        v["umbp.DRAM.capacity_bytes"] == 10 * GB
    )  # the page's series has a node label too
    assert v["umbp.DRAM.fill"] == pytest.approx(0.95)
    # a counter that went down: the store restarted, the window cannot tell
    back = profile(full=True)
    back[0]["state"]["pools"]["state"]["classes"]["30"]["admitted_bytes"] = 60 * GB
    v, _ = autotune.window(catalog.catalog(facts), back[0], back[-1])
    assert v["umbp.state.30.admitted_bytes_per_s"] is None


def test_comparison_skips_warmup_when_capacity_is_reported():
    samples = profile(full=True, times=(0, 500, 1000))
    used = 'mori_umbp_client_capacity_used_bytes{tier="DRAM",node="store"}'
    samples[0]["page"][used] = GB
    assert autotune.outcome(samples)["seconds"] == 500
    for sample in samples:
        sample["page"] = {}
    assert autotune.outcome(samples)["seconds"] == 1000


def test_a_profile_is_recorded_and_read_back(tmp_path):
    prof, clock, lines = profile(full=True), [0.0], []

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
    assert autotune.load(str(states), str(pages)) == prof


def test_two_profiles_are_compared():
    before, after = profile(full=True), profile(full=True)
    # The store declines new keys from two classes and serves more chain reads.
    for tag in ("20", "30"):
        first, last = (s["state"]["pools"]["state"]["classes"][tag] for s in after)
        for field in ("admitted", "admitted_bytes"):
            last[field] = first[field]
        last["reuse_by_idle"] = idle()
    after[1]["state"]["pools"]["kv"]["classes"]["0"]["reuse_by_idle"] = idle(s1024=1500)
    got = autotune.compare(before, after)
    assert got["before"]["store_lasts_s"] == pytest.approx(400.0)
    assert got["after"]["store_lasts_s"] == pytest.approx(40 / 0.06)
    assert got["ratio"]["reuses_per_s"] == pytest.approx(1900 / 1510)
    assert got["ratio"]["stored_bytes_per_s"] == pytest.approx(0.6)


def test_the_command_line_tunes_a_profile_without_a_store(tmp_path, capsys):
    path = tmp_path / "profile.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in profile(full=True)))
    umbp_entry.main(["tune", "--profile", str(path)])
    out = capsys.readouterr()
    ops = [json.loads(line) for line in out.out.splitlines()]
    assert [op["pool"] for op in ops] == ["state"]
    assert "1" in ops[0]["table"]["rules"]
    assert "Cache reads" in out.err
    # A protected class keeps its rule, by the library's name or the document's.
    for name in ("umbp.state.1", "state.1"):
        umbp_entry.main(["tune", "--profile", str(path), "--protect", name])
        ops = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert set(ops[0]["table"]["rules"]) == {"20", "30"}


def test_cli_checks_ssd_accounting_before_exporting_a_table(tmp_path, capsys):
    path = tmp_path / "profile.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in profile()))
    args = ["tune", "--profile", str(path), "--protect", "umbp.state.1", "--facts"]
    umbp_entry.main([*args, json.dumps({BUDGET: 8})])
    out = capsys.readouterr()
    assert not out.out and SPENT in out.err

    umbp_entry.main([*args, json.dumps({BUDGET: 8, SPENT: 0})])
    op = json.loads(capsys.readouterr().out)
    assert op["pool"] == "state" and op["table"]["rules"]["30"]["demote"] is False
