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
"""The shared harness's ab.py on the CPU: the verdict and how a run's results
become points. No benchmark is launched."""

import importlib.util
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[4] / "tools" / "harness" / "cco"
_spec = importlib.util.spec_from_file_location("agents_harness_ab", HARNESS / "ab.py")
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


def rounds(*values):
    return dict(enumerate(values, 1))


@pytest.mark.parametrize(
    "base, cand, want",
    [
        ((100, 100, 100), (90, 90, 90), "keep"),
        # inside the 1% floor: no measured difference
        ((100, 100, 100), (100.5, 99.8, 100.2), "reject"),
        # a regression is not "no change"
        ((100, 100, 100), (105, 106, 105), "slower"),
        # -1.5%: past the noise, under twice it, and only 3 rounds
        ((100, 100, 100), (98.5, 98.6, 98.4), "more-rounds"),
        # the same margin over 5 rounds
        ((100,) * 5, (98.5, 98.6, 98.4, 98.5, 98.5), "keep"),
        # -12% against 9% noise, but round 3 is slower: the sign must hold
        ((100, 100, 91), (88, 88, 92), "inconclusive"),
        ((100, 100), (90, 90), "inconclusive"),
        ((100, None, 100), (90, 90, 90), "incomplete"),
        ((100, 100, 100), (90, None, 90), "incomplete"),
    ],
)
def test_verdict(base, cand, want):
    assert ab.verdict(rounds(*base), rounds(*cand))[0] == want


def test_verdict_pairs_by_round():
    # rounds 2 and 3 are the only ones both arms have: not enough to judge
    got = ab.verdict({1: 100, 2: 100, 3: 100}, {2: 90, 3: 90, 4: 90})
    assert got[0] == "inconclusive" and "2 rounds" in got[1]


def test_verdict_noise_is_the_wider_arm():
    # the candidate is 5% faster, but the baseline's own rounds differ by 6%
    v, _, info = ab.verdict(rounds(100, 103, 106), rounds(97, 98, 99))
    assert v == "reject" and info["noise"] == pytest.approx(6 / 103)


ROWS = [
    {"mode": "graph", "m": 64, "pair_us": 10.0},
    {"mode": "eager", "m": 64, "pair_us": 20.0},
    {"mode": "graph", "m": 2048, "pair_us": 30.0},
]


def test_points_select_and_key():
    got, why = ab.points(ROWS, {"mode": "graph"}, ["m"], None)
    assert got == {("64",): 10.0, ("2048",): 30.0} and why == ""


def test_points_refuses_two_results_for_one_point():
    got, why = ab.points(ROWS, {}, ["m"], None)
    assert got is None and "two results" in why


def test_points_refuses_no_match_and_no_number():
    assert ab.points(ROWS, {"mode": "none"}, ["m"], None)[0] is None
    got, why = ab.points([{"m": 64, "note": "x"}], {}, ["m"], None)
    assert got is None and "no numeric" in why


def test_metric_default_order_and_sum():
    rec = {"max_rank_time_us": 3.0, "us": 2.0, "pair_us": 1.0}
    assert ab.value(rec, None) == 3.0
    rec = {"dispatch_lat_us": 4.0, "combine_lat_us": 6.0}
    assert ab.value(rec, "dispatch_lat_us+combine_lat_us") == 10.0
    assert ab.value(rec, "dispatch_lat_us+missing") is None
