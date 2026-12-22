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
"""tools/harness/cco/verdict.py: the one noise band and the one verdict table.

Every harness tool that times arms judges through this module, so these cases are the
contract between them: the same pair of numbers must get the same word from any tool.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[4] / "tools" / "harness" / "cco"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"cco_harness_{name}", HARNESS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verdict = _load("verdict")
ab = _load("ab")


def series(*values):
    return {i: v for i, v in enumerate(values)}


def test_spread_is_a_fraction_of_the_median():
    assert verdict.spread([100.0]) == 0.0
    assert verdict.spread([98.0, 100.0, 102.0]) == pytest.approx(4 / 100)


@pytest.mark.parametrize(
    "base, cand, word",
    [
        # faster by more than the noise in every round
        (series(100, 100, 100), series(90, 90, 90), "keep"),
        # within the noise: no measured difference
        (series(100, 100, 100), series(99.5, 99.5, 99.5), "reject"),
        (series(100, 100, 100), series(100.5, 100.5, 100.5), "reject"),
        # slower by more than the noise
        (series(100, 100, 100), series(105, 105, 105), "slower"),
        # fewer than three rounds
        (series(100, 100), series(90, 90), "inconclusive"),
        # faster everywhere, but by under twice the noise, with fewer than five rounds
        (series(100, 100, 100), series(98.5, 98.5, 98.5), "more-rounds"),
    ],
)
def test_the_verdict_table(base, cand, word):
    assert verdict.verdict(base, cand)[0] == word


def test_a_sign_that_does_not_hold_in_every_round_is_inconclusive():
    # with a band of its own (a caller may pass a band of its own), a flipped round is not a win
    base, cand = series(100, 100, 100), series(95, 95, 102)
    assert verdict.verdict(base, cand, noise=0.01)[0] == "inconclusive"


def test_a_thin_win_is_kept_once_five_rounds_show_it():
    base, cand = series(*[100] * 5), series(*[98.5] * 5)
    assert verdict.verdict(base, cand)[0] == "keep"


def test_a_failed_run_is_incomplete_not_a_tie():
    assert (
        verdict.verdict(series(100, None, 100), series(90, 90, 90))[0] == "incomplete"
    )
    assert (
        verdict.verdict(series(100, 100, 100), series(90, None, 90))[0] == "incomplete"
    )


def test_the_band_never_goes_under_the_floor():
    quiet, source = verdict.noise_band([[100.0, 100.1, 100.0]])
    assert quiet == verdict.NOISE_FLOOR and "floor" in source
    loud, source = verdict.noise_band([[95.0, 100.0, 105.0]])
    assert loud == pytest.approx(10 / 100) and source == "spread across rounds"
    # an A/A pair is the more direct estimate, and is floored the same way
    aa, source = verdict.noise_band([[100.0, 100.0]], aa_diffs=[0.03, 0.05])
    assert aa == pytest.approx(0.04) and source.startswith("A/A")
    assert verdict.noise_band([], aa_diffs=[0.001])[0] == verdict.NOISE_FLOOR
    assert verdict.noise_band([])[0] == verdict.NOISE_FLOOR


def test_a_wider_band_makes_a_win_a_tie():
    base, cand = series(100, 100, 100), series(95, 95, 95)
    assert verdict.verdict(base, cand)[0] == "keep"
    assert verdict.verdict(base, cand, noise=0.10)[0] == "reject"


def test_ab_judges_through_this_module():
    """The point of the module: one implementation, not several that agree today."""
    shared = str(HARNESS / "verdict.py")
    assert ab._verdict.__file__ == shared
    assert ab.NOISE_FLOOR == verdict.NOISE_FLOOR
    case = (series(100, 100, 100), series(98.5, 98.5, 98.5))
    assert ab.verdict(*case)[0] == verdict.verdict(*case)[0] == "more-rounds"
