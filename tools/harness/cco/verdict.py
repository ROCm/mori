#!/usr/bin/env python3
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
"""One noise band and one verdict, for every arm the harness times.

``ab.py`` judges a difference with a 1% floor under the noise and a sign that must hold
in every round. Any other tool that times arms calls this module too, so the same pair
of numbers cannot be a regression to one tool and a tie to another.

The band is a fraction, not a percentage. Its floor exists because a GPU node does not
hold still below it: ``NOISE_FLOOR`` is the smallest difference a tool will call
real, whatever a quiet A/A pair happens to show.

The words, lower is better (cco-fusion "Decide and score", ep-kernel step 8):

    keep          median gain exceeds the noise, and faster in every round
    more-rounds   faster everywhere but by under twice the noise, with fewer than 5 rounds
    reject        within the noise: no measured difference
    slower        slower by more than the noise
    inconclusive  faster in some rounds and not others, or fewer than 3 rounds
    incomplete    a run failed: fix that first

``reject`` and ``slower`` both mean the candidate is not kept; only ``slower`` is a
regression, which a check that a default path did not change must fail on.
"""

import statistics

#: The smallest difference either tool calls real, as a fraction.
NOISE_FLOOR = 0.01

#: Rounds below which a verdict is inconclusive, and below which a thin win needs more.
MIN_ROUNDS = 3
ENOUGH_ROUNDS = 5


def spread(xs):
    """(max - min) / median of a series, as a fraction; 0 for fewer than two values."""
    return (max(xs) - min(xs)) / statistics.median(xs) if len(xs) > 1 else 0.0


def noise_band(series=(), aa_diffs=None):
    """(fraction, source): how large a difference this measurement cannot resolve.

    ``series``: one list of times per arm, each over rounds. ``aa_diffs``: the per-round
    |A - A| / mean of a baseline run twice in the same launch, the more direct estimate
    where a tool has one. The floor applies to both.
    """
    if aa_diffs:
        measured, source = (
            statistics.median(aa_diffs),
            "A/A difference, median over rounds",
        )
    else:
        spreads = [spread(list(xs)) for xs in series if xs]
        if not spreads:
            return NOISE_FLOOR, f"the {NOISE_FLOOR:.0%} floor (nothing measured)"
        measured, source = max(spreads), "spread across rounds"
    if measured < NOISE_FLOOR:
        return (
            NOISE_FLOOR,
            f"the {NOISE_FLOOR:.0%} floor (measured {measured:.1%}, {source})",
        )
    return measured, source


def verdict(base, cand, noise=None):
    """(word, why, info) for one point, from {round: value} paired by round."""
    if None in base.values() or None in cand.values():
        return "incomplete", "a run failed; fix it before reading the numbers", {}
    common = sorted(set(base) & set(cand))
    deltas = [cand[r] / base[r] - 1 for r in common]
    if len(deltas) < MIN_ROUNDS:
        return "inconclusive", f"{len(deltas)} rounds; need at least {MIN_ROUNDS}", {}
    if noise is None:
        noise, _ = noise_band([list(base.values()), list(cand.values())])
    med = statistics.median(deltas)
    faster = sum(d < 0 for d in deltas)
    info = {
        "delta": med,
        "noise": noise,
        "faster_rounds": faster,
        "rounds": len(deltas),
    }
    if abs(med) <= noise:
        return "reject", f"{med:+.1%} is within the noise {noise:.1%}", info
    if med > 0:
        return "slower", f"{med:+.1%} (noise {noise:.1%})", info
    if faster != len(deltas):
        return (
            "inconclusive",
            f"faster in {faster} of {len(deltas)} rounds; the sign must hold in every round",
            info,
        )
    if -med < 2 * noise and len(deltas) < ENOUGH_ROUNDS:
        return (
            "more-rounds",
            f"{med:+.1%} is under twice the noise {noise:.1%}: run {ENOUGH_ROUNDS} rounds",
            info,
        )
    return "keep", f"{med:+.1%}, faster in every round, noise {noise:.1%}", info
