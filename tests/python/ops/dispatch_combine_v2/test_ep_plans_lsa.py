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
"""The intranode plans refuse a cco window whose LSA team does not hold every rank."""

from types import SimpleNamespace

import pytest

import mori.cco.communicator as communicator
from mori.ops.dispatch_combine_v2 import ep_plans


class _Plan:
    _kernel = "ep_dispatch"

    def __init__(self, world_size):
        self.info = {"worldSize": world_size}
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def lsa_of_window(monkeypatch):
    teams = {}
    monkeypatch.setattr(
        communicator,
        "communicator_of_window",
        lambda handle: (
            SimpleNamespace(lsa_size=teams[handle]) if handle in teams else None
        ),
    )
    return teams


def test_refuses_a_team_smaller_than_the_plan(lsa_of_window):
    lsa_of_window[0x1000] = (
        4  # two hosts of 4, fabric off: each rank maps only its host
    )
    plan = _Plan(8)
    with pytest.raises(ValueError, match="only 4 are in this rank's LSA team"):
        ep_plans._check_lsa_covers_world(plan, SimpleNamespace(handle=0x1000))
    assert plan.closed


def test_accepts_a_team_that_holds_every_rank(lsa_of_window):
    lsa_of_window[0x1000] = 8
    plan = _Plan(8)
    ep_plans._check_lsa_covers_world(plan, SimpleNamespace(handle=0x1000))
    assert not plan.closed


@pytest.mark.parametrize(
    "arena", [None, SimpleNamespace(handle=0), SimpleNamespace(handle=0x2000)]
)
def test_skips_arenas_that_are_not_cco_windows(lsa_of_window, arena):
    plan = _Plan(8)
    ep_plans._check_lsa_covers_world(plan, arena)
    assert not plan.closed
