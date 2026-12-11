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


class _Compiled(Exception):
    """Raised by the stubbed JIT plan constructor: the check let the plan through."""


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


@pytest.fixture
def no_jit(monkeypatch):
    def compile_(self, **kwargs):
        raise _Compiled

    monkeypatch.setattr(ep_plans._EpDispatchJitPlan, "__init__", compile_)
    monkeypatch.setattr(ep_plans._EpCombineJitPlan, "__init__", compile_)


def _args(handle, world_size=8):
    return {"arena": SimpleNamespace(handle=handle), "world_size": world_size}


def test_refuses_a_team_smaller_than_the_plan(lsa_of_window):
    lsa_of_window[0x1000] = 4  # two hosts of 4, fabric off: each rank maps its host
    with pytest.raises(ValueError, match="only 4 are in this rank's LSA team"):
        ep_plans._check_lsa_covers_world("ep_dispatch", _args(0x1000))


def test_accepts_a_team_that_holds_every_rank(lsa_of_window):
    lsa_of_window[0x1000] = 8
    ep_plans._check_lsa_covers_world("ep_dispatch", _args(0x1000))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 8},
        {"arena": None, "world_size": 8},
        _args(0),
        _args(0x2000),  # not a cco window
        {"arena": SimpleNamespace(handle=0x1000)},  # no world_size to check against
    ],
)
def test_skips_what_it_cannot_check(lsa_of_window, kwargs):
    lsa_of_window[0x1000] = 4
    ep_plans._check_lsa_covers_world("ep_dispatch", kwargs)


@pytest.mark.parametrize("plan", ["EpDispatchPlan", "EpCombinePlan"])
def test_plans_check_before_compiling(lsa_of_window, no_jit, plan):
    lsa_of_window[0x1000] = 4
    with pytest.raises(ValueError, match="LSA team"):
        getattr(ep_plans, plan)(**_args(0x1000))
    lsa_of_window[0x1000] = 8
    with pytest.raises(_Compiled):
        getattr(ep_plans, plan)(**_args(0x1000))
