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
"""The ordered family band list selects what the two-family selection did."""

import pytest

from mori.ops.dispatch_combine_v2 import hip_tuning_configs as tuning
from mori.ops.dispatch_combine_v2.hip_backend import EpDispatchCombineOpHip

from test_active_qp_config import config, tables, write_tables  # noqa: F401


def two_family_pick(cfg, num_tokens, max_tokens):
    """The selection before the band list: v2_ll's truncated schedule at or
    below the auto crossover, v2's full schedule otherwise."""
    if cfg.internode_kernel != "auto":
        return tuning.pick_bucket(tuning.resolve_schedule(cfg), num_tokens)
    ll = []
    for row in tuning.resolve_schedule(cfg, kernel_family="v2_ll"):
        ll.append(row)
        if row.max_tokens is None or row.max_tokens >= cfg.internode_auto_ll_max_tokens:
            break
    if max_tokens is not None and max_tokens <= cfg.internode_auto_ll_max_tokens:
        return tuning.pick_bucket(tuple(ll), num_tokens)
    return tuning.pick_bucket(
        tuning.resolve_schedule(cfg, kernel_family="v2"), num_tokens
    )


def op_for(cfg):
    op = object.__new__(EpDispatchCombineOpHip)
    op.cfg = cfg
    op._active_qps_override = None
    op._set_bands(tuning.resolve_band_schedules(cfg))
    return op


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("family", ["auto", "v2", "v2_ll"])
@pytest.mark.parametrize("crossover", [0, 8, 16, 64, 512])
def test_bands_select_what_two_families_did(family, crossover):
    cfg = config(internode_kernel=family, internode_auto_ll_max_tokens=crossover)
    op = op_for(cfg)
    for num_tokens in range(1, cfg.max_num_inp_token_per_rank + 1):
        for peak in (None, num_tokens, crossover, crossover + 1, 4096):
            assert op.kernel_config(num_tokens, peak) == two_family_pick(
                cfg, num_tokens, peak
            )
            assert (
                tuning.internode_kernel_family(cfg, max_tokens=peak)
                == op.kernel_config(num_tokens, peak).dispatch.family
            )


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("family", ["auto", "v2", "v2_ll"])
def test_peak_limit_is_the_last_ceiling(family):
    op = op_for(config(internode_kernel=family, internode_auto_ll_max_tokens=16))
    assert op._peak_limit(False) == (16 if family == "auto" else None)


def test_auto_bands_are_ordered_with_an_open_tail():
    bands = tuning.internode_family_bands(config(internode_auto_ll_max_tokens=32))
    assert bands == (("v2_ll", 32), ("v2", None))
    assert tuning.internode_family_bands(config(internode_kernel="v2")) == (
        ("v2", None),
    )


def test_band_for_takes_the_first_covering_band():
    entry = lambda f: tuning.ScheduleEntry(  # noqa: E731
        None, tuning.KernelConfig(f, 1, 1), tuning.KernelConfig(f, 1, 1)
    )
    bands = tuple(
        tuning.ScheduleBand(f, c, (entry(f),))
        for f, c in (("a", 4), ("b", 16), ("c", None))
    )
    picks = {
        peak: tuning.band_for(bands, peak).family for peak in (None, 1, 4, 5, 16, 17)
    }
    assert picks == {None: "c", 1: "a", 4: "a", 5: "b", 16: "b", 17: "c"}


@pytest.mark.usefixtures("tables")
def test_ll_schedule_is_the_v2_ll_band():
    cfg = config(internode_auto_ll_max_tokens=16)
    bands = tuning.resolve_band_schedules(cfg)
    assert tuning.resolve_ll_schedule(cfg) == bands[0].rows
    assert tuning.resolve_ll_schedule(config(internode_kernel="v2")) == ()


def test_kiwi_is_an_internode_family_by_name_only():
    assert config(internode_kernel="kiwi").internode_kernel == "kiwi"
    assert "kiwi" not in tuning.internode_kernel_families(config())
    with pytest.raises(ValueError, match="kiwi"):
        config(world_size=8, gpu_per_node=8, internode_kernel="kiwi")
    with pytest.raises(ValueError, match="low_latency"):
        config(internode_kernel="kiwi", low_latency=True)
