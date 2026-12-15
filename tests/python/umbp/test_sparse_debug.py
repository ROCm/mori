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
import pytest
from mori.umbp_sparse.telemetry import observations, simulate


def test_cold_suffix_and_reuse_distance():
    raw = [[[2, 0, 1, 1, 3, 4, -1]], [[3, 1, 3, 2]], [[4, 2, 2, 1]]]
    records = list(observations(raw, 0, "a", 4, 4))
    assert records[0]["duplicates"] == records[0]["suffix"] == 1
    assert [r["refill_bytes"] for r in records] == [8192, 4096, 4096]
    records.extend(observations(raw, 0, "b", 4, 4))
    data = list(simulate(records, 2, 3))
    assert [(r["hbm"], r["dram"], r["ssd"]) for r in data] == [
        (0, 0, 2),
        (1, 0, 1),
        (1, 1, 0),
    ] * 2
    assert sum(r["ssd"] for r in simulate(records, 0, 0)) == 12


def test_rank_layer_row_and_epoch_are_part_of_identity():
    records = [
        r
        for rank in [0, 1]
        for layer in [4, 5]
        for r in observations([[[1, 0, 0], [1, 0, 0]]], rank, "a", layer, 2)
    ]
    assert sum(r["ssd"] for r in simulate(records, 16, 16)) == 8
    with pytest.raises(ValueError, match="counters"):
        list(observations([[[2, 0, 1, 1]]], 0, "a", 4, 4))
    with pytest.raises(ValueError, match="duplicate"):
        list(simulate(records * 2, 1, 1))
