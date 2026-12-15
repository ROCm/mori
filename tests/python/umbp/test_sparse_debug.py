# SPDX-License-Identifier: MIT
# Copyright Advanced Micro Devices, Inc.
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
