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
"""PoolReplay through the Python binding: the calls, rejected input, a fork."""

import json
import os

import pytest

umbp = pytest.importorskip("mori.umbp")

PoolReplay = getattr(umbp, "PoolReplay", None)
if PoolReplay is None:
    pytest.skip("mori.umbp was built without PoolReplay", allow_module_level=True)

KIB = 1024
MIB = 1024 * KIB
OBJECT = 256 * KIB


def _store(dram=8 * MIB, ssd=32 * MIB):
    return PoolReplay(
        tiers=[
            {"name": "dram", "medium": "dram", "bytes": dram},
            {"name": "ssd", "medium": "ssd", "bytes": ssd, "high": 0.95, "low": 0.90},
        ],
        page_size=64 * KIB,
    )


def _threads():
    return len(os.listdir("/proc/self/task"))


def _play(replay, first, last):
    """Turns first..last of a small trace: read a window back, put what is gone
    and one new key, run the background work. Returns what the reads found."""
    found = []
    for turn in range(first, last):
        replay.set_time(turn * 2.0)
        window = [f"key-{i:05d}" for i in range(max(0, turn - 60), turn, 7)]
        read = replay.read(window)
        found.extend(read)
        put = [key for key, tier in zip(window, read) if tier < 0][:2]
        put.append(f"key-{turn:05d}")
        replay.put(put, OBJECT, pool="kv", tags=[len(key) % 3 for key in put])
        replay.settle()
    return found


def test_the_calls_round_trip():
    threads = _threads()
    replay = _store()
    assert replay.now() == 0.0
    replay.set_time(12.5)
    replay.set_time(3.0)  # time does not go back
    assert replay.now() == 12.5

    replay.set_rules("kv", json.dumps({"rules": {"9": {"admit": False}}}))
    # 1 stored, 2 declined by the rule, 3 already there, 0 no room for it.
    assert replay.put(["a", "b", "a"], OBJECT, pool="kv", tags=[1, 9, 1]) == [1, 2, 3]
    assert replay.put(["big"], [64 * MIB]) == [0]
    assert replay.put(["c", "d"], [OBJECT, 2 * OBJECT], pool="kv", tags=1) == [1, 1]
    assert replay.put(["cold"], OBJECT, pool="kv", tags=2, labels=[77], tier="ssd") == [
        1
    ]

    assert replay.where(["a", "cold", "b"]) == [0, 1, -1]
    assert replay.read(["a", "cold", "b"]) == [0, 1, -1]
    assert replay.exists_prefix(["a", "c", "b", "d"]) == 2
    assert replay.retag("kv", ["a", "b"], 5) == 1
    assert replay.remove(["c", "b"]) == 1
    assert replay.where(["c"]) == [-1]

    state = json.loads(replay.state())
    assert set(state) == {
        "eviction_watermarks",
        "idle_bucket_upper_s",
        "now_unix_s",
        "pools",
        "started_unix_s",
    }
    assert state["now_unix_s"] - state["started_unix_s"] == 12.5
    classes = state["pools"]["kv"]["classes"]
    assert classes["9"]["declined"] == 1
    assert classes["5"]["live"]["DRAM"]["keys"] == 1
    assert classes["2"]["live"]["SSD"] == {"keys": 1, "bytes": OBJECT}
    assert classes["1"]["reads_by_tier"] == {"DRAM": 1}
    assert state["eviction_watermarks"]["ssd"] == {
        "tier": "SSD",
        "high": 0.95,
        "low": 0.9,
    }

    # A class that promotes on read is copied up before the read is served:
    # the read answers DRAM and is counted for the SSD, where the key was.
    replay.set_rules("kv", json.dumps({"rules": {"2": {"promote": "on_read"}}}))
    assert replay.read(["cold"]) == [0]
    promoted = json.loads(replay.state())["pools"]["kv"]["classes"]["2"]
    assert promoted["promoted"] == 1 and promoted["reads_by_tier"] == {"SSD": 2}

    # Lower watermarks take effect at the next settle.
    assert replay.put([f"fill-{i}" for i in range(20)], OBJECT) == [1] * 20
    assert replay.settle() == 0
    replay.set_watermarks("dram", 0.5, 0.25)
    assert replay.settle() > 0
    dram, ssd = replay.usage()
    assert dram["name"] == "dram" and dram["capacity_bytes"] == 8 * MIB
    assert dram["used_bytes"] <= 2 * MIB
    assert ssd["name"] == "ssd" and ssd["used_bytes"] > 4 * MIB
    assert _threads() == threads, "the replay started a thread"


def test_rejected_input_raises_value_error():
    replay = _store()
    with pytest.raises(ValueError, match="weight"):
        replay.set_rules("kv", json.dumps({"rules": {"1": {"weight": 0}}}))
    with pytest.raises(ValueError, match="low"):
        replay.set_watermarks("dram", 0.5, 0.9)
    with pytest.raises(ValueError, match="tape"):
        replay.put(["x"], OBJECT, tier="tape")
    with pytest.raises(ValueError, match="sizes"):
        replay.put(["x", "y"], [OBJECT, OBJECT, OBJECT])
    with pytest.raises(ValueError, match="medium"):
        PoolReplay(tiers=[{"name": "t", "medium": "tape", "bytes": MIB}])
    with pytest.raises(ValueError, match="colour"):
        PoolReplay(tiers=[{"name": "t", "medium": "dram", "bytes": MIB, "colour": 1}])
    with pytest.raises(ValueError, match="watermark"):
        PoolReplay(
            tiers=[
                {"name": "t", "medium": "dram", "bytes": MIB, "high": 0.5, "low": 0.9}
            ]
        )
    with pytest.raises(ValueError):
        PoolReplay(tiers=[])
    # The table in force stays, and the store goes on working.
    assert replay.put(["x"], OBJECT, pool="kv", tags=1) == [1]


def test_two_stores_of_other_sizes_side_by_side():
    small, large = _store(4 * MIB, 16 * MIB), _store(16 * MIB, 64 * MIB)
    _play(small, 0, 150)
    _play(large, 0, 150)
    assert [tier["capacity_bytes"] for tier in small.usage()] == [4 * MIB, 16 * MIB]
    assert [tier["capacity_bytes"] for tier in large.usage()] == [16 * MIB, 64 * MIB]
    again = _store(4 * MIB, 16 * MIB)
    _play(again, 0, 150)
    assert json.loads(again.state()) == json.loads(small.state())
    assert json.loads(large.state()) != json.loads(small.state())


def test_a_forked_child_continues_as_the_parent_does():
    replay = _store()
    _play(replay, 0, 150)
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        status = 1
        try:
            os.close(read_end)
            found = _play(replay, 150, 300)
            report = {"found": found, "state": json.loads(replay.state())}
            report["usage"] = replay.usage()
            with os.fdopen(write_end, "w") as out:
                json.dump(report, out)
            status = 0
        finally:
            os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end) as reports:
        report = json.load(reports)
    assert os.waitpid(child, 0)[1] == 0

    # The parent's store is where it was at the fork, and plays on the same way.
    found = _play(replay, 150, 300)
    assert report["found"] == found
    assert report["state"] == json.loads(replay.state())
    assert report["usage"] == replay.usage()
    classes = report["state"]["pools"]["kv"]["classes"]
    assert sum(cls["demoted"] for cls in classes.values()) > 100
    assert sum(cls["dropped"] for cls in classes.values()) > 50
