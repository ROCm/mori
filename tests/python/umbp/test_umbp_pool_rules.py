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
"""Pool rules through the Python binding: classes, tables, state."""

import ctypes
import json
import time

import pytest

umbp = pytest.importorskip("mori.umbp")

UMBPClient = getattr(umbp, "UMBPClient", None)
UMBPConfig = getattr(umbp, "UMBPConfig", None)
if UMBPClient is None or UMBPConfig is None:
    pytest.skip(
        "mori.umbp was built without UMBPClient bindings", allow_module_level=True
    )


def _make_client(dram_capacity_bytes=4 * 1024 * 1024):
    config = UMBPConfig()
    config.dram.capacity_bytes = dram_capacity_bytes
    config.ssd.enabled = False
    return UMBPClient(config)


def _put(client, key, data, pool="", tag=0, label=0):
    return client.put_from_ptr(
        key, ctypes.addressof(data), len(data), pool=pool, tag=tag, label=label
    )


def test_a_declined_class_is_not_stored_until_its_rule_changes():
    client = _make_client()
    data = (ctypes.c_ubyte * 256)(*([7] * 256))

    client.set_pool_rules("state", json.dumps({"rules": {"9": {"admit": False}}}))
    assert not _put(client, "declined", data, "state", 9)
    assert not _put(client, "declined", data, "state", 9), "a retry is declined too"
    assert _put(client, "kept", data, "state", 1)
    assert _put(client, "unclassified", data)
    assert client.batch_exists(["declined", "kept", "unclassified"]) == [
        False,
        True,
        True,
    ]

    # Replace the table while the store runs.
    client.set_pool_rules("state", "{}")
    assert _put(client, "declined", data, "state", 9)
    assert client.exists("kept")

    assert client.clear()


def test_state_reports_tables_and_counters():
    client = _make_client()
    data = (ctypes.c_ubyte * 256)(*([7] * 256))
    out = (ctypes.c_ubyte * 256)()

    client.set_pool_rules(
        "kv", json.dumps({"policy": "from-test", "rules": {"3": {"weight": 4}}})
    )
    ptrs = [ctypes.addressof(data)] * 2
    sizes = [len(data)] * 2
    # One tag for all the keys of the batch, or one per key.
    assert client.batch_put_from_ptr(["a", "b"], ptrs, sizes, pool="kv", tags=[3])
    assert client.batch_put_from_ptr(["c", "d"], ptrs, sizes, pool="kv", tags=[5, 6])
    assert client.batch_put_from_ptr(["plain"], ptrs[:1], sizes[:1]) == [True]
    assert client.get_into_ptr("a", ctypes.addressof(out), len(out))

    state = json.loads(client.get_pool_rules_state())
    pool = state["pools"]["kv"]
    assert pool["table"]["policy"] == "from-test"
    assert pool["table"]["version"] == 1
    assert pool["table"]["rules"]["3"]["weight"] == 4
    counters = pool["classes"]["3"]
    assert counters["admitted"] == 2
    assert counters["reads"] == 1
    assert sum(counters["reuse_by_idle"]) == 1
    assert counters["live"]["DRAM"]["keys"] == 2
    assert len(state["idle_bucket_upper_s"]) == len(counters["reuse_by_idle"]) - 1
    assert pool["classes"]["5"]["admitted"] == 1
    assert pool["classes"]["6"]["admitted"] == 1

    # Tags that do not fit the batch fail it whole.
    assert client.batch_put_from_ptr(
        ["e", "f"], ptrs, sizes, pool="kv", tags=[1, 2, 3]
    ) == [False, False]
    # Re-tagging moves the keys stored with a class; "plain" has none.
    assert client.batch_set_key_class("kv", ["c", "plain", "absent"], [3]) == 1
    pool = json.loads(client.get_pool_rules_state())["pools"]["kv"]
    assert pool["classes"]["3"]["live"]["DRAM"]["keys"] == 3
    assert pool["classes"]["5"]["live"]["DRAM"]["keys"] == 0

    assert client.clear()


def test_a_batch_put_that_names_a_pool_without_tags_is_tag_zero():
    client = _make_client()
    data = (ctypes.c_ubyte * 256)(*([7] * 256))
    ptrs = [ctypes.addressof(data)] * 2
    sizes = [len(data)] * 2

    # As the single put's default tag is 0.  An empty tag list fits no batch,
    # and every key of the put would fail to store without saying why.
    assert client.batch_put_from_ptr(["a", "b"], ptrs, sizes, pool="kv") == [
        True,
        True,
    ]
    assert _put(client, "c", data, "kv")

    classes = json.loads(client.get_pool_rules_state())["pools"]["kv"]["classes"]
    assert classes["0"]["admitted"] == 3
    assert list(classes) == ["0"]


def test_a_malformed_table_is_rejected_with_the_reason():
    client = _make_client()
    client.set_pool_rules("state", json.dumps({"rules": {"1": {"weight": 2}}}))

    with pytest.raises(ValueError, match="weight"):
        client.set_pool_rules("state", json.dumps({"default": {"weight": 0}}))
    with pytest.raises(ValueError, match="unknown field"):
        client.set_pool_rules("state", json.dumps({"rule": {}}))

    state = json.loads(client.get_pool_rules_state())
    table = state["pools"]["state"]["table"]
    assert table["version"] == 1, "a rejected table must leave the old one in force"
    assert table["rules"]["1"]["weight"] == 2

    assert client.clear()


def test_a_dropped_key_that_is_put_again_is_counted_as_lost():
    client = _make_client(dram_capacity_bytes=1024 * 1024)
    data = (ctypes.c_ubyte * 65536)(*([7] * 65536))
    out = (ctypes.c_ubyte * 65536)()

    # the class comes with the put; a key that is not stored cannot be given one
    assert client.batch_set_key_class("state", ["k"], [9]) == 0
    assert _put(client, "k", data, "state", 9)
    assert client.get_into_ptr("k", ctypes.addressof(out), len(out))

    def counters():
        return json.loads(client.get_pool_rules_state())["pools"]["state"]["classes"][
            "9"
        ]

    # More than the DRAM holds: eviction, in the background, drops the oldest key.
    # The state is read to wait for it, because exists() would count as a use of "k".
    for i in range(300):
        _put(client, f"fill{i}", data)
        if counters()["dropped"]:
            break
        time.sleep(0.05)
    assert counters()["dropped"] == 1
    assert not client.exists("k")
    assert counters()["lost"] == 0

    for _ in range(300):  # the DRAM may still be full: wait for room
        if _put(client, "k", data, "state", 9):
            break
        time.sleep(0.05)
    after = counters()
    assert after["lost"] == 1
    assert sum(after["lost_by_idle"]) == 1
    assert after["reads_by_tier"] == {"DRAM": 1}
    assert after["read_bytes"] == len(data)
    assert after["read_bytes_by_tier"] == {"DRAM": len(data)}
    assert json.loads(client.get_pool_rules_state())["started_unix_s"] > 0

    assert client.clear()


def test_eviction_watermarks_are_replaced_while_the_store_runs():
    client = _make_client()

    def in_force():
        state = json.loads(client.get_pool_rules_state())
        assert state["now_unix_s"] >= state["started_unix_s"]
        return [
            (w["tier"], w["high"], w["low"])
            for w in state["eviction_watermarks"].values()
        ]

    assert [tier for tier, _, _ in in_force()] == ["DRAM"]
    client.set_eviction_watermarks("DRAM", 0.8, 0.6)
    assert in_force() == [("DRAM", 0.8, 0.6)]

    # A pair that is refused, or a medium this node does not have, changes nothing.
    with pytest.raises(ValueError, match="low < high"):
        client.set_eviction_watermarks("DRAM", 0.5, 0.7)
    with pytest.raises(ValueError, match="no SSD backend"):
        client.set_eviction_watermarks("SSD", 0.9, 0.5)
    with pytest.raises(ValueError, match="unknown tier"):
        client.set_eviction_watermarks("tape", 0.9, 0.5)
    with pytest.raises(ValueError, match="no 'absent' backend"):
        client.set_eviction_watermarks("backend:absent", 0.9, 0.5)
    assert in_force() == [("DRAM", 0.8, 0.6)]

    # One backend, by the name the state lists it under.
    (name,) = json.loads(client.get_pool_rules_state())["eviction_watermarks"]
    client.set_eviction_watermarks(f"backend:{name}", 0.7, 0.5)
    assert in_force() == [("DRAM", 0.7, 0.5)]

    assert client.clear()


def test_stored_objects_are_listed_with_the_labels_their_classes_came_with():
    import struct

    client = _make_client()
    data = (ctypes.c_ubyte * 256)(*([7] * 256))
    keys = [f"key-{i}" for i in range(40)]
    labels = [2**63 + i for i in range(40)]  # any 64 bits
    ptrs, sizes = [ctypes.addressof(data)] * 30, [len(data)] * 30
    assert (
        client.batch_put_from_ptr(
            keys[:30], ptrs, sizes, pool="kv", tags=[10], labels=labels[:30]
        )
        == [True] * 30
    )
    for key, label in zip(keys[30:], labels[30:]):  # the single put takes one label
        assert _put(client, key, data, "state", 1, label)
    assert _put(client, "unclassified", data)
    # labels that are not one a key are ignored whole, on a put as on a re-tag
    assert (
        client.batch_put_from_ptr(
            ["odd-0", "odd-1"], ptrs[:2], sizes[:2], pool="kv", tags=[30], labels=[77]
        )
        == [True] * 2
    )
    time.sleep(0.05)

    def listing(step):
        records, page, calls = b"", {"cursor": 0, "epoch": 0, "done": False}, 0
        while not page["done"]:
            # a long slice: how many calls a listing takes is then the step's doing alone,
            # not the scheduler's (the store ends a slice on the clock too)
            page = client.list_pool_objects(
                cursor=page["cursor"],
                epoch=page["epoch"],
                max_objects=step,
                slice_us=1000,
            )
            assert page is not None and not page["restarted"]
            records += page["records"]
            calls += 1
            assert calls < 1000
        return page, list(struct.iter_unpack("<QQIIIHBB", records)), calls

    page, objects, calls = listing(1000)
    assert page["pools"] == ["kv", "state"] and calls == 1
    assert page["now_unix_s"] == pytest.approx(time.time(), abs=5)
    # the unclassified key is not listed; the two with labels that did not fit have none
    assert sorted(o[0] for o in objects) == [0, 0] + labels
    assert [o[2] for o in objects if o[0] == 0] == [30, 30]
    objects = [o for o in objects if o[0]]
    for label, size, tag, idle_ms, age_ms, reads, pool, tier in objects:
        assert (pool, tag) == ((0, 10) if label < 2**63 + 30 else (1, 1))
        assert size >= 256 and tier == 2 and reads == 0  # DRAM
        assert 40 <= idle_ms <= 5000 and idle_ms <= age_ms <= 5000
    assert sorted(o[0] for o in listing(3)[1]) == [0, 0] + labels
    assert listing(3)[2] > 5
    # 0 asks for the default size of a step: the listing ends, it does not stand still
    assert sorted(o[0] for o in listing(0)[1]) == [0, 0] + labels
    # a class given again without labels leaves them; with labels they are replaced
    assert client.batch_set_key_class("kv", keys[:2], [20]) == 2
    assert client.batch_set_key_class("kv", keys[2:3], [20], [5]) == 1
    by_label = {o[0]: o for o in listing(1000)[1]}
    assert (
        by_label[labels[0]][2] == 20
        and by_label[5][2] == 20
        and labels[2] not in by_label
    )
