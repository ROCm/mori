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
"""`mori umbp state | apply | objects` (mori/umbp_entry.py), with a stand-in for the native
module: what it sends to the client, what it says when the store lacks a call, and that it never
makes a store of its own."""

import io
import json
import subprocess
import sys
import types

import pytest

from mori import cli, umbp_entry


def test_state_and_apply_go_through_the_client(monkeypatch, capsys):
    calls = []

    class Client:
        def __init__(self, config):
            calls.append(
                (
                    "client",
                    config.standalone_process.address,
                    config.standalone_process.auto_start,
                )
            )

        def set_pool_rules(self, pool, table):
            calls.append(("rules", pool, json.loads(table)))

        def set_eviction_watermarks(self, tier, high, low):
            if low >= high:
                raise ValueError("watermarks must satisfy 0 < low < high <= 1")
            calls.append(("marks", tier, high, low))

        def get_pool_rules_state(self):
            return '{"pools": {}}'

    config = types.SimpleNamespace(
        from_environment=lambda: types.SimpleNamespace(standalone_process=None)
    )
    fake = types.SimpleNamespace(
        UMBPClient=Client,
        UMBPStandaloneProcessConfig=types.SimpleNamespace,
        UMBPConfig=config,
    )
    monkeypatch.setitem(sys.modules, "mori.umbp", fake)
    args = ["--address", "unix:/tmp/u.sock"]
    umbp_entry.main(["state", *args])
    assert (
        calls == [("client", "unix:/tmp/u.sock", False)]
        and capsys.readouterr().out.strip() == '{"pools": {}}'
    )
    umbp_entry.main(
        ["apply", *args], io.StringIO('{"pool": "kv", "table": {"rules": {}}}')
    )
    umbp_entry.main(
        ["apply", *args], io.StringIO('{"tier": "DRAM", "high": 0.9, "low": 0.8}')
    )
    assert calls[2] == ("rules", "kv", {"rules": {}}) and calls[4] == (
        "marks",
        "DRAM",
        0.9,
        0.8,
    )
    with pytest.raises(SystemExit, match="rejected by UMBP"):
        umbp_entry.main(
            ["apply", *args], io.StringIO('{"tier": "DRAM", "high": 0.5, "low": 0.8}')
        )
    del Client.set_eviction_watermarks
    with pytest.raises(SystemExit, match="cannot be set at run time"):
        umbp_entry.main(
            ["apply", *args], io.StringIO('{"tier": "DRAM", "high": 0.9, "low": 0.8}')
        )
    with pytest.raises(SystemExit, match="lists no objects"):
        umbp_entry.main(["objects", *args])


def test_native_logs_stay_out_of_json_and_object_bytes():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from mori import umbp_entry as cli

class Client:
    def __init__(self, *args):
        os.write(1, b"connected\\n")
    def get_pool_rules_state(self):
        return '{"pools": {}}'
    def list_pool_objects(self, **kwargs):
        return dict(records=b"x"*32, done=True, restarted=False,
                    slices=1, max_hold_ns=1, pools=["kv"], now_unix_s=1)

cli.client = Client
cli.main(["state"])
cli.main(["objects"])
""",
        ],
        capture_output=True,
        check=True,
    )
    state, header, body = result.stdout.split(b"\n", 2)
    assert json.loads(state) == {"pools": {}}
    assert json.loads(header)["objects"] == 1 and body == b"x" * 32
    assert result.stderr.count(b"connected") == 2


def test_settings_auth_options_are_exclusive():
    with pytest.raises(SystemExit) as exc:
        umbp_entry.main(["settings", "--admin-key-env", "KEY", "--open-writes"])
    assert exc.value.code == 2


def test_tuning_lists_trim_whitespace():
    assert umbp_entry._lists(" kv, state, ") == ("kv", "state")
    assert umbp_entry._lists("umbp.state.1, umbp.state.20") == (
        "umbp.state.1",
        "umbp.state.20",
    )


def test_it_reaches_a_server_or_stops(monkeypatch):
    made = []
    config = types.SimpleNamespace(
        from_environment=lambda: types.SimpleNamespace(standalone_process=None)
    )
    fake = types.SimpleNamespace(
        UMBPClient=lambda cfg: made.append(cfg.standalone_process.address)
        or types.SimpleNamespace(get_pool_rules_state=lambda: '{"pools": {}}'),
        UMBPStandaloneProcessConfig=types.SimpleNamespace,
        UMBPConfig=config,
    )
    monkeypatch.setitem(sys.modules, "mori.umbp", fake)
    monkeypatch.delenv(umbp_entry.ADDRESS_ENV, raising=False)
    # no address anywhere: no client is made (it would be an empty store of this process)
    with pytest.raises(SystemExit, match="no store to reach"):
        umbp_entry.main(["state"])
    with pytest.raises(SystemExit, match="no store to reach"):
        umbp_entry.main(
            ["apply"], io.StringIO('{"pool": "kv", "table": {"rules": {}}}')
        )
    assert made == []
    monkeypatch.setenv(umbp_entry.ADDRESS_ENV, "unix:/tmp/env.sock")
    umbp_entry.main(["state"])
    umbp_entry.main(["state", "--address", "unix:/tmp/arg.sock"])
    assert made == ["unix:/tmp/env.sock", "unix:/tmp/arg.sock"]


def test_a_server_that_does_not_answer_is_a_message_not_a_traceback(monkeypatch):
    def refuse(config):
        raise RuntimeError("StandaloneProcessClient: server is not ready at unix:/x")

    fake = types.SimpleNamespace(
        UMBPClient=refuse,
        UMBPStandaloneProcessConfig=types.SimpleNamespace,
        UMBPConfig=types.SimpleNamespace(
            from_environment=lambda: types.SimpleNamespace(standalone_process=None)
        ),
    )
    monkeypatch.setitem(sys.modules, "mori.umbp", fake)
    with pytest.raises(
        SystemExit, match="cannot reach a store at unix:/x: .*not ready"
    ):
        umbp_entry.main(["state", "--address", "unix:/x"])
    # --wait-s bounds the wait for the server; without it the client's own bound stands
    seen = []
    fake.UMBPClient = lambda config: seen.append(
        getattr(config.standalone_process, "startup_timeout_ms", None)
    ) or types.SimpleNamespace(get_pool_rules_state=lambda: "")
    with pytest.raises(SystemExit, match="no pool rules"):
        umbp_entry.main(["state", "--address", "unix:/x"])
    with pytest.raises(SystemExit, match="no pool rules"):
        umbp_entry.main(["state", "--address", "unix:/x", "--wait-s", "2.5"])
    assert seen == [None, 2500]


def test_the_mori_command_has_it(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(umbp_entry, "main", lambda argv: seen.append(argv))
    assert cli.main(["umbp", "state", "--address", "unix:/tmp/u.sock"]) == 0
    assert seen == [["state", "--address", "unix:/tmp/u.sock"]]
    assert cli.main(["help"]) == 0
    assert "umbp" in capsys.readouterr().out


def _fake(monkeypatch, client):
    fake = types.SimpleNamespace(
        UMBPClient=lambda config: client,
        UMBPStandaloneProcessConfig=types.SimpleNamespace,
        UMBPConfig=types.SimpleNamespace(
            from_environment=lambda: types.SimpleNamespace(standalone_process=None)
        ),
    )
    monkeypatch.setitem(sys.modules, "mori.umbp", fake)
    return ["--address", "unix:/tmp/u.sock"]


def test_apply_says_what_a_write_looks_like(monkeypatch):
    calls = []
    client = types.SimpleNamespace(
        set_pool_rules=lambda *a: calls.append(a),
        set_eviction_watermarks=lambda *a: calls.append(a),
        get_pool_rules_state=lambda: '{"pools": {}}',
    )
    args = _fake(monkeypatch, client)
    for text in (
        "{not json",
        '{"tier": "DRAM", "high": 0.9}',  # no low
        '{"pool": "kv"}',  # no table
        '{"param": "evict.batch_keys", "value": 128}',  # unsupported
        "[1, 2]",
        "null",
    ):
        with pytest.raises(SystemExit, match="apply: stdin is not one write"):
            umbp_entry.main(["apply", *args], io.StringIO(text))
    assert calls == []  # nothing was sent to the store


def test_a_write_that_is_no_rule_write_succeeds_on_a_store_without_rule_state(
    monkeypatch, capsys
):
    calls = []
    client = types.SimpleNamespace(
        set_eviction_watermarks=lambda *a: calls.append(("marks", *a)),
        get_pool_rules_state=lambda: "",
    )
    args = _fake(monkeypatch, client)
    umbp_entry.main(
        ["apply", *args], io.StringIO('{"tier": "DRAM", "high": 0.9, "low": 0.8}')
    )
    assert calls == [("marks", "DRAM", 0.9, 0.8)]
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit, match="no pool rules"):  # state itself still says so
        umbp_entry.main(["state", *args])


def test_a_listing_that_ends_past_its_budget_is_still_written(monkeypatch):
    pages = [
        {
            "cursor": 1,
            "epoch": 7,
            "done": False,
            "restarted": False,
            "records": b"a" * 32,
            "max_hold_ns": 1000,
            "slices": 1,
            "pools": ["kv"],
            "now_unix_s": 5.0,
        },
        {
            "cursor": 2,
            "epoch": 7,
            "done": True,
            "restarted": False,
            "records": b"b" * 32,
            "max_hold_ns": 2000,
            "slices": 1,
            "pools": ["kv"],
            "now_unix_s": 5.0,
        },
    ]
    clock = iter([0.0, 1.0, 40.0, 40.0, 40.0, 40.0])  # the last page comes back at 40 s
    monkeypatch.setattr(umbp_entry.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(umbp_entry.time, "sleep", lambda s: None)
    client = types.SimpleNamespace(list_pool_objects=lambda **kw: pages.pop(0))
    out = io.BytesIO()
    umbp_entry.objects(client, 20, 50, 30.0, out)
    head, body = out.getvalue().split(b"\n", 1)
    assert json.loads(head)["objects"] == 2 and body == b"a" * 32 + b"b" * 32
    # a listing that goes on past its budget is given up, as before
    more = {
        "cursor": 1,
        "epoch": 7,
        "done": False,
        "restarted": False,
        "records": b"",
        "max_hold_ns": 0,
        "slices": 1,
        "pools": [],
        "now_unix_s": 5.0,
    }
    clock = iter([0.0, 40.0, 40.0, 40.0])
    client = types.SimpleNamespace(list_pool_objects=lambda **kw: dict(more))
    with pytest.raises(SystemExit, match="given up"):
        umbp_entry.objects(client, 20, 50, 30.0, io.BytesIO())
