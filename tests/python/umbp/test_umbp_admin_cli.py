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
"""``mori umbp`` CLI: formatting and exit codes against a canned server, then
against a real ``umbp_master`` with a registered node."""
import contextlib
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import pytest

from mori import cli, umbp_admin

KEY_BODY = {
    "key": "blk/1",
    "found": True,
    "observed_at_ms": 1,
    "state": "LEASED",
    "locations": [
        {
            "node_id": "srv-0",
            "peer_address": "10.0.0.5:50070",
            "node_status": "ALIVE",
            "tier": "DRAM",
            "logical_tier": "",
            "size_bytes": 65536,
        }
    ],
    "routable": True,
    "lease": {"leased": True, "expires_at_ms": 3, "remaining_ms": 1500},
    "access": {"created_at_ms": 0, "last_accessed_at_ms": 1, "access_count": 4},
}

NODE = {
    "node_id": "srv-0",
    "status": "ALIVE",
    "health": "STALE",
    "node_address": "10.0.0.5:8080",
    "peer_address": "10.0.0.5:50070",
    "tags": ["role=server"],
    "registered_at_ms": 0,
    "heartbeat": {
        "last_at_ms": 0,
        "age_ms": 12000,
        "interval_ms": 5000,
        "ttl_ms": 10000,
        "expires_after_ms": 30000,
        "last_applied_seq": 7,
    },
    "capacity_reported": True,
    "tiers": [
        {
            "tier": "DRAM",
            "total_bytes": 4 << 30,
            "available_bytes": 3 << 30,
            "used_bytes": 1 << 30,
            "utilization": 0.25,
            "max_allocatable_bytes": 1 << 30,
        }
    ],
    "logical_tiers": [],
}


class _Handler(http.server.BaseHTTPRequestHandler):
    routes = {}
    seen = []

    def do_GET(self):  # noqa: N802
        type(self).seen.append(self.path)
        path = self.path.split("?", 1)[0]
        status, body = type(self).routes.get(path, (404, {"error": "no route"}))
        raw = json.dumps(body).encode() if not isinstance(body, bytes) else body
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def _fake_master(routes):
    _Handler.routes = routes
    _Handler.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "argv",
    [
        ["state", "--address", "unix:/tmp/s.sock"],
        ["--json", "state"],
    ],
)
def test_mori_umbp_routes_each_subcommand_to_its_tool(monkeypatch, argv):
    # `mori umbp` is shared by UMBP's operator tools: the first argument that
    # names a subcommand picks the module, which gets the arguments unchanged.
    seen = []
    tool = types.SimpleNamespace(main=lambda rest: seen.append(rest) or 7)
    monkeypatch.setitem(sys.modules, "mori.stand_in_tool", tool)
    monkeypatch.setitem(cli.UMBP_SUBCOMMANDS, "state", "stand_in_tool")
    assert cli.main(["umbp"] + argv) == 7
    assert seen == [argv]


def test_mori_umbp_admin_subcommands_go_to_the_admin_cli():
    assert {cli.UMBP_SUBCOMMANDS[c] for c in ("key", "node", "nodes")} == {"umbp_admin"}


@pytest.mark.parametrize(
    "argv, tool",
    [
        (["state", "--address", "unix:/tmp/s.sock"], "pool_rules"),
        (["objects", "--out", "nodes"], "pool_rules"),  # a value is not a subcommand
        (["--url", "http://m:9091", "nodes"], "admin"),  # admin options come first
        (["key", "state"], "admin"),  # a key named like a pool-rules command
        ([], "pool_rules"),  # no subcommand: the pool-rules tool's usage, as before
    ],
)
def test_mori_umbp_shares_one_command_between_both_tools(monkeypatch, argv, tool):
    # The pool-rules tool (umbp_entry) and the admin CLI (umbp_admin) are both
    # `mori umbp`; the first argument naming a subcommand decides.
    calls = []
    for name, module in (("pool_rules", "umbp_entry"), ("admin", "umbp_admin")):
        stand_in = types.SimpleNamespace(
            main=lambda rest, n=name: calls.append((n, rest))
        )
        monkeypatch.setitem(sys.modules, f"mori.{module}", stand_in)
    assert cli.main(["umbp"] + argv) == 0
    assert calls == [(tool, argv)]


def test_key_found_prints_locations_and_state(capsys):
    with _fake_master({"/admin/v1/key": (200, KEY_BODY)}) as url:
        rc = cli.main(["umbp", "--url", url, "key", "blk/1"])
        assert _Handler.seen == ["/admin/v1/key?key=blk%2F1"]
    out = capsys.readouterr().out
    assert rc == 0
    assert "state=LEASED" in out and "lease=leased, 1.5s left" in out
    assert "accesses=4" in out
    assert (
        "srv-0" in out
        and "DRAM" in out
        and "64.0 KiB" in out
        and "10.0.0.5:50070" in out
    )


def test_key_that_is_not_utf8_is_sent_as_its_bytes(capsys):
    # The shell passes bytes; Python decodes invalid ones as surrogates
    # (os.fsdecode). They must reach the master as the same bytes, not crash.
    key = os.fsdecode(b"kv:\xff")
    body = dict(KEY_BODY, key="kv:\ufffd")
    with _fake_master({"/admin/v1/key": (200, body)}) as url:
        rc = umbp_admin.main(["--url", url, "key", key])
        assert _Handler.seen == ["/admin/v1/key?key=kv%3A%FF"]
    assert rc == 0
    assert "kv:\ufffd" in capsys.readouterr().out


def test_missing_key_exits_1(capsys):
    body = {"key": "nope", "found": False, "state": "ABSENT", "locations": []}
    with _fake_master({"/admin/v1/key": (404, body)}) as url:
        rc = umbp_admin.main(["--url", url, "key", "nope"])
    assert rc == umbp_admin.EXIT_NOT_FOUND
    assert "not found (ABSENT)" in capsys.readouterr().out


def test_node_prints_health_heartbeat_and_capacity(capsys):
    with _fake_master({"/admin/v1/node": (200, {"found": True, "node": NODE})}) as url:
        rc = umbp_admin.main(["node", "srv-0", "--url", url])
    out = capsys.readouterr().out
    assert rc == 0
    assert "health=STALE" in out
    assert "last 12.0s ago (interval 5.0s, ttl 10.0s, expires after 30.0s)" in out
    assert "1.0 GiB" in out and "4.0 GiB" in out and "25.0%" in out


def test_nodes_table_and_json_mode(capsys):
    body = {"observed_at_ms": 1, "count": 1, "nodes": [NODE]}
    with _fake_master({"/admin/v1/nodes": (200, body)}) as url:
        assert umbp_admin.main(["--url", url, "nodes"]) == 0
        table = capsys.readouterr().out
        assert umbp_admin.main(["--url", url, "nodes", "--json"]) == 0
        raw = capsys.readouterr().out
    assert "srv-0" in table and "STALE" in table and "DRAM 1.0 GiB/4.0 GiB" in table
    assert json.loads(raw) == body


def test_server_error_and_unreachable_exit_2(capsys):
    with _fake_master({"/admin/v1/nodes": (500, {"error": "internal error"})}) as url:
        assert umbp_admin.main(["--url", url, "nodes"]) == umbp_admin.EXIT_ERROR
    assert "internal error" in capsys.readouterr().err
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
    rc = umbp_admin.main(
        ["--url", f"http://127.0.0.1:{dead}", "nodes", "--timeout", "1"]
    )
    assert rc == umbp_admin.EXIT_ERROR


@contextlib.contextmanager
def _raw_server(reply):
    """A TCP server that answers every connection with ``reply`` bytes."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                with contextlib.suppress(OSError):
                    conn.recv(65536)
                    conn.sendall(reply)

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.getsockname()[1]}"
    finally:
        srv.close()


def test_error_reply_cut_short_is_an_error_not_not_found(capsys):
    # A 404 whose body breaks off: reading it fails, and that must be exit 2,
    # not an uncaught exception (Python exits 1, which reads as "not found").
    reply = (
        b"HTTP/1.0 404 Not Found\r\nContent-Type: application/json\r\n"
        b"Content-Length: 1000\r\n\r\n" + b'{"found":'
    )
    with _raw_server(reply) as url:
        rc = umbp_admin.main(["--url", url, "key", "k", "--timeout", "2"])
    assert rc == umbp_admin.EXIT_ERROR
    assert "cannot query" in capsys.readouterr().err


def test_non_http_reply_is_an_error_not_not_found(capsys):
    # e.g. --url pointed at the gRPC port: exit 1 would read as "not found".
    with _raw_server(b"\x00\x00\x12\x04\x00\x00\x00\x00\x00garbage\r\n\r\n") as url:
        rc = umbp_admin.main(["--url", url, "key", "k", "--timeout", "2"])
    assert rc == umbp_admin.EXIT_ERROR
    assert "cannot query" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command, path, body",
    [
        (["node", "srv-0"], "/admin/v1/node", {"found": True}),  # no "node"
        (["key", "k"], "/admin/v1/key", {"found": True}),  # no "state"
        (["nodes"], "/admin/v1/nodes", {"nodes": [{"node_id": "x"}]}),
        (["key", "k"], "/admin/v1/key", {}),  # 200 that is not an answer
    ],
)
def test_unexpected_reply_shape_is_an_error(capsys, command, path, body):
    with _fake_master({path: (200, body)}) as url:
        rc = umbp_admin.main(["--url", url] + command)
    assert rc == umbp_admin.EXIT_ERROR
    assert "unexpected reply" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command, path",
    [
        (["key", "k"], "/admin/v1/key"),
        (["node", "srv-0"], "/admin/v1/node"),
        (["nodes"], "/admin/v1/nodes"),
    ],
)
def test_foreign_404_is_an_error_not_not_found(capsys, command, path):
    # e.g. --url pointed at an engine's HTTP port: its JSON 404 has no
    # "found": false, so it is not the admin API saying "not found".
    with _fake_master({path: (404, {"detail": "Not Found"})}) as url:
        rc = umbp_admin.main(["--url", url] + command)
    assert rc == umbp_admin.EXIT_ERROR
    assert "unexpected reply" in capsys.readouterr().err


def test_master_without_the_admin_api_gets_a_hint(capsys):
    # A master started without UMBP_MASTER_ADMIN_API=1 answers /admin like any
    # unknown path: a plain-text 404.
    reply = (
        b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n"
        b"Content-Length: 17\r\nConnection: close\r\n\r\nTry GET /metrics\n"
    )
    with _raw_server(reply) as url:
        rc = umbp_admin.main(["--url", url, "nodes", "--timeout", "5"])
    assert rc == umbp_admin.EXIT_ERROR
    assert "UMBP_MASTER_ADMIN_API=1" in capsys.readouterr().err


def test_proxy_environment_is_ignored(monkeypatch, capsys):
    # The master is an in-cluster endpoint; an http_proxy meant for the
    # internet must not intercept it.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
    for var in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(var, f"http://127.0.0.1:{dead}")
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
    # urlopen() caches an opener built from the environment at its first use.
    monkeypatch.setattr(urllib.request, "_opener", None)
    with _fake_master({"/admin/v1/nodes": (200, {"nodes": [NODE]})}) as url:
        assert umbp_admin.main(["--url", url, "nodes", "--timeout", "2"]) == 0
    assert "srv-0" in capsys.readouterr().out


def test_url_defaults_from_env(monkeypatch):
    monkeypatch.setenv(umbp_admin.URL_ENV, "http://example:1234")
    ns = umbp_admin._parser().parse_args(["nodes"])
    assert ns.url == "http://example:1234"


def test_options_before_and_after_subcommand():
    parser = umbp_admin._parser()
    assert parser.parse_args(["--url", "http://a:1", "nodes"]).url == "http://a:1"
    ns = parser.parse_args(["nodes", "--url", "http://b:2", "--json"])
    assert ns.url == "http://b:2" and ns.json


# ---------------------------------------------------------------------------
#  Against a real master
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]


def _master_bin():
    env = os.environ.get("UMBP_MASTER_BIN")
    if env:
        return Path(env)
    for candidate in (
        REPO_ROOT / "python/mori/umbp_master",
        REPO_ROOT / "build/src/umbp/umbp_master",
    ):
        if candidate.is_file():
            return candidate
    return None


def _free_ports(n):
    # Held open together, so the n ports are distinct.
    socks = [socket.socket() for _ in range(n)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def _wait_port(port, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        time.sleep(0.1)
    return False


def test_real_master_node_and_key(capsys):
    cpp = pytest.importorskip("mori.cpp")
    if not hasattr(cpp, "UMBPMasterClient"):
        pytest.skip("mori.cpp was built without UMBP bindings")
    master_bin = _master_bin()
    if master_bin is None or not master_bin.is_file():
        pytest.skip("umbp_master binary not found")

    grpc_port, http_port = _free_ports(2)
    proc = subprocess.Popen(
        [str(master_bin), f"127.0.0.1:{grpc_port}", str(http_port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "UMBP_MASTER_ADMIN_API": "1"},
    )
    try:
        assert _wait_port(grpc_port) and _wait_port(http_port), "master did not start"
        url = f"http://127.0.0.1:{http_port}"
        client = cpp.UMBPMasterClient(
            f"127.0.0.1:{grpc_port}", node_id="cli-node", node_address="cli-node:1"
        )
        total, avail = 2 << 30, (2 << 30) - (512 << 20)
        client.register_self({cpp.UMBPTierType.DRAM: (total, avail)})
        try:
            assert umbp_admin.main(["--url", url, "node", "cli-node", "--json"]) == 0
            body = json.loads(capsys.readouterr().out)
            node = body["node"]
            assert node["status"] == "ALIVE" and node["health"] == "HEALTHY"
            dram = [t for t in node["tiers"] if t["tier"] == "DRAM"]
            assert dram and dram[0]["total_bytes"] == total
            assert dram[0]["available_bytes"] == avail
            assert dram[0]["used_bytes"] == total - avail

            assert umbp_admin.main(["--url", url, "nodes"]) == 0
            assert "cli-node" in capsys.readouterr().out
            assert umbp_admin.main(["--url", url, "key", "never-stored"]) == 1
            assert umbp_admin.main(["--url", url, "node", "ghost"]) == 1
        finally:
            with contextlib.suppress(Exception):
                client.unregister_self()
        assert umbp_admin.main(["--url", url, "node", "cli-node"]) == 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
