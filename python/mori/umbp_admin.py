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
"""``mori umbp``: read-only inspection of a running UMBP master.

A thin client of the master's admin HTTP API (``/admin/v1``, served on the
master's metrics port), so the CLI and HTTP answers are the same JSON::

    mori umbp key <key>        where a key lives (node, tier, size) and its state
    mori umbp node <node_id>   health, per-tier capacity use, heartbeat state
    mori umbp nodes            every ALIVE node, one line each

Standard library only, and it does not import the compiled UMBP module, so it
runs anywhere Python does. See src/umbp/doc/admin-http-cli.md.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_URL = "http://127.0.0.1:9091"
URL_ENV = "UMBP_MASTER_ADMIN_URL"

EXIT_OK = 0
EXIT_NOT_FOUND = 1
EXIT_ERROR = 2


class AdminError(Exception):
    """The master could not be reached or answered with an error."""


# The master is an in-cluster endpoint: never route it through an http_proxy
# configured for the internet.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(
    base_url: str, path: str, params: Dict[str, str], timeout: float
) -> Tuple[int, Any]:
    """GET ``base_url + path?params``; returns (HTTP status, decoded JSON body)."""
    url = base_url.rstrip("/") + path
    if params:
        # A key that is not valid UTF-8 reaches Python as surrogates (argv is
        # decoded with surrogateescape); send it as the same bytes.
        url += "?" + urllib.parse.urlencode(params, errors="surrogateescape")
    try:
        with _OPENER.open(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", "replace")
        except (http.client.HTTPException, OSError) as read_error:
            # The error body broke off: not an answer, so not "not found" either.
            raise AdminError(f"cannot query {url}: {read_error!r}") from read_error
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"error": raw.strip() or e.reason, "not_json": True}
        return e.code, body
    except (
        urllib.error.URLError,
        http.client.HTTPException,  # not HTTP at all, e.g. the gRPC port
        OSError,
        ValueError,
    ) as e:
        raise AdminError(f"cannot query {url}: {e!r}") from e


def _bytes(n: Optional[int]) -> str:
    if n is None:
        return "-"
    if n < 1024:
        return f"{n} B"
    value = float(n)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024
        if value < 1024:
            return f"{value:.1f} {unit}"
    return f"{value / 1024:.1f} TiB"


def _ms(ms: Optional[int]) -> str:
    if ms is None:
        return "-"
    if abs(ms) < 1000:
        return f"{ms}ms"
    return f"{ms / 1000:.1f}s"


def _table(rows: List[List[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        for row in rows
    )


def format_key(body: Dict[str, Any]) -> str:
    if not body.get("found"):
        return f"key {body.get('key')!r}: not found (ABSENT)"
    lease = body.get("lease") or {}
    access = body.get("access") or {}
    if lease.get("leased"):
        lease_text = f"leased, {_ms(lease.get('remaining_ms'))} left"
    else:
        lease_text = "none"
    lines = [
        f"key {body['key']!r}  state={body['state']}  "
        f"routable={'yes' if body.get('routable') else 'no'}  "
        f"lease={lease_text}  accesses={access.get('access_count', '-')}"
    ]
    rows = [["NODE", "TIER", "LOGICAL", "SIZE", "NODE_STATUS", "PEER"]]
    for loc in body.get("locations", []):
        rows.append(
            [
                loc["node_id"],
                loc["tier"],
                loc.get("logical_tier") or "-",
                _bytes(loc.get("size_bytes")),
                loc.get("node_status", "-"),
                loc.get("peer_address") or "-",
            ]
        )
    lines.append(_table(rows))
    return "\n".join(lines)


def _capacity_rows(node: Dict[str, Any]) -> List[List[str]]:
    rows = [["TIER", "USED", "TOTAL", "UTIL", "AVAILABLE", "MAX_ALLOC"]]
    for t in node.get("tiers", []):
        rows.append(
            [
                t["tier"],
                _bytes(t["used_bytes"]),
                _bytes(t["total_bytes"]),
                f"{100 * t['utilization']:.1f}%",
                _bytes(t["available_bytes"]),
                _bytes(t["max_allocatable_bytes"]),
            ]
        )
    for t in node.get("logical_tiers", []):
        rows.append(
            [
                f"{t['tier']}:{t['name']}",
                _bytes(t["used_bytes"]),
                _bytes(t["total_bytes"]),
                f"{100 * t['utilization']:.1f}%",
                _bytes(t["available_bytes"]),
                _bytes(t["max_allocatable_bytes"]),
            ]
        )
    return rows


def format_node(body: Dict[str, Any]) -> str:
    if not body.get("found"):
        return f"node {body.get('node_id')!r}: not found"
    node = body["node"]
    hb = node["heartbeat"]
    lines = [
        f"node {node['node_id']}  status={node['status']}  health={node['health']}  "
        f"peer={node.get('peer_address') or '-'}  tags={','.join(node.get('tags', [])) or '-'}",
        f"heartbeat: last {_ms(hb['age_ms'])} ago (interval {_ms(hb['interval_ms'])}, "
        f"ttl {_ms(hb['ttl_ms'])}, expires after {_ms(hb['expires_after_ms'])}), "
        f"applied seq {hb['last_applied_seq']}",
    ]
    if node.get("capacity_reported"):
        lines.append("capacity (as last reported):")
        lines.append(_table(_capacity_rows(node)))
    else:
        lines.append("capacity: not reported by this node")
    return "\n".join(lines)


def format_nodes(body: Dict[str, Any]) -> str:
    nodes = body.get("nodes", [])
    if not nodes:
        return "no ALIVE nodes"
    rows = [
        ["NODE", "STATUS", "HEALTH", "HB_AGE", "PEER", "CAPACITY (used/total per tier)"]
    ]
    for node in nodes:
        caps = ", ".join(
            f"{t['tier']} {_bytes(t['used_bytes'])}/{_bytes(t['total_bytes'])}"
            for t in node.get("tiers", [])
        )
        rows.append(
            [
                node["node_id"],
                node["status"],
                node["health"],
                _ms(node["heartbeat"]["age_ms"]),
                node.get("peer_address") or "-",
                caps or "not reported",
            ]
        )
    return _table(rows)


def _common_options(suppress_defaults: bool) -> argparse.ArgumentParser:
    # The options are accepted before and after the subcommand. The subcommand's
    # copy must not carry defaults, or it would overwrite a value given before it.
    def default(value):
        return argparse.SUPPRESS if suppress_defaults else value

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--url",
        default=default(os.environ.get(URL_ENV, DEFAULT_URL)),
        help=f"master admin base URL, i.e. its metrics port "
        f"(default: ${URL_ENV} or {DEFAULT_URL})",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=default(False),
        help="print the raw JSON answer",
    )
    common.add_argument(
        "--timeout", type=float, default=default(5.0), help="seconds (default 5)"
    )
    return common


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mori umbp",
        description="Read-only inspection of a running UMBP master.",
        epilog=(
            "Exit status: 0 found, 1 key/node not found, 2 error.\n"
            "Examples:\n"
            "    mori umbp --url http://umbp-master:9091 nodes\n"
            "    mori umbp key 'kv:0123abcd'\n"
            "    mori umbp node umbp-server-0 --json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[_common_options(suppress_defaults=False)],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = _common_options(suppress_defaults=True)
    key = sub.add_parser(
        "key", parents=[common], help="where a key lives and its state"
    )
    key.add_argument("key")
    node = sub.add_parser(
        "node", parents=[common], help="one node's health and capacity"
    )
    node.add_argument("node_id")
    sub.add_parser("nodes", parents=[common], help="every ALIVE node")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parser().parse_args(argv)
    if ns.command == "key":
        path, params, fmt = "/admin/v1/key", {"key": ns.key}, format_key
    elif ns.command == "node":
        path, params, fmt = "/admin/v1/node", {"node_id": ns.node_id}, format_node
    else:
        path, params, fmt = "/admin/v1/nodes", {}, format_nodes
    try:
        status, body = fetch(ns.url, path, params, ns.timeout)
    except AdminError as e:
        print(f"[mori] umbp: {e}", file=sys.stderr)
        return EXIT_ERROR
    if status not in (200, 404) or not isinstance(body, dict) or "error" in body:
        message = body.get("error") if isinstance(body, dict) else body
        print(f"[mori] umbp: master answered HTTP {status}: {message}", file=sys.stderr)
        if status == 404 and isinstance(body, dict) and body.get("not_json"):
            # A master serves the admin routes only when started with them on.
            print(
                "[mori] umbp: no admin API there; the master serves it only when "
                "started with UMBP_MASTER_ADMIN_API=1",
                file=sys.stderr,
            )
        return EXIT_ERROR
    # A 200 must be an answer ("found" for key/node, "nodes" for nodes) and a
    # 404 must say "found": false (only key/node answer that); anything else
    # is not the admin API, so it must not read as "found" (exit 0) or "not
    # found" (exit 1).
    try:
        if status == 200 and not (body.get("found") is True or "nodes" in body):
            raise ValueError("no 'found' or 'nodes' field")
        if status == 404 and (ns.command == "nodes" or body.get("found") is not False):
            raise ValueError("a 404 without 'found': false")
        text = json.dumps(body, indent=2) if ns.json else fmt(body)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        print(f"[mori] umbp: unexpected reply from {ns.url}: {e!r}", file=sys.stderr)
        return EXIT_ERROR
    print(text)
    return EXIT_NOT_FOUND if status == 404 else EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
