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
"""``mori umbp ...``: read a UMBP store and change it while it runs, from the command line.

It reaches a store that lives in a ``umbp_standalone_server``: ``--address`` names the server's
socket, the environment's UMBP_STANDALONE_ADDRESS where it is not given. With neither it stops:
a store embedded in another process cannot be reached from here, and a client made without an
address would be a new, empty store of this process's own. One store a call. Standard library
and mori only; ``mori.umbp`` (the native module) is imported when a command runs.

    mori umbp state [--address unix:/path/umbp.sock]
        the pool-rules state, JSON on stdout
    mori umbp apply [--address ...]
        one write, JSON on stdin, then the state after it:
          {"pool": P, "table": {...}}                  replaces the pool's table
          {"tier": "DRAM", "high": 0.9, "low": 0.8}    sets a watermark pair on every backend of the
                                                       medium; "tier": "backend:<name>" sets one
    mori umbp objects [--address ...]
        the stored objects of the pool-rules classes: one line of JSON (format, pools by index,
        now_unix_s, objects, and what the listing cost), then 32 bytes an object, little-endian:
        label u64, bytes u64, tag u32, idle_ms u32, age_ms u32, reads u16, pool u8, tier u8.
        No key and no content.
    mori umbp profile --out FILE [--for 3600] [--every 30] [--metrics-url URL] [--address ...]
        records a profile of the store: its state, and its metrics page where --metrics-url
        names it (the server's UMBP_STANDALONE_METRICS_PORT), one JSON line a sample
    mori umbp tune --profile FILE [--pages FILE] [--chain kv] [--protect umbp.state.1] [--tiers DRAM,SSD]
        [--facts JSON]  Use the optimizer with optional SSD accounting facts. Writes on stdout, one
        `apply` object a line, and why on stderr. It reaches no store. --pages: a log of metrics
        pages beside a log of states alone. --protect: classes that keep their rule (the ones a
        key of another class cannot be used without), as umbp.<pool>.<tag> or <pool>.<tag>.
    mori umbp settings [--host 127.0.0.1] [--port 9400] [--admin-key-env NAME | --open-writes]
                       [--metrics-url URL] [--window 3600] [--every 30] [--chain kv] [--tiers ...]
                       [--protect ...] [--top-k 5] [--address ...]
        serves the store's rules and watermarks as one settings document at /settings
        (mori.umbp_tuning.settings). GET reads it. POST validates changes together and attempts
        rollback on failure. A write needs the credential the environment variable NAME
        holds; --open-writes checks none (an address that only a gateway reaches). Its advice
        is read from the samples of the last --window seconds, one every --every.

Watermarks and the object listing need a store that has them. Otherwise the
command says so and exits non-zero. A change the store rejects leaves what was in force.
``python -m mori.umbp_entry ...`` is the same command. A command's options follow its name.

Each command is one entry of COMMANDS: what it adds to its own parser, and what it runs. A new
command is one more entry.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from typing import Callable


ADDRESS_ENV = "UMBP_STANDALONE_ADDRESS"


def address_of(address=None) -> str:
    """The standalone server's address: the one given, else the environment's; "" with neither."""
    return address or os.environ.get(ADDRESS_ENV, "")


def client(address=None, wait_s=None):
    """A client of the store in the standalone server at `address` (address_of). Never a store
    of its own: UMBPConfig.from_environment() does not read the address, and a client made
    without one is an embedded store of this process, empty and gone when it exits.
    `wait_s`: how long to wait for the server to answer (the client's own bound, 30 s, when
    not given); RuntimeError when it does not."""
    from mori.umbp import UMBPClient, UMBPConfig, UMBPStandaloneProcessConfig

    address = address_of(address)
    if not address:
        raise ValueError(
            f"no store to reach: give --address or set {ADDRESS_ENV} "
            "(the socket of the umbp_standalone_server that holds the store)"
        )
    config = UMBPConfig.from_environment()
    server = config.standalone_process or UMBPStandaloneProcessConfig()
    server.address, server.auto_start = address, False
    if wait_s is not None:
        server.startup_timeout_ms = max(1, int(wait_s * 1000))
    config.standalone_process = server
    return UMBPClient(config)


def _lists(text: str) -> tuple:
    """A comma-separated option as its items."""
    return tuple(x for x in map(str.strip, (text or "").split(",")) if x)


def _tuning(p) -> None:
    """What `tune` and `settings` are told of the deployment."""
    p.add_argument("--chain", default="kv", help="the chain pools, comma-separated")
    p.add_argument("--tiers", help="the store's media, top first (DRAM,SSD)")
    p.add_argument(
        "--protect",
        default="",
        help="classes that keep their rule, comma-separated "
        "(umbp.<pool>.<tag> or <pool>.<tag>)",
    )


def _page_reader(url: str):
    """() -> the text of the metrics page at `url`."""
    from urllib.request import urlopen

    def page() -> str:
        with urlopen(url, timeout=10) as r:
            return r.read().decode()

    return page


# ------------------------------------------------------------------------------ state, apply
def _print_state(c, wrote: str = "") -> None:
    text = c.get_pool_rules_state()
    if not text:
        if wrote == "marks":
            return  # the write was made; this store has no rule state to show after it
        sys.exit("this store has no pool rules")
    print(text)


def state(c, a, stdin=None) -> None:
    _print_state(c)


# What `apply` writes, by the keys of its object: (the client's call, the call's arguments of
# the object, what a store without the call is told).
WRITES = {
    "table": (
        "set_pool_rules",
        lambda op: (op["pool"], json.dumps(op["table"])),
        "this store has no pool rules",
    ),
    "marks": (
        "set_eviction_watermarks",
        lambda op: (op["tier"], op["high"], op["low"]),
        "this store's watermarks cannot be set at run time",
    ),
}


def apply(c, a, stdin=None) -> None:
    try:
        op = json.load(stdin or sys.stdin)
        wrote = "table" if "pool" in op else "marks"
        call, arguments, lacking = WRITES[wrote]
        args = arguments(op)
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(
            f"apply: stdin is not one write ({type(e).__name__}: {e}); it is one of "
            '{"pool": P, "table": {...}} or {"tier": T, "high": H, "low": L}'
        )
    if not hasattr(c, call):
        sys.exit(lacking)
    try:
        getattr(c, call)(*args)
    except ValueError as e:
        # a table or a pair is taken whole or not at all: what was in force stays
        sys.exit(f"rejected by UMBP: {e}")
    _print_state(c, wrote)


# ---------------------------------------------------------------------------------- profile
def _profile_options(p) -> None:
    p.add_argument("--out", help="the file the samples go to")
    p.add_argument("--for", dest="for_s", type=float, default=3600.0, help="seconds")
    p.add_argument(
        "--every", type=float, default=30.0, help="seconds between two samples"
    )
    p.add_argument("--metrics-url", help="the store's Prometheus page")


def profile(c, a, stdin=None) -> None:
    from mori.umbp_tuning import autotune

    if not a.out:
        sys.exit("profile: give --out, the file the samples go to")
    with open(a.out, "a") as f:

        def write(line):
            f.write(line)
            f.flush()

        n = autotune.record(
            c.get_pool_rules_state,
            _page_reader(a.metrics_url) if a.metrics_url else None,
            a.for_s,
            a.every,
            write,
        )
    print(f"{n} samples in {a.out}", file=sys.stderr)


# ------------------------------------------------------------------------------------- tune
def _tune_options(p) -> None:
    p.add_argument("--profile", help="a profile file")
    p.add_argument("--pages", help="a log of metrics pages beside a log of states")
    p.add_argument(
        "--facts", type=json.loads, help="SSD accounting facts as a JSON object"
    )
    _tuning(p)


def tune(a) -> None:
    from mori.umbp_tuning import autotune

    if not a.profile:
        sys.exit("tune: give --profile, a file `mori umbp profile` wrote")
    got = autotune.tune(
        autotune.load(a.profile, a.pages),
        chain=_lists(a.chain),
        tiers=_lists(a.tiers) or None,
        facts=a.facts,
        protect=_lists(a.protect),
    )
    for line in got["text"]:
        print(line, file=sys.stderr)
    for op in autotune.ops(got["tables"]):
        print(op)


# --------------------------------------------------------------------------------- settings
def _settings_options(p) -> None:
    p.add_argument("--host", default="127.0.0.1", help="where it listens")
    p.add_argument("--port", type=int, default=9400, help="its port")
    p.add_argument(
        "--top-k", type=int, default=5, help="maximum whole policies to offer"
    )
    auth = p.add_mutually_exclusive_group()
    auth.add_argument(
        "--admin-key-env",
        help="the environment variable that holds the management credential",
    )
    auth.add_argument(
        "--open-writes",
        action="store_true",
        help="a write needs no credential (only behind a gateway that checks)",
    )
    p.add_argument(
        "--window",
        type=float,
        default=3600.0,
        help="seconds of samples the advice is read from",
    )
    p.add_argument(
        "--every", type=float, default=30.0, help="seconds between two samples"
    )
    p.add_argument("--metrics-url", help="the store's Prometheus page")
    _tuning(p)


def settings(c, a, stdin=None) -> None:
    import threading

    from mori.umbp_tuning import settings as api

    key = os.environ.get(a.admin_key_env, "") if a.admin_key_env else ""
    if a.admin_key_env and not key:
        sys.exit(f"settings: the environment has no {a.admin_key_env}")
    if not key and not a.open_writes:
        print(
            "settings: no --admin-key-env: every write is refused (403)",
            file=sys.stderr,
        )
    store = api.Store(
        c,
        chain=_lists(a.chain),
        tiers=_lists(a.tiers) or None,
        protect=_lists(a.protect),
        page=_page_reader(a.metrics_url) if a.metrics_url else None,
        top_k=a.top_k,
        window_s=a.window,
        every_s=a.every,
    )
    server = api.serve(store, a.host, a.port, admin_key=key, open_writes=a.open_writes)
    threading.Thread(target=store.keep_sampling, daemon=True).start()
    print("http://%s:%d/settings" % server.server_address[:2], flush=True)
    server.serve_forever()


# ---------------------------------------------------------------------------------- objects
def _objects_options(p) -> None:
    p.add_argument(
        "--slice-us",
        type=int,
        default=20,
        help="how long the store's lock is held at a time",
    )
    p.add_argument("--gap-us", type=int, default=50, help="the pause between two holds")
    p.add_argument(
        "--budget-s",
        type=float,
        default=30.0,
        help="give the listing up after this long",
    )


def _objects(c, a, stdin=None) -> None:
    objects(c, a.slice_us, a.gap_us, a.budget_s)


@dataclass(frozen=True)
class Command:
    run: Callable  # (client, args, stdin) for a command that reaches a store, else (args)
    help: str
    options: Callable = (
        lambda parser: None
    )  # adds the command's own options to its parser
    store: bool = (
        True  # it reaches a store: --address and --wait-s, and a client to run with
    )


COMMANDS = {
    "state": Command(state, "the pool-rules state, JSON on stdout"),
    "apply": Command(apply, "one write, JSON on stdin, then the state after it"),
    "objects": Command(_objects, "the stored objects of the classes", _objects_options),
    "profile": Command(profile, "record a profile of the store", _profile_options),
    "tune": Command(
        tune, "the rule table a profile speaks for", _tune_options, store=False
    ),
    "settings": Command(settings, "serve the settings document", _settings_options),
}


@contextmanager
def _result_stream():
    """Keep native logs off the CLI's JSON and binary output."""
    if sys.stdout is not sys.__stdout__:  # the caller already redirected Python output
        yield
        return
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as out:
        os.dup2(2, 1)  # before importing the native client
        try:
            with redirect_stdout(out):
                yield
        finally:
            os.dup2(out.fileno(), 1)


def main(argv=None, stdin=None) -> None:
    ap = argparse.ArgumentParser(
        prog="mori umbp",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="|".join(COMMANDS))
    for name, command in COMMANDS.items():
        p = sub.add_parser(name, help=command.help, description=command.help)
        if command.store:
            p.add_argument(
                "--address",
                help=f"the standalone server's socket (else the environment's {ADDRESS_ENV})",
            )
            p.add_argument(
                "--wait-s",
                type=float,
                help="how long to wait for the server to answer (the client's own bound, 30 s, if not given)",
            )
        command.options(p)
    a = ap.parse_args(argv)
    if a.cmd == "settings" and not 0 < a.every < a.window < float("inf"):
        ap.error("settings require 0 < --every < --window and a finite window")
    command = COMMANDS[a.cmd]
    if not command.store:
        return command.run(a)
    with _result_stream():
        return _run_store(command, a, stdin)


def _run_store(command, a, stdin):
    try:
        c = client(a.address, a.wait_s)
    except ValueError as e:
        sys.exit(str(e))
    except (
        RuntimeError
    ) as e:  # nobody answers there: the client gives up after its own wait
        sys.exit(f"cannot reach a store at {address_of(a.address)}: {e}")
    return command.run(c, a, stdin)


def objects(c, slice_us: int, gap_us: int, budget_s: float, out=None) -> None:
    if not hasattr(c, "list_pool_objects"):
        sys.exit("this store lists no objects")
    parts, page, began, restarts, hold, slices = (
        [],
        {"cursor": 0, "epoch": 0, "done": False},
        time.monotonic(),
        0,
        0,
        0,
    )
    while not page["done"]:
        page = c.list_pool_objects(
            cursor=page["cursor"],
            epoch=page["epoch"],
            max_objects=16384,
            slice_us=slice_us,
            gap_us=gap_us,
        )
        if page is None:
            sys.exit(
                "this store lists no objects (a server without the listing, or no pool rules)"
            )
        if page[
            "restarted"
        ]:  # the key table was rebuilt: what was listed may miss keys or repeat them
            parts, restarts = [], restarts + 1
        parts.append(page["records"])
        hold, slices = max(hold, page["max_hold_ns"]), slices + page["slices"]
        if page["done"]:  # all of it is here: the budget is for a listing that goes on
            break
        if time.monotonic() - began > budget_s or restarts > 3:
            sys.exit(
                f"the listing was given up after {time.monotonic() - began:.1f} s and {restarts} restarts"
            )
        # a client in the store's own process takes one hold a call: the pause is here
        time.sleep(gap_us * 1e-6)
    body = b"".join(parts)
    head = {
        "format": 1,
        "pools": list(page["pools"]),
        "now_unix_s": page["now_unix_s"],
        "objects": len(body) // 32,
        "took_s": round(time.monotonic() - began, 4),
        "slices": slices,
        "max_hold_us": round(hold / 1e3, 1),
        "restarts": restarts,
    }
    out = out or sys.stdout.buffer
    out.write(json.dumps(head).encode() + b"\n" + body)
    out.flush()


if __name__ == "__main__":
    main()
