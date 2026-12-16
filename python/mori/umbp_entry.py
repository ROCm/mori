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
          {"param": "evict.batch_keys", "value": 128}  sets one run-time parameter
    mori umbp objects [--address ...]
        the stored objects of the pool-rules classes: one line of JSON (format, pools by index,
        now_unix_s, objects, and what the listing cost), then 32 bytes an object, little-endian:
        label u64, bytes u64, tag u32, idle_ms u32, age_ms u32, reads u16, pool u8, tier u8.
        No key and no content.
    mori umbp profile --out FILE [--for 3600] [--every 30] [--metrics-url URL] [--address ...]
        records a profile of the store: its state, and its metrics page where --metrics-url
        names it (the server's UMBP_STANDALONE_METRICS_PORT), one JSON line a sample
    mori umbp tune --profile FILE [--pages FILE] [--chain kv] [--protect umbp.state.1] [--tiers DRAM,SSD]
        the rule table a profile speaks for (mori.umbp_tuning.autotune): its writes on stdout, one
        `apply` object a line, and why on stderr. It reaches no store. --pages: a log of metrics
        pages beside a log of states alone. --protect: classes that keep their rule (the ones a
        key of another class cannot be used without).
    mori umbp settings [--host 127.0.0.1] [--port 9400] [--admin-key-env NAME | --open-writes]
                       [--metrics-url URL] [--window 3600] [--every 30] [--chain kv] [--tiers ...]
                       [--protect ...] [--address ...]
        serves the store's rules and watermarks as one settings document at /settings
        (mori.umbp_tuning.settings): GET reads it, POST writes several values whole or not at
        all. It runs until stopped. A write needs the credential the environment variable NAME
        holds; --open-writes checks none (an address that only a gateway reaches). Its advice
        is read from the samples of the last --window seconds, one every --every.

Watermarks, run-time parameters and the object listing need a store that has them; without, the
command says so and exits non-zero. A change the store rejects leaves what was in force.
``python -m mori.umbp_entry ...`` is the same command.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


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


def main(argv=None, stdin=None) -> None:
    ap = argparse.ArgumentParser(
        prog="mori umbp",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "cmd", choices=("state", "apply", "objects", "profile", "tune", "settings")
    )
    ap.add_argument(
        "--address",
        help=f"the standalone server's socket (else the environment's {ADDRESS_ENV})",
    )
    ap.add_argument(
        "--wait-s",
        type=float,
        help="how long to wait for the server to answer (the client's own bound, 30 s, if not given)",
    )
    ap.add_argument(
        "--slice-us",
        type=int,
        default=20,
        help="objects: how long the store's lock is held at a time",
    )
    ap.add_argument(
        "--gap-us", type=int, default=50, help="objects: the pause between two holds"
    )
    ap.add_argument(
        "--budget-s",
        type=float,
        default=30.0,
        help="objects: give the listing up after this long",
    )
    ap.add_argument("--out", help="profile: the file the samples go to")
    ap.add_argument(
        "--for", dest="for_s", type=float, default=3600.0, help="profile: seconds"
    )
    ap.add_argument(
        "--every",
        type=float,
        default=30.0,
        help="profile, settings: seconds between two samples",
    )
    ap.add_argument(
        "--metrics-url", help="profile, settings: the store's Prometheus page"
    )
    ap.add_argument("--host", default="127.0.0.1", help="settings: where it listens")
    ap.add_argument("--port", type=int, default=9400, help="settings: its port")
    ap.add_argument(
        "--admin-key-env",
        help="settings: the environment variable that holds the management credential",
    )
    ap.add_argument(
        "--open-writes",
        action="store_true",
        help="settings: a write needs no credential (only behind a gateway that checks)",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=3600.0,
        help="settings: seconds of samples the advice is read from",
    )
    ap.add_argument("--profile", help="tune: a profile file")
    ap.add_argument(
        "--pages", help="tune: a log of metrics pages beside a log of states"
    )
    ap.add_argument(
        "--demand",
        type=float,
        default=0.9,
        help="tune: the share of the keys asked for again the store should last for",
    )
    ap.add_argument(
        "--chain", default="kv", help="tune, settings: the chain pools, comma-separated"
    )
    ap.add_argument(
        "--tiers", help="tune, settings: the store's media, top first (DRAM,SSD)"
    )
    ap.add_argument(
        "--protect",
        default="",
        help="tune, settings: classes that keep their rule, comma-separated (umbp.<pool>.<tag>)",
    )
    a = ap.parse_args(argv)
    if a.cmd == "tune":
        return tune(a)
    try:
        c = client(a.address, a.wait_s)
    except ValueError as e:
        sys.exit(str(e))
    except (
        RuntimeError
    ) as e:  # nobody answers there: the client gives up after its own wait
        sys.exit(f"cannot reach a store at {address_of(a.address)}: {e}")
    if a.cmd == "objects":
        return objects(c, a.slice_us, a.gap_us, a.budget_s)
    if a.cmd == "profile":
        return profile(c, a)
    if a.cmd == "settings":
        return settings(c, a)
    wrote = ""
    if a.cmd == "apply":
        try:
            op = json.load(stdin or sys.stdin)
            if "pool" in op:
                wrote, args = "table", (op["pool"], json.dumps(op["table"]))
            elif "param" in op:
                wrote, args = "param", (op["param"], op["value"])
            else:
                wrote, args = "marks", (op["tier"], op["high"], op["low"])
        except (ValueError, KeyError, TypeError) as e:
            sys.exit(
                f"apply: stdin is not one write ({type(e).__name__}: {e}); it is one of "
                '{"pool": P, "table": {...}}, {"tier": T, "high": H, "low": L}, '
                '{"param": NAME, "value": V}'
            )
        call, lacking = {
            "table": ("set_pool_rules", "this store has no pool rules"),
            "param": ("set_runtime_param", "this store has no run-time parameters"),
            "marks": (
                "set_eviction_watermarks",
                "this store's watermarks cannot be set at run time",
            ),
        }[wrote]
        if not hasattr(c, call):
            sys.exit(lacking)
        try:
            getattr(c, call)(*args)
        except ValueError as e:
            # a table or a pair is taken whole or not at all: what was in force stays
            sys.exit(f"rejected by UMBP: {e}")
    text = c.get_pool_rules_state()
    if not text:
        if wrote in ("param", "marks"):
            return  # the write was made; this store has no rule state to show after it
        sys.exit("this store has no pool rules")
    print(text)


def profile(c, a) -> None:
    from urllib.request import urlopen

    from mori.umbp_tuning import autotune

    if not a.out:
        sys.exit("profile: give --out, the file the samples go to")

    def page() -> str:
        with urlopen(a.metrics_url, timeout=10) as r:
            return r.read().decode()

    with open(a.out, "a") as f:

        def write(line):
            f.write(line)
            f.flush()

        n = autotune.record(
            c.get_pool_rules_state,
            page if a.metrics_url else None,
            a.for_s,
            a.every,
            write,
        )
    print(f"{n} samples in {a.out}", file=sys.stderr)


def settings(c, a) -> None:
    import threading
    from urllib.request import urlopen

    from mori.umbp_tuning import settings as api

    key = os.environ.get(a.admin_key_env, "") if a.admin_key_env else ""
    if a.admin_key_env and not key:
        sys.exit(f"settings: the environment has no {a.admin_key_env}")
    if not key and not a.open_writes:
        print(
            "settings: no --admin-key-env: every write is refused (403)",
            file=sys.stderr,
        )

    def page() -> str:
        with urlopen(a.metrics_url, timeout=10) as r:
            return r.read().decode()

    store = api.Store(
        c,
        chain=tuple(x for x in a.chain.split(",") if x),
        tiers=tuple(a.tiers.split(",")) if a.tiers else None,
        protect=tuple(x for x in a.protect.split(",") if x),
        page=page if a.metrics_url else None,
        window_s=a.window,
        every_s=a.every,
    )
    server = api.serve(store, a.host, a.port, admin_key=key, open_writes=a.open_writes)
    threading.Thread(target=store.keep_sampling, daemon=True).start()
    print("http://%s:%d/settings" % server.server_address[:2], flush=True)
    server.serve_forever()


def tune(a) -> None:
    from mori.umbp_tuning import autotune

    if not a.profile:
        sys.exit("tune: give --profile, a file `mori umbp profile` wrote")
    got = autotune.tune(
        autotune.load(a.profile, a.pages),
        chain=tuple(x for x in a.chain.split(",") if x),
        tiers=tuple(a.tiers.split(",")) if a.tiers else None,
        demand=a.demand,
        protect=tuple(x for x in a.protect.split(",") if x),
    )
    for line in got["text"]:
        print(line, file=sys.stderr)
    for op in autotune.ops(got["tables"]):
        print(op)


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
