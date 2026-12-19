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
"""A store's pool rules and watermarks as one settings document, read and written over HTTP.

`mori umbp state | apply` speak UMBP's words: a pool's table, a tier's pair. A tool that tunes
several components the same way needs no word of any of them if each tells its settings in one
shape: every setting under a flat name with its type and the values it takes, the value in force
and the value at start; a write of several that is taken whole or not at all and can be held to
what the writer read; and what the component itself would try next. This is that shape for one
store (`mori umbp settings`):

    GET  /settings
        {"api": "settings/1", "component": "umbp", "boot_id", "revision",
         "settings": {name: {"type", "minimum" and "maximum" or "enum", "current_value",
                             "initial_value", "description"}},
         "advice": [{"values": {name: value}, "why": {...}}], "operations": {id: {...}}}
    POST /settings   Content-Type: application/json
        {"values": {name: value}, "if_revision": N, "if_boot_id": "...", "operation_id": "..."}
        200  the document after the write: every value is in force
        400  {"error": "invalid"}   nothing changed: no such setting, not one of its values, fixed
        409  {"error": "conflict"}  nothing changed: the revision or the start is another, or the
                                    operation_id was used for other values
        401, 403                    nothing changed: no management credential, or none is set up
        415, 500                    nothing changed: not JSON; the store did not take the write

The names are the tuning library's without their `umbp.`, which the document's `component`
says once: `<pool>.<tag>.<weight|retain_s|admit|demote|promote>` and
`watermarks.<tier>.<high|low>`. A reader that names a setting `<component>.<name>` has the
library's names again. The types, ranges and texts are catalog()'s knobs. A class is a setting
once the store has seen a key of it, so the document grows as the store runs.

Nothing but the last operations is kept here. Every request reads the store, so a change made
by another path (`mori umbp apply`, an engine) is in the next document: `current_value` and
`initial_value` are the store's table and table_at_start, `revision` the sum of the versions
the store counts, `boot_id` its start. A write is checked whole before the store is called;
between that check and the call another writer of the store's own socket can still get in: the
store replaces a table without comparing versions.

`advice` lists alternative policies from optimize.tune() in rank order. Each item contains
all changes to apply together. Reading the document never changes the store.
"""

from __future__ import annotations

import hmac
import json
import math
import sys
import threading
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Mapping, Sequence

from . import autotune, catalog, optimize, state, writes
from .rules import CHAIN_FIXED, FIELD, MARK_STEP

API = "settings/1"
PREFIX = "umbp."  # of the library's names; a name of the document is without it
OPERATIONS = 16  # the writes remembered by their operation_id
MARK_GAP = 0.01  # a pair's low stays this far under its high
BODY_MAX = 1 << 20  # bytes of a request body that are read
_TYPE = {"float": "number", "bool": "boolean", "cat": "string", "ladder": "integer"}


def _with(steps: list, told: Sequence) -> list:
    """A ladder's steps, and a value in force or at start that is none of them where its size
    puts it (0, "never", stays last): what the store works by is told whatever a tuner tries.
    """
    for v in told:
        if v not in steps:
            steps.insert(
                next((i for i, s in enumerate(steps) if s == 0 or s > v), len(steps)), v
            )
    return steps


def entries(
    st: dict, chain: Sequence[str] = ("kv",), tiers: Sequence[str] | None = None
) -> dict:
    """name -> its entry in the document, for every setting the state `st` speaks for.
    A watermark's range is what one write may set now: its pair stays in order and a drop is at
    most one MARK_STEP (it evicts at once), or as far as the value the store started with. A
    range also holds the value in force and the value at start, wherever another path put them.
    """
    facts = state.facts(st, chain=chain, tiers=tiers)
    values = state.read(st, chain)[0]
    began = state.at_start(st)
    start = state.read(began, chain)[0] if began else {}
    pairs, lower = state.marks(st), len(facts["umbp.tiers"]) > 1
    out = {}
    for k in catalog.catalog(facts).knobs:
        if k.name not in values:
            continue
        now, first = values[k.name], start.get(k.name)
        told = [v for v in (now, first) if v is not None]
        e = {"type": _TYPE[k.kind]}
        if k.choices:
            e["enum"] = _with(list(k.choices), told)
        elif k.kind == "float":
            lo, hi = k.lo, k.hi
            if k.name.startswith("umbp.watermarks."):
                tier, which = k.name.split(".")[2:]
                high, low = pairs[tier]
                if which == "high":
                    lo = max(lo, low + MARK_GAP, high - MARK_STEP)
                else:
                    lo, hi = max(lo, low - MARK_STEP), min(hi, high - MARK_GAP)
            # (rounded to take the float noise off a difference, by less than marks_plan lets through)
            e["minimum"] = min(round(lo, 9), *told)
            e["maximum"] = max(round(hi, 9), *told)
        e["current_value"] = now
        if first is not None:
            e["initial_value"] = first
        field = FIELD.get(k.name.rsplit(".", 1)[1])  # None: a watermark
        if not lower and field and field.lower:
            e.update(applicable=False, reason="the store has no lower tier")
        e["description"] = k.doc
        out[k.name[len(PREFIX) :]] = e
    for pool in facts["umbp.chain_pools"]:  # fixed, and there to be read
        for tag in facts["umbp.pools"][pool]:
            for field in CHAIN_FIXED:
                out[f"{pool}.{tag}.{field}"] = {
                    "type": _TYPE[FIELD[field].kind],
                    "current_value": FIELD[field].default,
                    "writable": False,
                    "description": "fixed: a gap in a prefix chain loses what follows it",
                }
    return out


def refusal(e: Mapping, v) -> str:
    """Why `v` is not a value the entry `e` takes; "" when it is one."""
    kind = e["type"]
    if kind == "boolean":
        return "" if isinstance(v, bool) else "not a boolean"
    if kind == "string":
        ok = isinstance(v, str)
    else:
        ok = (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and (kind == "number" or float(v).is_integer())
        )
    if not ok:
        return f"not a {kind}"
    if "enum" in e:
        return "" if v in e["enum"] else f"not one of {e['enum']}"
    if not e["minimum"] <= v <= e["maximum"]:
        return f"not in {e['minimum']} to {e['maximum']}"
    return ""


def _error(word: str, detail: str) -> dict:
    return {"error": word, "detail": detail}


def _generation(st: dict) -> tuple:
    return st.get("started_unix_s"), state.revision(st)


class Store:
    """One UMBP store behind the document.

    client   a client of the store (umbp_entry.client)
    chain    the pools whose classes hold prefix chains: their admit and demote are fixed
    tiers    the store's media, top first, where the caller knows them (state.facts)
    protect  classes (`umbp.<pool>.<tag>`, the library's names) the advice leaves alone
    page     () -> the store's metrics page as text, for the advice; None without one
    window_s, every_s   the advice is read from the samples of the last window_s, one every every_s
    top_k    maximum number of complete alternative policies
    facts    optimizer facts or a function of the current samples. For a daily SSD budget,
             report bytes spent before the window and seconds left at its end.
    """

    def __init__(
        self,
        client,
        chain: Sequence[str] = ("kv",),
        tiers: Sequence[str] | None = None,
        protect: Sequence[str] = (),
        page: Callable[[], str] | None = None,
        window_s: float = 3600.0,
        every_s: float = 30.0,
        policy: str = API,
        component: str = "umbp",
        top_k: int = 5,
        facts: Mapping | Callable[[Sequence[Mapping]], Mapping] | None = None,
    ):
        self.client, self.chain, self.tiers = client, tuple(chain), tiers
        self.protect, self.page, self.policy = tuple(protect), page, policy
        self.component, self.every_s = component, every_s
        self.top_k = top_k
        self.facts = {} if facts is None else facts
        self._ranking = None
        self.lock = (
            threading.Lock()
        )  # one request at a time: a write reads, checks, writes
        self.io = threading.Lock()  # one call into the store at a time
        self.operations: OrderedDict = OrderedDict()
        self._boot = None
        self.samples: deque = deque(maxlen=max(2, int(window_s / every_s) + 1))

    def _state(self) -> dict:
        with self.io:
            text = self.client.get_pool_rules_state()
        if not text:
            raise RuntimeError("this store has no pool rules")
        return json.loads(text)

    def _current(self) -> dict:
        """GET and POST hold self.lock. An operation ID belongs to one store boot."""
        st = self._state()
        if self._boot != st.get("started_unix_s"):
            self.operations.clear()
            self._boot = st.get("started_unix_s")
        return st

    # ------------------------------------------------------------------------------ advice
    def sample(self) -> None:
        """One more sample of the store for the advice (autotune.record's shape). A read that
        fails is left out."""
        try:
            st = self._state()
            page = autotune.parse_page(self.page()) if self.page else {}
        except (
            Exception
        ):  # noqa: BLE001 - the store or its page did not answer this once
            return
        with self.lock:
            if self.samples and _generation(self.samples[-1]["state"]) != _generation(
                st
            ):
                self.samples.clear()  # Only compare counters under one policy and boot.
            self._ranking = None
            self.samples.append({"t": time.time(), "state": st, "page": page})

    def keep_sampling(self, stop: threading.Event | None = None) -> None:
        while not (stop and stop.is_set()):
            self.sample()
            time.sleep(self.every_s)

    def _advice(self, st: dict, found: Mapping) -> list:
        """Rank once per sample window and set of facts. A policy is indivisible."""
        if len(self.samples) < 2 or _generation(
            self.samples[-1]["state"]
        ) != _generation(st):
            return []
        samples = list(self.samples)
        try:
            facts = dict(self.facts(samples) if callable(self.facts) else self.facts)
            if self._ranking is None or self._ranking[0] != facts:
                got = optimize.tune(
                    samples,
                    chain=self.chain,
                    tiers=self.tiers,
                    protect=self.protect,
                    policy=self.policy,
                    facts=facts,
                    top_k=self.top_k,
                )
                self._ranking = facts, got["items"]
            items = []
            for item in self._ranking[1]:
                changes = item["values"]
                if any(
                    not writes.rule_name(name) or name.rsplit(".", 1)[0] in self.protect
                    for name in changes
                ):
                    continue
                values = {n.removeprefix(PREFIX): v for n, v in changes.items()}
                if any(
                    n not in found
                    or found[n].get("writable") is False
                    or found[n].get("applicable") is False
                    or refusal(found[n], v)
                    for n, v in values.items()
                ) or all(found[n]["current_value"] == v for n, v in values.items()):
                    continue
                why = {
                    "text": " ".join(item["text"]),
                    "window_s": round(samples[-1]["t"] - samples[0]["t"], 1),
                    "classes": [c.removeprefix(PREFIX) for c in item["classes"]],
                    "score_mb_per_s": item["score"],
                    "projected_bytes": item["projected_bytes"],
                }
                items.append({"values": values, "why": why})
            return items
        except Exception as e:  # noqa: BLE001 - optional advice must not hide settings
            print(
                f"mori umbp settings: no advice ({type(e).__name__}: {e})",
                file=sys.stderr,
            )
            return []

    # ---------------------------------------------------------------------------- document
    def _document(self, st: dict) -> dict:
        found = entries(st, self.chain, self.tiers)
        return {
            "api": API,
            "component": self.component,
            "boot_id": str(st.get("started_unix_s")),
            "revision": state.revision(st),
            "settings": found,
            "advice": self._advice(st, found),
            "operations": dict(self.operations),
        }

    def get(self) -> dict:
        with self.lock:
            return self._document(self._current())

    def post(self, body) -> tuple:
        """(status, reply) of one write: the module's head lists them."""
        if not (
            isinstance(body, dict)
            and isinstance(body.get("values"), dict)
            and body["values"]
        ):
            return 400, _error("invalid", 'the body is {"values": {name: value}, ...}')
        values, op, held = (
            body["values"],
            body.get("operation_id"),
            body.get("if_revision"),
        )
        if op is not None and not (isinstance(op, str) and 1 <= len(op) <= 128):
            return 400, _error(
                "invalid", "operation_id is a string of 1 to 128 characters"
            )
        if held is not None and (isinstance(held, bool) or not isinstance(held, int)):
            return 400, _error("invalid", "if_revision is an integer")
        with self.lock:
            try:
                st = self._current()
                boot, now = str(st.get("started_unix_s")), state.revision(st)
                if body.get("if_boot_id") not in (None, boot):
                    return 409, _error(
                        "conflict", "the store has restarted since that boot_id"
                    )
                if op in self.operations:  # the same write again: carried out once
                    if self.operations[op]["values"] != values:
                        return 409, _error(
                            "conflict", f"operation_id {op!r} was used for other values"
                        )
                    return 200, {**self._document(st), "operation_id": op}
                if held is not None and held != now:
                    return 409, _error("conflict", f"the revision is {now}, not {held}")
                found = entries(st, self.chain, self.tiers)
                bad = []
                for n, v in values.items():
                    e = found.get(n)
                    why = (
                        "not a setting"
                        if e is None
                        else (
                            "fixed while the store runs"
                            if e.get("writable") is False
                            else refusal(e, v)
                        )
                    )
                    bad += [f"{n}: {why}"] if why else []
                if bad:
                    return 400, _error("invalid", "; ".join(bad))
                try:
                    self._write(st, {PREFIX + n: v for n, v in values.items()})
                except ValueError as e:  # the store's own refusal, or the pair's
                    return 400, _error("invalid", str(e))
                if op is not None:
                    self.operations[op] = {"state": "succeeded", "values": dict(values)}
                    while len(self.operations) > OPERATIONS:
                        self.operations.popitem(last=False)
                reply = self._document(self._current())
            except (
                Exception
            ) as e:  # noqa: BLE001 - what went wrong inside is not the caller's
                print(f"mori umbp settings: {type(e).__name__}: {e}", file=sys.stderr)
                return 500, _error(
                    "failed", "write unconfirmed, read current settings before retrying"
                )
            return 200, {**reply, **({"operation_id": op} if op is not None else {})}

    def _write(self, st: dict, values: Mapping) -> None:
        """All of `values` (by the library's names) or none. What can be checked is checked
        before the store is called: a pool's table is taken whole by the store, a tier's pair
        too, and what was written is put back if a later call is refused all the same.
        ValueError: a refusal."""
        tables = {
            pool: writes.table_write(st, pool, vals, self.policy, self.chain)
            for pool, vals in writes.by_pool(values).items()
        }
        marks = {n: v for n, v in values.items() if n.startswith("umbp.watermarks.")}
        error, pairs = writes.marks_plan(st, marks, state.at_start(st))
        if error:
            raise ValueError(error)
        for tier, (high, low) in pairs.items():
            if not low < high:
                raise ValueError(f"tier {tier}: low {low} is not under high {high}")
        done = []
        with self.io:
            try:
                for pool, table in tables.items():
                    if table is None:
                        continue
                    old = dict(st["pools"][pool].get("table") or {})
                    old.pop("version", None)
                    self.client.set_pool_rules(pool, json.dumps(table))
                    done.append((self.client.set_pool_rules, (pool, json.dumps(old))))
                for tier, (high, low) in pairs.items():
                    self.client.set_eviction_watermarks(tier, high, low)
                    done.append(
                        (
                            self.client.set_eviction_watermarks,
                            (tier, *state.marks(st)[tier]),
                        )
                    )
            except Exception:
                for call, args in reversed(done):
                    call(*args)
                raise


def serve(
    store: Store,
    host: str = "127.0.0.1",
    port: int = 9400,
    admin_key: str = "",
    open_writes: bool = False,
) -> ThreadingHTTPServer:
    """The store's document at http://host:port/settings; the caller runs serve_forever().
    A write needs the management credential, `Authorization: Bearer <admin_key>`: 401 without
    it, 403 when none is set up. `open_writes`: no check here, for an address that only a
    gateway which checks reaches. Reads are open; no reply or log line holds a credential.
    """

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict) -> None:
            text = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

        def _here(self) -> bool:
            if self.path.split("?")[0].rstrip("/") == "/settings":
                return True
            self._reply(404, {"error": "not found"})
            return False

        def do_GET(self):  # noqa: N802 - http.server's name
            if not self._here():
                return
            try:
                self._reply(200, store.get())
            except Exception as e:  # noqa: BLE001
                print(f"mori umbp settings: {type(e).__name__}: {e}", file=sys.stderr)
                self._reply(500, _error("failed", "the store did not answer"))

        def do_POST(self):  # noqa: N802
            if not self._here():
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(length, BODY_MAX))
            if not open_writes:
                given = self.headers.get("Authorization", "").encode()
                if not admin_key:
                    return self._reply(403, {"error": "forbidden"})
                if not hmac.compare_digest(given, f"Bearer {admin_key}".encode()):
                    return self._reply(401, {"error": "unauthorized"})
            kind = (
                (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            )
            if kind != "application/json":
                return self._reply(415, {"error": "unsupported"})
            try:
                body = json.loads(raw) if length <= BODY_MAX else None
            except ValueError:
                body = None
            self._reply(*store.post(body))

        def log_message(
            self, *args
        ):  # a tuner reads every few seconds: no line a request
            pass

    return ThreadingHTTPServer((host, port), Handler)
