#!/usr/bin/env python3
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

"""Validate standalone UMBP flow snapshots and write an offline HTML replay."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

_EVENTS = set(
    "probe lookup fetch load ahead eviction local_copy peer_copy store_read store_write "
    "duplicate dram_resolve ssd_resolve dram_commit ssd_commit dram_evict ssd_evict demote promote".split()
)
_LOCAL = _EVENTS - {"peer_copy", "store_read", "store_write"}
_BASE = set("schema run role instance period_ms seq phase wall_us mono_us rows".split())
_ID = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_MAX = (1 << 53) - 1  # exact integer limit in the portable browser report
_MAX_FRAMES = 200_000


def _check(value, message):
    if not value:
        raise ValueError(message)


def _object(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate JSON field")
    return result


def _label(value):
    return isinstance(value, str) and _ID.fullmatch(value) and value != "other"


def _counter(value):
    return type(value) is int and 0 <= value <= _MAX


def _parse(raw, start):
    obj = json.loads(raw, object_pairs_hook=_object)
    _check(isinstance(obj, dict), "expected snapshot object")
    fields = _BASE | {"peers", "nodes"} if start else _BASE
    _check(set(obj) == fields, "unexpected or missing capture fields")
    for key in ("schema", "period_ms", "seq", "wall_us", "mono_us"):
        _check(_counter(obj[key]), f"invalid {key}")
    _check(obj["schema"] == 1, "unsupported schema")
    _check(100 <= obj["period_ms"] <= 60000, "invalid sample period")
    _check(_label(obj["run"]) and _label(obj["instance"]), "invalid run or instance")
    _check(obj["role"] in ("prefill", "decode"), "invalid role")
    if start:
        _check(
            obj["phase"] == "start" and obj["seq"] == 0 and obj["rows"] == [],
            "missing baseline",
        )
        labels = set()
        for field in ("peers", "nodes"):
            seq = obj[field]
            _check(
                isinstance(seq, list) and len(seq) <= 8 and all(map(_label, seq)),
                "invalid aliases",
            )
            labels.update(seq)
        _check(len(labels) <= 8 and obj["instance"] not in labels, "invalid topology")
    else:
        _check(obj["phase"] in ("tick", "stop"), "restart detected, split captures")
    return obj


def _rows(obj, base, old):
    rows = obj["rows"]
    _check(
        isinstance(rows, list) and len(rows) <= 10 * len(_EVENTS),
        "invalid counter table",
    )
    cumulative, delta = {}, []
    for row in rows:
        _check(isinstance(row, list) and len(row) == 7, "invalid counter row")
        event, endpoint, *values = row
        _check(isinstance(event, str) and event in _EVENTS, "unknown event")
        _check(endpoint == "other" or _label(endpoint), "invalid endpoint")
        if event in _LOCAL:
            _check(endpoint == base["instance"], "non-local tier event")
        elif event == "peer_copy":
            _check(endpoint == "other" or endpoint in base["peers"], "unknown peer")
        else:
            _check(
                endpoint in [base["instance"], "other", *base["nodes"]],
                "unknown Store node",
            )
        key = event, endpoint
        _check(
            key not in cumulative and all(map(_counter, values)),
            "invalid or duplicate counter",
        )
        cumulative[key] = values
        diff = [value - before for value, before in zip(values, old.get(key, [0] * 5))]
        _check(min(diff) >= 0, "counter reset")
        if any(diff):
            delta.append([event, endpoint, *diff])
    _check(old.keys() <= cumulative.keys(), "counter disappeared")
    return cumulative, delta


def read_capture(path):
    """Assign complete observed intervals to UTC cells, never split totals."""
    path = Path(path)
    _check(
        path.is_file() and path.stat().st_size <= 64 << 20,
        "capture must be a file up to 64 MiB",
    )
    base = previous = None
    warnings, frames, old = [], {}, {}
    omitted = 0
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            _check(
                line <= _MAX_FRAMES + 2 and len(raw) <= 65536,
                "too many samples or oversized row",
            )
            if not raw.endswith(b"\n"):
                warnings.append("Ignored unfinished final line")
                break
            try:
                obj = _parse(raw, base is None)
                if base is None:
                    base = previous = obj
                    period = base["period_ms"] * 1000
                    first = base["wall_us"] // period
                    previous_boundary = first
                    continue
                for key in ("run", "role", "instance", "period_ms"):
                    _check(obj[key] == base[key], f"changed {key}")
                _check(previous["phase"] != "stop", "data after stop")
                _check(obj["seq"] > previous["seq"], "sequence reset")
                dw = obj["wall_us"] - previous["wall_us"]
                dt = obj["mono_us"] - previous["mono_us"]
                _check(dw > 0 and dt > 0, "non-increasing timestamp")
                _check(abs(dt - dw) <= period // 10, "UTC clock step, unsafe to align")
                old, delta = _rows(obj, base, old)
                final = obj["phase"] == "stop"
                # Tick timestamps have scheduling jitter. A graceful stop
                # closes the current partial interval even close to a boundary.
                next_boundary = previous_boundary + 1
                if final and obj["wall_us"] <= next_boundary * period + period // 4:
                    boundary = next_boundary
                elif final:
                    boundary = (obj["wall_us"] + period - 1) // period
                else:
                    # Regular ticks are scheduled after the UTC boundary.
                    # Flooring also handles a very late tick followed quickly
                    # by the next on-time tick without counting either twice.
                    boundary = obj["wall_us"] // period
                _check(boundary > previous_boundary, "ambiguous or repeated UTC bin")
                _check(boundary - first <= _MAX_FRAMES, "capture covers too many bins")
                safe = (
                    boundary == previous_boundary + 1
                    and obj["seq"] == previous["seq"] + 1
                    and dt <= period * 5 // 4
                    and (
                        final or abs(obj["wall_us"] - boundary * period) <= period // 4
                    )
                    and (
                        previous is base
                        or abs(previous["wall_us"] - previous_boundary * period)
                        <= period // 4
                    )
                )
                if safe:
                    partial = previous is base or final
                    frames[boundary - first - 1] = [
                        previous["wall_us"],
                        obj["wall_us"],
                        dt,
                        partial,
                        delta,
                    ]
                else:
                    omitted += boundary - previous_boundary
                previous_boundary, previous = boundary, obj
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name} line {line}: {exc}") from exc
    _check(base, f"{path.name}: missing start")
    if previous["phase"] != "stop":
        warnings.append("No stop snapshot, coverage ends at the last complete sample")
    if omitted:
        warnings.append(f"{omitted} bin(s) omitted due to sample gaps or late ticks")
    if not frames:
        warnings.append("No usable intervals")
    host = {
        "id": base["instance"],
        "role": base["role"],
        "peers": base["peers"],
        "nodes": base["nodes"],
        # A reader may only have been active during a dropped interval.
        # The cumulative table still rules out attributing its reads to a peer.
        "read_store": any(
            event == "store_read" and values[0] > 0
            for (event, _), values in old.items()
        ),
        "begin": first,
        "frames": [frames.get(i) for i in range(previous_boundary - first)],
    }
    return base["run"], base["period_ms"], host, warnings


def dataset(paths, expected=(), note=""):
    """Read one capture per instance. A host can only have one counter epoch."""
    _check(
        0 < len(paths) <= 32 and len(note) <= 500,
        "supply 1–32 files and at most 500 note characters",
    )
    _check(
        sum(Path(p).stat().st_size for p in paths) <= 128 << 20,
        "combined files exceed 128 MiB",
    )
    run = period = None
    warnings, hosts = [], {}
    for path in paths:
        name, ms, host, issues = read_capture(path)
        ident = host["id"]
        _check(not run or (name == run and ms == period), "mixed run IDs or periods")
        _check(ident not in hosts, "duplicate instance or multiple epochs")
        run, period, hosts[ident] = name, ms, host
        warnings.extend(f"{ident} · {issue}" for issue in issues)
    _check(any(any(h["frames"]) for h in hosts.values()), "no usable intervals")
    start = min(h["begin"] for h in hosts.values())
    count = max(h["begin"] + len(h["frames"]) for h in hosts.values()) - start
    _check(count <= _MAX_FRAMES, "excessive clock spread or run duration")
    declared = set()
    populated = set()
    for host in hosts.values():
        host["begin"] -= start
        declared.update(host["peers"] + host["nodes"])
        populated.update(
            i + host["begin"] for i, frame in enumerate(host["frames"]) if frame
        )
    for label in expected:
        _check(_label(label), "invalid expected instance")
        declared.add(label)
    if declared - hosts.keys():
        warnings.append(
            "Missing captures for " + ", ".join(sorted(declared - hosts.keys()))
        )
    if len(populated) < count:
        warnings.append(f"{count - len(populated)} bin(s) with no observations")
    if len(hosts) > 1 and not any(
        all(
            0 <= i - h["begin"] < len(h["frames"]) and h["frames"][i - h["begin"]]
            for h in hosts.values()
        )
        for i in sorted(populated)
    ):
        warnings.append("No common observed bin across all instances")
    return {
        "run": run,
        "note": note,
        "period": period * 1000,
        "start": start * period * 1000,
        "count": count,
        "warnings": warnings,
        "hosts": list(hosts.values()),
        "missing": sorted(declared - hosts.keys()),
    }


def _check_ranks(ranks):
    _check(isinstance(ranks, list) and len(ranks) <= 256, "invalid rank list")
    count = total = 0
    seen = set()
    for entry in ranks:
        _check(
            isinstance(entry, dict)
            and set(entry) == {"rank", "slots", "slot_bytes", "samples"},
            "invalid rank fields",
        )
        rank, slots, size = entry["rank"], entry["slots"], entry["slot_bytes"]
        _check(_counter(rank) and rank not in seen, "invalid or duplicate rank")
        seen.add(rank)
        _check(
            _counter(slots) and _counter(size) and slots and size,
            "invalid slot capacity",
        )
        total += slots * size
        _check(total <= _MAX, "excessive L1 capacity")
        samples = entry["samples"]
        _check(isinstance(samples, list), "expected rank readings array")
        count += len(samples)
        last = 0
        for sample in samples:
            _check(
                isinstance(sample, list)
                and len(sample) == 3
                and all(map(_counter, sample)),
                "invalid rank reading",
            )
            when, cached, vacant = sample
            _check(when > last, "non-increasing rank timestamps")
            _check(cached + vacant <= slots, "rank count exceeds capacity")
            last = when
    return count


def _check_annotations(payload, hosts):
    media = payload.get("media", {})
    _check(
        isinstance(media, dict) and media.keys() <= {"peer", "local", "remote", "tier"},
        "unknown transport family",
    )
    for entry in media.values():
        _check(
            isinstance(entry, dict) and set(entry) == {"label", "detail"},
            "bad media entry",
        )
        for field, limit in (("label", 48), ("detail", 1024)):
            text = entry[field]
            _check(
                isinstance(text, str)
                and text.strip()
                and len(text) <= limit
                and text.isprintable(),
                f"invalid transport {field}",
            )
    layout = payload.get("layout", {})
    _check(
        isinstance(layout, dict) and layout.keys() <= hosts.keys(),
        "unknown layout host",
    )
    for entry in layout.values():
        _check(
            isinstance(entry, dict) and set(entry) == {"gpus", "parallelism"},
            "invalid layout",
        )
        count, name = entry["gpus"], entry["parallelism"]
        _check(type(count) is int and 1 <= count <= 1024, "invalid GPU count")
        _check(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9+._-]{1,24}", name),
            "invalid parallelism label",
        )


def _sidecar(path):
    with Path(path).open("rb") as stream:
        raw = stream.read((16 << 20) + 1)
    _check(len(raw) <= 16 << 20, "sidecar exceeds 16 MiB")
    try:
        return json.loads(raw, object_pairs_hook=_object)
    except RecursionError as exc:
        raise ValueError("excessive sidecar JSON nesting") from exc


def attach_resident(data, path):
    """Attach independent occupancy and topology information for this run."""
    payload = _sidecar(path)
    _check(
        isinstance(payload, dict)
        and {"run", "hosts"}
        <= payload.keys()
        <= {"run", "hosts", "hbm", "media", "layout", "store_reader"},
        "expected occupancy run and hosts",
    )
    _check(payload["run"] == data["run"], "different occupancy run ID")
    hosts = {host["id"]: host for host in data["hosts"]}
    _check_annotations(payload, hosts)
    # The operator attests to one requester across the complete run.
    # Windowed resolution and receive timestamps need not coincide.
    if "store_reader" in payload:
        reader = payload["store_reader"]
        _check(
            len(hosts) == 2
            and not data["missing"]
            and _label(reader)
            and reader in hosts,
            "store_reader requires a known reader and two complete host identities",
        )
        for alias, host in hosts.items():
            if alias != reader:
                _check(
                    not host["read_store"],
                    "Store reads observed on another requester",
                )
    series = payload["hosts"]
    _check(
        isinstance(series, dict) and series.keys() <= hosts.keys(),
        "unknown occupancy host",
    )
    hbm = payload.get("hbm", {})
    _check(isinstance(hbm, dict) and hbm.keys() <= hosts.keys(), "unknown L1 host")
    count = sum(_check_ranks(ranks) for ranks in hbm.values())
    _check(count <= _MAX_FRAMES, "too many L1 readings")
    for tiers in series.values():
        _check(
            isinstance(tiers, dict) and tiers.keys() <= {"DRAM", "SSD"},
            "invalid Store tier",
        )
        for samples in tiers.values():
            _check(isinstance(samples, list), "expected Store readings array")
            count += len(samples)
            _check(count <= _MAX_FRAMES, "too many Store readings")
            last, capacity = 0, None
            for sample in samples:
                _check(
                    isinstance(sample, list)
                    and len(sample) == 3
                    and all(map(_counter, sample)),
                    "invalid Store reading",
                )
                when, used, total = sample
                _check(when > last, "non-increasing occupancy timestamps")
                _check(
                    0 < total and used <= total, "invalid occupied bytes or capacity"
                )
                _check(capacity in (None, total), "changed Store capacity")
                last, capacity = when, total
    if "store_reader" in payload:
        data["store_reader"] = payload["store_reader"]
    if "media" in payload:
        data["media"] = payload["media"]
    for alias, layout in payload.get("layout", {}).items():
        hosts[alias]["layout"] = layout
    for alias, ranks in hbm.items():
        hosts[alias]["hbm"] = ranks
    for alias, tiers in series.items():
        hosts[alias]["resident"] = tiers


def attach_mori_io(data, path):
    """Read only native MoRI-IO FABRIC completion intervals for this run."""
    io = _sidecar(path)
    keys = "schema provider run source destination senders receivers period_us frames".split()
    _check(isinstance(io, dict) and set(io) == set(keys), "unexpected MoRI-IO fields")
    _check(_counter(io["schema"]) and io["schema"] == 1, "invalid MoRI-IO schema")
    _check(
        io["provider"] == "mori.io.fabric", "expected direct MoRI-IO FABRIC counters"
    )
    _check(io["run"] == data["run"], "different MoRI-IO run ID")
    roles = {host["id"]: host["role"] for host in data["hosts"]}
    for key, role in (("source", "prefill"), ("destination", "decode")):
        name = io[key]
        _check(
            _label(name) and (roles.get(name) == role or name in data["missing"]),
            f"invalid MoRI-IO {key}",
        )
    _check(io["source"] != io["destination"], "identical MoRI-IO endpoints")
    for name, expected in (("senders", [0, 1]), ("receivers", [0, 1, 2, 3])):
        ranks = io[name]
        _check(
            ranks == expected and all(map(_counter, ranks)), f"invalid MoRI-IO {name}"
        )
    period = io["period_us"]
    _check(_counter(period) and period == 1_000_000, "expected one-second MoRI-IO bins")
    frames = io["frames"]
    _check(
        isinstance(frames, list) and len(frames) <= _MAX_FRAMES,
        "invalid MoRI-IO frames",
    )
    seen = set()
    totals = [0] * 7
    for frame in frames:
        _check(
            isinstance(frame, list)
            and len(frame) == 5
            and all(map(_counter, frame[:4])),
            "invalid MoRI-IO interval",
        )
        start, end, rank, elapsed, rows = frame
        _check(
            start % period == 0 and end - start == period and 0 < elapsed <= 2 * period,
            "invalid MoRI-IO clock interval",
        )
        _check(
            rank in io["senders"] and (start, rank) not in seen,
            "unknown or repeated sender",
        )
        seen.add((start, rank))
        _check(
            isinstance(rows, list) and len(rows) == len(io["receivers"]),
            "missing MoRI-IO receiver",
        )
        for peer, row in zip(io["receivers"], rows):
            _check(
                isinstance(row, list)
                and len(row) == 8
                and all(map(_counter, row))
                and row[0] == peer,
                "unknown, unsorted or invalid MoRI-IO receiver",
            )
            _check(row[1] or not row[2], "completed bytes without a completed batch")
            _check(row[5] or not row[6], "submitted bytes without a submitted batch")
            totals = [a + b for a, b in zip(totals, row[1:])]
    _check(max(totals) <= _MAX, "excessive MoRI-IO aggregate")
    data["mori_io"] = io


def report(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return template.replace("/*__UMBP_FLOW__*/", encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="new HTML file"
    )
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="ID",
        help="warn on missing instance",
    )
    parser.add_argument(
        "--note", default="", help="short provenance note visible on the report"
    )
    parser.add_argument(
        "--resident",
        type=Path,
        help="optional occupancy and topology JSON for the same run",
    )
    parser.add_argument(
        "--mori-io",
        type=Path,
        help="direct MoRI-IO FABRIC P/D counter JSON for this run",
    )
    args = parser.parse_args()
    try:
        data = dataset(args.captures, args.expect, args.note)
        if args.resident:
            attach_resident(data, args.resident)
        if args.mori_io:
            attach_mori_io(data, args.mori_io)
        html = report(data)
        with open(
            args.output, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)
        ) as out:
            out.write(html)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for warning in data["warnings"]:
        print("Warning:", warning, file=sys.stderr)
    print(
        f"{data['run']} · {len(data['hosts'])} instance(s) · {data['count']} bins · {args.output}"
    )


if __name__ == "__main__":
    main()
