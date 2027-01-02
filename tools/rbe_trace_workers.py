#!/usr/bin/env python3
"""Merges recc's per-action worker-identity log into a ninjatracing trace.

tools/rbe_build.sh trace converts a Ninja build's .ninja_log into a Chrome/
Perfetto trace via ninjatracing, but that log only ever sees ninja's own
internal parallel-slot (tid) assignment -- it has no notion of which remote
worker executed a given action. tools/rbe_build_tools.sh's build_recc() patches
our own recc build to append one TSV line per action (digest, cache-hit flag,
worker, \x1f-joined output paths) to $RECC_WORKER_LOG_FILE, written during the
actual ninja build. This script cross-references that file against the
trace's events (matched by output path, which both sides key on).

Just stashing the worker into each matching event's `args` (an earlier version
of this script did only that) is not enough to actually show "which runner
ran this" -- Perfetto only surfaces `args` when you click into one slice's
Arguments panel one at a time; the track/lane itself stays labeled by ninja's
internal thread slot regardless. So on top of that, this adds a second set of
tracks -- one row per distinct remote worker, named after it (via standard
Chrome-trace `process_name`/`thread_name` metadata events) -- and places a
copy of each matched action's slice on its worker's row. This mirrors how
Bazel's own json-trace-profile groups remote actions by worker. The original
per-ninja-slot rows are left untouched (still useful for the
parallelism/overlap view), so both views are selectable side by side in
https://ui.perfetto.dev.

Usage: rbe_trace_workers.py <trace.json> <worker-log.tsv>

Edits <trace.json> in place. Never raises on a malformed/missing worker-log
line -- just skips it -- since this is a best-effort annotation step, not
something that should fail the build or the trace step.
"""
import json
import sys


def load_worker_log(path):
    output_to_info = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 4:
                continue
            digest, cached, worker, outputs_joined = fields
            info = {
                "worker": worker,
                "cached": cached == "1",
                "digest": digest,
            }
            for output_path in outputs_joined.split("\x1f"):
                if output_path:
                    output_to_info[output_path] = info
    return output_to_info


def worker_label(worker_raw):
    """recc just passes through whatever string bb-rbe put in
    ExecutedActionMetadata.worker -- on this cluster that's a small JSON blob
    (e.g. {"hostname":"bb-worker-gpu-...","slot":"gpu-0"}), so pull a readable
    "hostname (slot)" label out of it for the track name. Falls back to the
    raw string for a plain hostname or any other/unexpected format.
    """
    if not worker_raw:
        return "(no worker reported)"
    try:
        parsed = json.loads(worker_raw)
    except (json.JSONDecodeError, TypeError):
        return worker_raw
    if isinstance(parsed, dict) and parsed.get("hostname"):
        slot = parsed.get("slot")
        return f"{parsed['hostname']} ({slot})" if slot else parsed["hostname"]
    return worker_raw


def main():
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <trace.json> <worker-log.tsv>", file=sys.stderr)
        return 1
    trace_path, worker_log_path = sys.argv[1], sys.argv[2]

    output_to_info = load_worker_log(worker_log_path)
    if not output_to_info:
        return 0

    with open(trace_path, encoding="utf-8") as f:
        events = json.load(f)

    # Perfetto's UI lists process tracks in pid order -- putting the new
    # "Remote workers" process at the lowest pid (0) makes it the first thing
    # visible, rather than appearing after ninja's own (often a dozen+)
    # unlabeled "Thread N" slot rows, where it's easy to miss without
    # scrolling (confirmed: that's exactly what was reported). Shift every
    # original event's pid up by one to make room -- ninjatracing's own pid
    # numbering (the index of the .ninja_log file argument on its command
    # line) has no meaning to preserve.
    original_pids = sorted({e["pid"] for e in events if isinstance(e.get("pid"), int)})
    pid_shift = {pid: i + 1 for i, pid in enumerate(original_pids)}
    for event in events:
        if isinstance(event.get("pid"), int):
            event["pid"] = pid_shift[event["pid"]]

    worker_pid = 0
    worker_tid = {}  # label -> tid, in first-seen order
    worker_events = []
    annotated = 0
    for event in events:
        name = event.get("name", "")
        # ninjatracing joins an edge's output paths with ", " into one name.
        for output_path in name.split(", "):
            info = output_to_info.get(output_path)
            if info is None:
                continue
            args = dict(event.get("args") or {})
            args["worker"] = info["worker"]
            args["cached"] = info["cached"]
            args["action_digest"] = info["digest"]
            event["args"] = args
            annotated += 1

            label = worker_label(info["worker"])
            if label not in worker_tid:
                worker_tid[label] = len(worker_tid)
            worker_copy = dict(event)
            worker_copy["pid"] = worker_pid
            worker_copy["tid"] = worker_tid[label]
            worker_events.append(worker_copy)
            break

    if worker_events:
        # Label the shifted-up original process(es) too -- left as a bare,
        # unnamed pid, Perfetto falls back to generic "Thread N" labels for
        # every row in it, which reads identically to (and is easy to
        # mistake for) this new, worker-named group.
        for pid in pid_shift.values():
            events.append({
                "ph": "M", "pid": pid, "name": "process_name",
                "args": {"name": "Ninja build (by parallel slot, not a real worker)"},
            })
        events.append({
            "ph": "M", "pid": worker_pid, "name": "process_name",
            "args": {"name": "Remote workers"},
        })
        for label, tid in worker_tid.items():
            events.append({
                "ph": "M", "pid": worker_pid, "tid": tid, "name": "thread_name",
                "args": {"name": label},
            })
        events.extend(worker_events)

    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(events, f)

    print(
        f"[rbe_trace_workers] annotated {annotated}/{len(events)} trace events "
        f"with worker info across {len(worker_tid)} worker(s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
