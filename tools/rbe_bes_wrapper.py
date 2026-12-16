#!/usr/bin/env python3
"""Minimal standalone Build Event Service (BES) publisher for recc-driven
remote compiles (tools/rbe_build.sh), so a build shows up as an "invocation"
on a Bazel-BES-fed portal (e.g. portal.bb-rbe.amd.com/bazel-invocations).

recc (the REAPI client tools/rbe_build.sh wraps the compiler with) has no BES
support at all -- it only talks to the raw Execution/CAS/ActionCache REAPI
services. This is a separate, independent component: it opens its own BES
gRPC stream to publish a minimal BuildStarted/BuildFinished event sequence
around a recc-driven build, using the same bearer-token auth recc uses.

This is an experiment, not a guaranteed feature: the portal may expect fields
only real Bazel populates (full command line, configured targets, etc.) and
render a sparse or broken-looking entry even if the RPCs are accepted without
error.

HAND-VERIFIED, and the portal's actual expectations CONFIRMED FROM ITS OWN
SOURCE (not guessed): portal.bb-rbe.amd.com is an unmodified instance of
github.com/buildbarn/bb-portal (confirmed via its docs/screenshots/
bazel-invocation*.png filenames matching the /bazel-invocations URL path).
Reading its BES ingestion code directly
(internal/api/grpc/bes/server.go, internal/database/buildeventrecorder/*.go)
shows:
  - PublishLifecycleEvent (all 4 calls this script sends: BuildEnqueued,
    InvocationAttemptStarted, InvocationAttemptFinished, BuildFinished) is a
    pure no-op in bb-portal's current implementation -- the handler just
    returns an empty success unconditionally and stores nothing. They're
    still sent here (harmless, and other BES consumers may use them), but
    don't expect them to affect what the portal shows.
  - Of the wire-level `google.devtools.build.v1.BuildEvent` oneof, bb-portal
    ONLY ever looks at the `bazel_event` field (an Any-packed
    build_event_stream.BuildEvent); anything else -- including a wire-level
    `console_output` event -- produces a nil internal record and is silently
    dropped (requestToBuildEventWithInfo / filterNilEvents in
    save_batch.go). A first version of this script
    (invocation eac469ff-3f08-48f4-aee9-1419ad62ba81) sent `console_output`
    believing it might be a more-likely-understood fallback; it is not --
    that mechanism does nothing here, so it has been removed.
  - The ONLY thing that produces visible build-log text in bb-portal is a
    structured `build_event_stream.Progress` message (just `stdout`/`stderr`
    string fields) wrapped as a `bazel_event`, keyed by its
    BuildEventId.ProgressId.opaque_count (used as a `snippet_id`;
    save_progress.go concatenates stderr+stdout per event and
    bes/utils.go's GetNormalizedIncompleteBuildLogs orders/concatenates
    all of an invocation's snippets ascending by that count for display).
    A first version sent only one Progress event on the start side, so only
    "build started" text ever appeared (invocation
    a4d93b4f-3f8f-4d5b-a543-5cfc088255b4) -- cmd_finish() now also sends one,
    with a distinct opaque_count, so finished-side text shows up too.
  - There's no risk of a race with bb-portal's `bep_completed` invocation-done
    flag: per bazel_invocations.sql.go, it's only ever set by a periodic
    stale/idle-invocation cleanup job (based on a last-event-received
    timestamp cutoff), never by receiving a BuildFinished/last_message=True
    event, so sending a finish-side Progress event right after start-side
    events is safe.
  - bb-portal's vendored build_event_stream.proto
    (third_party/bazel/protobuf/build_event_stream.proto) was diffed against
    upstream bazelbuild/bazel master's copy: the fields/messages this script
    uses (Progress, ProgressId, BuildStarted, BuildFinished, BuildEventId)
    are structurally identical -- the diff is comments/docs only (plus one
    extra transitive import upstream has that bb-portal's vendored copy
    lacks, irrelevant to the messages used here).
  - Real build-log text (the `log` subcommand) reuses the same Progress
    mechanism above, chunked across multiple opaque_count-keyed events (one
    gRPC stream message per chunk) to stay well under gRPC's ~4MB default
    message size limit; chunking is done on line boundaries (never splitting
    a line, so never splitting a multi-byte UTF-8 sequence either) after
    decoding the whole file as UTF-8 with errors="replace" up front.
  - Command-line display: saveStarted.go reads BuildStarted.build_tool_
    version/start_time/uuid/command (command only to special-case `query`)
    but does NOT store `command` or `options_description` anywhere
    queryable as a displayed command line -- so cmd_start()'s
    command="build" is cosmetic only, not what drives any command-line UI.
    What bb-portal actually reads for that is a separate event type:
    BuildEventId_OptionsParsed -> saveOptionsParsed(), which stores
    `OptionsParsed.cmd_line`/`explicit_cmd_line` (both `repeated string`)
    straight onto the invocation as its displayed command line. (There's
    also BuildEventId_StructuredCommandLine -> saveStructuredCommandLine(),
    which reads a different, much richer `CommandLine` message with sectioned
    options and requires `CommandLineLabel == "canonical"` -- overkill here;
    OptionsParsed is the simple, sufficient mechanism, so that's what the new
    `cmdline` subcommand sends.)

Proto sources (fetched, not guessed):
  - google/devtools/build/v1/{publish_build_event,build_events,build_status}.proto
    (googleapis/googleapis -- the wire-level BES service + envelope)
  - src/main/java/.../buildeventstream/proto/build_event_stream.proto
    (bazelbuild/bazel -- the structured payload packed into the envelope's
    `bazel_event` Any field: BuildStarted/BuildFinished/etc.)

ONE-TIME SETUP: the generated protobuf/grpc stub modules this imports are
NOT vendored into this repo (they're generated artifacts, same spirit as
recc's own from-source build in rbe_build.sh). Fetch and compile them once:

  mkdir -p /tmp/bes_protos && cd /tmp/bes_protos
  GAPI=https://raw.githubusercontent.com/googleapis/googleapis/master
  BAZEL=https://raw.githubusercontent.com/bazelbuild/bazel/master
  for f in google/devtools/build/v1/publish_build_event.proto \
           google/devtools/build/v1/build_status.proto \
           google/devtools/build/v1/build_events.proto \
           google/api/annotations.proto google/api/http.proto \
           google/api/client.proto google/api/field_behavior.proto \
           google/api/launch_stage.proto google/bytestream/bytestream.proto; do
    mkdir -p "$(dirname "$f")"; curl -fsSL "$GAPI/$f" -o "$f"
  done
  curl -fsSL "$GAPI/google/rpc/status.proto" --create-dirs -o google/rpc/status.proto
  for f in src/main/java/com/google/devtools/build/lib/buildeventstream/proto/build_event_stream.proto \
           src/main/protobuf/command_line.proto \
           src/main/protobuf/invocation_policy.proto \
           src/main/protobuf/option_filters.proto \
           src/main/protobuf/action_cache.proto \
           src/main/protobuf/failure_details.proto \
           src/main/protobuf/strategy_policy.proto \
           src/main/java/com/google/devtools/build/lib/packages/metrics/package_load_metrics.proto \
           src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto/analysis_cache_service_metadata_status.proto; do
    mkdir -p "$(dirname "$f")"; curl -fsSL "$BAZEL/$f" -o "$f"
  done

  pip3 install grpcio grpcio-tools
  mkdir -p /tmp/bes_pb_out
  python3 -m grpc_tools.protoc -I. --python_out=/tmp/bes_pb_out --grpc_python_out=/tmp/bes_pb_out \
    google/devtools/build/v1/publish_build_event.proto \
    google/devtools/build/v1/build_status.proto \
    google/devtools/build/v1/build_events.proto \
    src/main/java/com/google/devtools/build/lib/buildeventstream/proto/build_event_stream.proto \
    src/main/protobuf/command_line.proto src/main/protobuf/invocation_policy.proto \
    src/main/protobuf/option_filters.proto src/main/protobuf/action_cache.proto \
    src/main/protobuf/failure_details.proto src/main/protobuf/strategy_policy.proto \
    src/main/java/com/google/devtools/build/lib/packages/metrics/package_load_metrics.proto \
    src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto/analysis_cache_service_metadata_status.proto \
    google/api/annotations.proto google/api/http.proto google/api/client.proto \
    google/api/field_behavior.proto google/api/launch_stage.proto \
    google/bytestream/bytestream.proto

  BES_PROTO_PATH defaults to /tmp/bes_pb_out (override via env var if you put
  the generated stubs elsewhere).

Usage:
  python3 rbe_bes_wrapper.py start   -> prints a new invocation UUID, opens
                                        the stream, sends BuildEnqueued +
                                        InvocationAttemptStarted + BuildStarted
                                        + a "build started" Progress event,
                                        prints the portal URL, and leaves the
                                        stream's sequence number and next
                                        available Progress opaque_count in a
                                        small state file so `cmdline`/`log`/
                                        `finish` can continue it.
  python3 rbe_bes_wrapper.py cmdline <command> [<command> ...]
                                     -> sends one OptionsParsed event with the
                                        given command(s) as both cmd_line and
                                        explicit_cmd_line, so the portal shows
                                        them as the invocation's command line.
                                        Call once, any time between `start`
                                        and `finish` (it's a plain overwrite
                                        on bb-portal's side, not additive).
  python3 rbe_bes_wrapper.py log <file>
                                     -> reads <file>, chunks it on line
                                        boundaries (~32KB/chunk), and sends
                                        each chunk as its own Progress event
                                        with a fresh opaque_count, so the
                                        file's content is appended to the
                                        invocation's build log. Call any time
                                        between `start` and `finish` (e.g.
                                        once after capturing real build
                                        output to a file).
  python3 rbe_bes_wrapper.py profile <trace.json>
                                     -> uploads the given Chrome/Perfetto
                                        trace (e.g. what `tools/rbe_build.sh
                                        trace` produces from a Ninja build's
                                        .ninja_log) to the Buildbarn CAS via
                                        ByteStream.Write, then sends one
                                        BuildToolLogs event referencing it by
                                        `bytestream://` digest, named
                                        "command.profile.json" -- the exact
                                        name bb-portal's own
                                        saveBuildToolLogs.go matches on to
                                        populate an invocation's
                                        CriticalPath/"Performance" view. Can
                                        be called from a separate process
                                        than `start` (it only needs the
                                        state file `start` left behind), so
                                        this works even after the build
                                        itself has already finished -- e.g.
                                        run `tools/rbe_build.sh build` then
                                        later `tools/rbe_build.sh trace` to
                                        attach a profile to that same,
                                        already-finished invocation.
  python3 rbe_bes_wrapper.py test-result <label> <status> <duration_ms> <exit_code> [<log_file>]
                                     -> sends one TestResult event for a
                                        single test run (label is an
                                        arbitrary string id, e.g. the ctest
                                        test name; status is one of
                                        PASSED/FAILED/TIMEOUT/FLAKY/
                                        INCOMPLETE/REMOTE_FAILURE/
                                        FAILED_TO_BUILD/
                                        TOOL_HALTED_BEFORE_TESTING). If
                                        <log_file> is given, it's uploaded to
                                        CAS the same way `profile` uploads a
                                        trace, and attached as the test's
                                        output log. Must be called between
                                        `start` and `finish` -- like all
                                        other event types, bb-portal rejects
                                        anything received after the
                                        invocation's bep_completed flag is
                                        set (which `finish` does not itself
                                        set, but don't rely on that).
  python3 rbe_bes_wrapper.py test-summary <label> <overall_status> <total_run_count>
                                     -> sends one TestSummary event
                                        aggregating all runs of a label, so
                                        bb-portal's Tests tab shows an
                                        overall per-target status. Call once
                                        per label, after that label's
                                        test-result call(s) and before
                                        `finish`.
  python3 rbe_bes_wrapper.py finish [--success|--failure]
                                     -> sends a "build finished" Progress
                                        event (fresh opaque_count) + BuildFinished
                                        (last_message=True) + InvocationAttemptFinished
                                        + BuildEnqueued's matching BuildFinished,
                                        then closes the stream.

Env vars:
  BES_BACKEND        default: bes.bb-rbe.amd.com:443
  BES_TOKEN_PATH      default: read via BB_RBE_TOKEN_URL (same token service recc uses)
  BB_RBE_TOKEN_URL    default: https://token.bb-rbe.amd.com/token
  BES_PROTO_PATH      default: /tmp/bes_pb_out (where the generated _pb2 modules live)
  BES_PROJECT_ID      default: "" (empty; PublishLifecycleEvent/PublishBuildToolEventStream
                                require *a* value be set on the request, even if blank)
  BES_STATE_FILE      default: /tmp/rbe_bes_state.json
  BES_LOG_CHUNK_BYTES default: 32768 (approx. max UTF-8-encoded size per
                                Progress chunk sent by `log`)
  CAS_BACKEND         default: cas.bb-rbe.amd.com:443 (used only by `profile`,
                                same cluster recc's own CAS calls go to)
  RECC_CAS_INSTANCE   default: "" (Buildbarn instance name, used only by
                                `profile` to build the bytestream resource
                                name/URI -- matches whatever RECC_CAS_INSTANCE
                                tools/rbe_build.sh itself used for the build)
"""
import hashlib
import json
import os
import sys
import time
import uuid
import urllib.request

import grpc
from google.protobuf import duration_pb2

BES_PROTO_PATH = os.environ.get("BES_PROTO_PATH", "/tmp/bes_pb_out")
sys.path.insert(0, BES_PROTO_PATH)
sys.path.insert(
    0,
    os.path.join(
        BES_PROTO_PATH,
        "src/main/java/com/google/devtools/build/lib/buildeventstream/proto",
    ),
)

from google.devtools.build.v1 import publish_build_event_pb2 as pbe
from google.devtools.build.v1 import publish_build_event_pb2_grpc as pbe_grpc
from google.devtools.build.v1 import build_events_pb2 as be
from google.devtools.build.v1 import build_status_pb2 as bs
from google.protobuf import timestamp_pb2
from google.protobuf import any_pb2
import build_event_stream_pb2 as bep
from google.bytestream import bytestream_pb2 as bsp
from google.bytestream import bytestream_pb2_grpc as bsp_grpc

BES_BACKEND = os.environ.get("BES_BACKEND", "bes.bb-rbe.amd.com:443")
TOKEN_URL = os.environ.get("BB_RBE_TOKEN_URL", "https://token.bb-rbe.amd.com/token")
CAS_BACKEND = os.environ.get("CAS_BACKEND", "cas.bb-rbe.amd.com:443")
CAS_INSTANCE = os.environ.get("RECC_CAS_INSTANCE", "")
PROJECT_ID = os.environ.get("BES_PROJECT_ID", "")
STATE_FILE = os.environ.get("BES_STATE_FILE", "/tmp/rbe_bes_state.json")
LOG_CHUNK_BYTES = int(os.environ.get("BES_LOG_CHUNK_BYTES", 32 * 1024))
BUILD_TOOL_VERSION = "mori-rbe-bes-wrapper/0.1 (non-Bazel, recc-driven)"

# Fixed configuration id used for every test event this script sends --
# real Bazel mints one per actual build configuration, but
# save_test_result.go's/save_test_summary.go's bulk queries only need SOME
# configurations row to exist per invocation that every TargetCompleted/
# TestResult/TestSummary event for that invocation agrees on, so one
# constant id for the whole process is sufficient here.
TEST_CONFIG_ID = "mori-rbe"


def fetch_token():
    with urllib.request.urlopen(TOKEN_URL, timeout=10) as resp:
        data = json.load(resp)
    token = data.get("token")
    if not token:
        raise RuntimeError(f"no 'token' field in response from {TOKEN_URL}")
    return token


def make_channel(backend=None):
    token = fetch_token()
    creds = grpc.composite_channel_credentials(
        grpc.ssl_channel_credentials(),
        grpc.access_token_call_credentials(token),
    )
    return grpc.secure_channel(backend or BES_BACKEND, creds)


def now_ts():
    ts = timestamp_pb2.Timestamp()
    ts.GetCurrentTime()
    return ts


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def load_state():
    with open(STATE_FILE) as f:
        return json.load(f)


def pack_bazel_event(msg):
    a = any_pb2.Any()
    a.Pack(msg, type_url_prefix="type.googleapis.com/")
    return a


def cmd_start():
    invocation_uuid = str(uuid.uuid4())
    build_id = invocation_uuid  # one invocation per "build" for this minimal wrapper

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)

    print(f"[bes] invocation uuid: {invocation_uuid}")
    print(f"[bes] build id:        {build_id}")
    print(f"[bes] backend:         {BES_BACKEND}")

    # --- Lifecycle events (separate RPC, unary) ---
    enqueued = pbe.PublishLifecycleEventRequest(
        service_level=pbe.PublishLifecycleEventRequest.ServiceLevel.NONINTERACTIVE,
        project_id=PROJECT_ID,
        build_event=pbe.OrderedBuildEvent(
            stream_id=be.StreamId(
                build_id=build_id,
                invocation_id=invocation_uuid,
                component=be.StreamId.BuildComponent.CONTROLLER,
            ),
            sequence_number=1,
            event=be.BuildEvent(
                event_time=now_ts(),
                build_enqueued=be.BuildEvent.BuildEnqueued(),
            ),
        ),
    )
    try:
        resp = stub.PublishLifecycleEvent(enqueued, timeout=15)
        print(f"[bes] PublishLifecycleEvent(BuildEnqueued): OK, response={resp}")
    except grpc.RpcError as e:
        print(f"[bes] PublishLifecycleEvent(BuildEnqueued): ERROR "
              f"code={e.code()} details={e.details()!r}")
        save_state({"invocation_uuid": invocation_uuid, "build_id": build_id,
                    "failed_at": "lifecycle_enqueued"})
        return 1

    started_lifecycle = pbe.PublishLifecycleEventRequest(
        service_level=pbe.PublishLifecycleEventRequest.ServiceLevel.NONINTERACTIVE,
        project_id=PROJECT_ID,
        build_event=pbe.OrderedBuildEvent(
            stream_id=be.StreamId(
                build_id=build_id,
                invocation_id=invocation_uuid,
                component=be.StreamId.BuildComponent.CONTROLLER,
            ),
            sequence_number=2,
            event=be.BuildEvent(
                event_time=now_ts(),
                invocation_attempt_started=be.BuildEvent.InvocationAttemptStarted(
                    attempt_number=1,
                ),
            ),
        ),
    )
    try:
        resp = stub.PublishLifecycleEvent(started_lifecycle, timeout=15)
        print(f"[bes] PublishLifecycleEvent(InvocationAttemptStarted): OK, response={resp}")
    except grpc.RpcError as e:
        print(f"[bes] PublishLifecycleEvent(InvocationAttemptStarted): ERROR "
              f"code={e.code()} details={e.details()!r}")
        save_state({"invocation_uuid": invocation_uuid, "build_id": build_id,
                    "failed_at": "lifecycle_started"})
        return 1

    # --- Build tool event stream (bidi streaming): BuildStarted ---
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )

    # children announces this script's first Progress event (opaque_count=1)
    # and the eventual BuildFinished, so consumers that walk the Bazel event
    # graph (rather than just reading wire-level fields) see a chain.
    # Further Progress events (real log chunks from `log`, the "build
    # finished" text from `finish`) use opaque_counts not known yet at start
    # time, so aren't pre-announced here -- bb-portal doesn't gate on this
    # graph being complete anyway (saveProgressBatch stores by opaque_count
    # regardless of whether it was pre-announced as a child of anything).
    started_payload = bep.BuildEvent(
        id=bep.BuildEventId(started=bep.BuildEventId.BuildStartedId()),
        children=[
            bep.BuildEventId(progress=bep.BuildEventId.ProgressId(opaque_count=1)),
            bep.BuildEventId(options_parsed=bep.BuildEventId.OptionsParsedId()),
            bep.BuildEventId(build_finished=bep.BuildEventId.BuildFinishedId()),
        ],
        started=bep.BuildStarted(
            uuid=invocation_uuid,
            start_time=now_ts(),
            build_tool_version=BUILD_TOOL_VERSION,
            command="build",
            working_directory=os.getcwd(),
            host=os.uname().nodename,
        ),
    )

    # This Progress event (opaque_count=1) is what actually makes "build
    # started" show up as log text on the portal -- see the module docstring
    # for how this was confirmed from bb-portal's own source.
    progress_payload = bep.BuildEvent(
        id=bep.BuildEventId(progress=bep.BuildEventId.ProgressId(opaque_count=1)),
        progress=bep.Progress(stdout="mori rbe_bes_wrapper: build started\n"),
    )

    reqs = [
        pbe.PublishBuildToolEventStreamRequest(
            ordered_build_event=pbe.OrderedBuildEvent(
                stream_id=stream_id,
                sequence_number=1,
                event=be.BuildEvent(
                    event_time=now_ts(),
                    bazel_event=pack_bazel_event(started_payload),
                ),
            ),
            notification_keywords=["mori-rbe"],
            project_id=PROJECT_ID,
        ),
        pbe.PublishBuildToolEventStreamRequest(
            ordered_build_event=pbe.OrderedBuildEvent(
                stream_id=stream_id,
                sequence_number=2,
                event=be.BuildEvent(
                    event_time=now_ts(),
                    bazel_event=pack_bazel_event(progress_payload),
                ),
            ),
            project_id=PROJECT_ID,
        ),
    ]

    acked = []
    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter(reqs), timeout=30):
            acked.append((resp.stream_id.invocation_id, resp.sequence_number))
            print(f"[bes] PublishBuildToolEventStream ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(started): ERROR "
              f"code={e.code()} details={e.details()!r}")

    save_state({
        "invocation_uuid": invocation_uuid,
        "build_id": build_id,
        "next_tool_seq": 3,
        "next_opaque_count": 2,
        "errored_at_start": errored is not None,
    })

    url = f"https://portal.bb-rbe.amd.com/invocation/{invocation_uuid}"
    print(f"[bes] portal url (unverified rendering): {url}")
    channel.close()
    return 0 if errored is None else 1


def cmd_cmdline(command_lines):
    """Send one OptionsParsed bazel_event so the portal shows a command line
    for this invocation -- see the module docstring for why OptionsParsed
    (not BuildStarted.command, not StructuredCommandLine) is what bb-portal
    actually reads for this. `command_lines` is a list of full command-line
    strings (e.g. one for `cmake -S ... -B ...`, one for `cmake --build ...`);
    both are stored verbatim as both cmd_line and explicit_cmd_line.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )

    payload = bep.BuildEvent(
        id=bep.BuildEventId(options_parsed=bep.BuildEventId.OptionsParsedId()),
        options_parsed=bep.OptionsParsed(
            cmd_line=command_lines,
            explicit_cmd_line=command_lines,
        ),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(cmdline) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(cmdline): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def chunk_log_text(text, max_bytes=LOG_CHUNK_BYTES):
    """Split text into chunks of at most max_bytes (UTF-8 encoded), never
    splitting a line -- so never splitting a multi-byte UTF-8 sequence
    either, since `text` is already a decoded str by the time this runs.
    """
    chunks = []
    buf = []
    buf_bytes = 0
    for line in text.splitlines(keepends=True):
        line_bytes = len(line.encode("utf-8"))
        if buf and buf_bytes + line_bytes > max_bytes:
            chunks.append("".join(buf))
            buf = []
            buf_bytes = 0
        buf.append(line)
        buf_bytes += line_bytes
    if buf:
        chunks.append("".join(buf))
    return chunks


def cmd_log(path):
    """Send a captured build-log file's content as one Progress bazel_event
    per chunk, each with a fresh opaque_count continuing on from wherever
    `start` (and any prior `log` call) left off -- see the module docstring
    for why Progress/opaque_count is the mechanism bb-portal actually
    displays build-log text from.
    """
    with open(path, "rb") as f:
        raw = f.read()
    # errors="replace" rather than failing outright: compiler/linker output
    # occasionally isn't strictly valid UTF-8 (e.g. a stray byte from some
    # tool), and this is best-effort log relaying, not a correctness-critical
    # path.
    text = raw.decode("utf-8", errors="replace")
    chunks = chunk_log_text(text)
    if not chunks:
        print(f"[bes] log: {path} is empty, nothing to send")
        return 0

    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)
    opaque_count = state.get("next_opaque_count", 2)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )

    reqs = []
    for chunk in chunks:
        payload = bep.BuildEvent(
            id=bep.BuildEventId(progress=bep.BuildEventId.ProgressId(opaque_count=opaque_count)),
            progress=bep.Progress(stdout=chunk),
        )
        reqs.append(pbe.PublishBuildToolEventStreamRequest(
            ordered_build_event=pbe.OrderedBuildEvent(
                stream_id=stream_id,
                sequence_number=seq,
                event=be.BuildEvent(
                    event_time=now_ts(),
                    bazel_event=pack_bazel_event(payload),
                ),
            ),
            project_id=PROJECT_ID,
        ))
        seq += 1
        opaque_count += 1

    acked = 0
    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter(reqs), timeout=60):
            acked += 1
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(log): ERROR after "
              f"{acked}/{len(reqs)} chunk(s) acked "
              f"code={e.code()} details={e.details()!r}")

    print(f"[bes] log: sent {len(chunks)} chunk(s) from {path} "
          f"({len(raw)} bytes), {acked}/{len(reqs)} acked")

    state["next_tool_seq"] = seq
    state["next_opaque_count"] = opaque_count
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def upload_blob_to_cas(data):
    """Uploads `data` to the Buildbarn CAS via ByteStream.Write, returning
    (sha256_hex, size_bytes). The write resource-name format
    (`{instance/}uploads/{uuid}/blobs/{hash}/{size}`) and the fact that the
    digest function is correctly inferred from the hash's length (64 hex
    chars -> sha256) when no explicit digest-function segment is given are
    both confirmed directly from buildbarn/bb-storage's own
    pkg/digest/digest.go (NewDigestFromByteStreamWritePath /
    newDigestFromByteStreamPathCommon) -- not guessed, and not just copied
    from Bazel's convention (which happens to match, but wasn't trusted on
    its own given this is a non-Bazel client).
    """
    sha256_hex = hashlib.sha256(data).hexdigest()
    size_bytes = len(data)
    prefix = f"{CAS_INSTANCE}/" if CAS_INSTANCE else ""
    resource_name = f"{prefix}uploads/{uuid.uuid4()}/blobs/{sha256_hex}/{size_bytes}"

    channel = make_channel(CAS_BACKEND)
    stub = bsp_grpc.ByteStreamStub(channel)

    chunk_size = 2 * 1024 * 1024

    def reqs():
        if not data:
            yield bsp.WriteRequest(resource_name=resource_name, write_offset=0,
                                    finish_write=True, data=b"")
            return
        offset = 0
        while offset < len(data):
            chunk = data[offset:offset + chunk_size]
            next_offset = offset + len(chunk)
            yield bsp.WriteRequest(
                resource_name=resource_name,
                write_offset=offset,
                finish_write=(next_offset >= len(data)),
                data=chunk,
            )
            offset = next_offset

    resp = stub.Write(reqs(), timeout=120)
    if resp.committed_size != size_bytes:
        raise RuntimeError(
            f"CAS upload incomplete: committed_size={resp.committed_size}, "
            f"expected {size_bytes}")
    channel.close()
    return sha256_hex, size_bytes


def cmd_profile(path):
    """Uploads a Chrome/Perfetto trace (e.g. the trace.json `tools/
    rbe_build.sh trace` produces from a Ninja build's .ninja_log) to the
    Buildbarn CAS and attaches it to the CURRENT invocation (from the state
    file -- i.e. whatever `start` last ran, possibly in an earlier,
    already-finished process) as a BuildToolLogs event.

    bb-portal's own source (buildeventrecorder/saveBuildToolLogs.go) is what
    dictates the exact contract here, confirmed by reading it directly: it
    matches a BuildToolLogs log entry whose `name` is exactly
    "command.profile.gz" or "command.profile.json", reads ONLY that entry's
    `uri` field (a `bytestream://{instance}/blobs/{hash}/{size}` reference --
    never the File proto's `contents` field, even though that exists), and
    stores just the digest, linking it to the invocation
    (BazelInvocation.SetProfileID). The actual bytes are fetched from CAS
    on demand when the frontend's CriticalPath/"Performance" view renders
    it -- and that view reads plain `name`/`ts`/`dur` fields per event,
    exactly the Chrome Trace Event shape ninjatracing already produces, so
    no Bazel-specific reformatting is needed.
    """
    with open(path, "rb") as f:
        data = f.read()
    sha256_hex, size_bytes = upload_blob_to_cas(data)
    print(f"[bes] profile: uploaded {path} to CAS as sha256:{sha256_hex}/{size_bytes}"
          f" (instance={CAS_INSTANCE!r})")

    uri = (f"bytestream://{CAS_INSTANCE}/blobs/{sha256_hex}/{size_bytes}"
           if CAS_INSTANCE else f"bytestream:///blobs/{sha256_hex}/{size_bytes}")

    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    payload = bep.BuildEvent(
        id=bep.BuildEventId(build_tool_logs=bep.BuildEventId.BuildToolLogsId()),
        build_tool_logs=bep.BuildToolLogs(
            log=[bep.File(name="command.profile.json", uri=uri)],
        ),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(profile) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(profile): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()

    url = f"https://portal.bb-rbe.amd.com/invocation/{invocation_uuid}"
    print(f"[bes] portal url (unverified rendering): {url}")
    return 0 if errored is None else 1


def cmd_configuration():
    """Sends one Configuration bazel_event (id=TEST_CONFIG_ID). Required
    before target-completed/test-result/test-summary: save_target_completed.go
    looks up a `configurations` row by (bazel_invocation_id, configuration_id)
    and errors FailedPrecondition if it's missing, and save_test_result.go's
    bulk insert joins against the same row. Call once per invocation, before
    any target-configured/target-completed/test-result/test-summary call.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    payload = bep.BuildEvent(
        id=bep.BuildEventId(
            configuration=bep.BuildEventId.ConfigurationId(id=TEST_CONFIG_ID),
        ),
        configuration=bep.Configuration(
            mnemonic="mori-rbe", platform_name="linux_x86_64", cpu="k8",
        ),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(configuration) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(configuration): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def cmd_target_completed(label, success):
    """Sends one TargetComplete bazel_event for `label`, announcing the
    initial TestResultId(attempt=1)/TestSummaryId as children -- this is
    what makes save_target_completed.go create the InvocationTarget and
    TestSummary rows that test-result/test-summary join against. Must be
    called after `configuration` and `target-configured` for the same
    label, and before `test-result`/`test-summary`.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    config_ref = bep.BuildEventId.ConfigurationId(id=TEST_CONFIG_ID)
    payload = bep.BuildEvent(
        id=bep.BuildEventId(
            target_completed=bep.BuildEventId.TargetCompletedId(label=label, configuration=config_ref),
        ),
        children=[
            bep.BuildEventId(test_result=bep.BuildEventId.TestResultId(
                label=label, configuration=config_ref, run=1, shard=0, attempt=1)),
            bep.BuildEventId(test_summary=bep.BuildEventId.TestSummaryId(
                label=label, configuration=config_ref)),
        ],
        completed=bep.TargetComplete(success=success),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(target_completed:{label}) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(target_completed:{label}): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def cmd_target_configured(label, target_kind="test"):
    """Sends one TargetConfigured bazel_event for `label`. This is a
    required prerequisite, not cosmetic: bb-portal's save_target_configured.go
    is what creates the Target/TargetKindMapping rows that
    save_test_result.go's and save_test_summary.go's bulk insert/update
    queries join against -- without it, CreateTestResultsBulk silently
    inserts 0 rows ("Expected to insert 1 test results, but 0 were
    inserted") and the test never shows up, confirmed by hitting exactly
    that error with this script before this function was added.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    payload = bep.BuildEvent(
        id=bep.BuildEventId(
            target_configured=bep.BuildEventId.TargetConfiguredId(label=label),
        ),
        configured=bep.TargetConfigured(target_kind=target_kind),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(target_configured:{label}) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(target_configured:{label}): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def cmd_test_result(label, status_name, duration_ms, exit_code, log_path=None):
    """Sends one TestResult bazel_event for a single test run, attached to
    the CURRENT invocation (same state file as `start`/`profile`/`finish`).
    Must be called BEFORE `finish` -- like TargetCompleted/Progress/
    BuildToolLogs, saveTestResult.go rejects events for an invocation whose
    bep_completed flag is already set, so this only works while the
    invocation this state file points at is still open.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    test_action_output = []
    if log_path and os.path.isfile(log_path):
        with open(log_path, "rb") as f:
            data = f.read()
        if data:
            sha256_hex, size_bytes = upload_blob_to_cas(data)
            uri = (f"bytestream://{CAS_INSTANCE}/blobs/{sha256_hex}/{size_bytes}"
                   if CAS_INSTANCE else f"bytestream:///blobs/{sha256_hex}/{size_bytes}")
            test_action_output.append(bep.File(name="test.log", uri=uri))

    duration = duration_pb2.Duration()
    duration.FromMilliseconds(int(duration_ms))
    status_value = bep.TestStatus.Value(status_name)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    payload = bep.BuildEvent(
        id=bep.BuildEventId(
            test_result=bep.BuildEventId.TestResultId(
                label=label, configuration=bep.BuildEventId.ConfigurationId(id=TEST_CONFIG_ID),
                run=1, shard=0, attempt=1),
        ),
        test_result=bep.TestResult(
            status=status_value,
            test_attempt_start=now_ts(),
            test_attempt_duration=duration,
            test_action_output=test_action_output,
            execution_info=bep.TestResult.ExecutionInfo(
                strategy="remote",
                exit_code=int(exit_code),
                hostname=os.uname().nodename,
            ),
        ),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(test_result:{label}) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(test_result:{label}): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def cmd_test_summary(label, status_name, total_run_count):
    """Sends one TestSummary bazel_event aggregating all runs of a single
    test label -- this is what makes bb-portal's Tests tab show an overall
    pass/fail status per target, separate from the per-run TestResult
    events. Must be called BEFORE `finish`, same reasoning as
    cmd_test_result.
    """
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)

    status_value = bep.TestStatus.Value(status_name)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    payload = bep.BuildEvent(
        id=bep.BuildEventId(
            test_summary=bep.BuildEventId.TestSummaryId(
                label=label, configuration=bep.BuildEventId.ConfigurationId(id=TEST_CONFIG_ID)),
        ),
        test_summary=bep.TestSummary(
            overall_status=status_value,
            total_run_count=int(total_run_count),
            run_count=int(total_run_count),
            shard_count=1,
            first_start_time=now_ts(),
            last_stop_time=now_ts(),
        ),
    )
    req = pbe.PublishBuildToolEventStreamRequest(
        ordered_build_event=pbe.OrderedBuildEvent(
            stream_id=stream_id,
            sequence_number=seq,
            event=be.BuildEvent(
                event_time=now_ts(),
                bazel_event=pack_bazel_event(payload),
            ),
        ),
        project_id=PROJECT_ID,
    )

    errored = None
    try:
        for resp in stub.PublishBuildToolEventStream(iter([req]), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(test_summary:{label}) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        errored = e
        print(f"[bes] PublishBuildToolEventStream(test_summary:{label}): ERROR "
              f"code={e.code()} details={e.details()!r}")

    state["next_tool_seq"] = seq + 1
    save_state(state)
    channel.close()
    return 0 if errored is None else 1


def cmd_finish(success):
    state = load_state()
    invocation_uuid = state["invocation_uuid"]
    build_id = state["build_id"]
    seq = state.get("next_tool_seq", 3)
    opaque_count = state.get("next_opaque_count", 2)

    channel = make_channel()
    stub = pbe_grpc.PublishBuildEventStub(channel)

    result = (bs.BuildStatus.Result.COMMAND_SUCCEEDED if success
              else bs.BuildStatus.Result.COMMAND_FAILED)

    # This Progress event (opaque_count from state -- distinct from
    # cmd_start's opaque_count=1 and any opaque_counts `log` has since
    # consumed) is what actually makes "build finished" show up as log
    # text -- bb-portal stores/orders Progress snippets by opaque_count, so
    # reusing an already-used count here would risk overwriting/conflicting
    # with an earlier snippet instead of appending after it.
    progress_payload = bep.BuildEvent(
        id=bep.BuildEventId(progress=bep.BuildEventId.ProgressId(opaque_count=opaque_count)),
        progress=bep.Progress(
            stdout=("mori rbe_bes_wrapper: build finished "
                    f"({'success' if success else 'failure'})\n"),
        ),
    )

    # --- Build tool event stream: BuildFinished, last_message=True ---
    finished_payload = bep.BuildEvent(
        id=bep.BuildEventId(build_finished=bep.BuildEventId.BuildFinishedId()),
        last_message=True,
        finished=bep.BuildFinished(
            exit_code=bep.BuildFinished.ExitCode(
                name="SUCCESS" if success else "BUILD_FAILURE",
                code=0 if success else 1,
            ),
            finish_time=now_ts(),
        ),
    )
    stream_id = be.StreamId(
        build_id=build_id,
        invocation_id=invocation_uuid,
        component=be.StreamId.BuildComponent.TOOL,
    )
    # Progress (finish-side log text) first, structured BuildFinished
    # (last_message=True) last so it's genuinely the final item in the
    # gRPC stream. bb-portal's bep_completed flag isn't set by receiving
    # this -- see the module docstring -- so ordering here is just about
    # last_message correctness, not a race with the server rejecting the
    # Progress event.
    reqs = [
        pbe.PublishBuildToolEventStreamRequest(
            ordered_build_event=pbe.OrderedBuildEvent(
                stream_id=stream_id,
                sequence_number=seq,
                event=be.BuildEvent(
                    event_time=now_ts(),
                    bazel_event=pack_bazel_event(progress_payload),
                ),
            ),
            project_id=PROJECT_ID,
        ),
        pbe.PublishBuildToolEventStreamRequest(
            ordered_build_event=pbe.OrderedBuildEvent(
                stream_id=stream_id,
                sequence_number=seq + 1,
                event=be.BuildEvent(
                    event_time=now_ts(),
                    bazel_event=pack_bazel_event(finished_payload),
                ),
            ),
            project_id=PROJECT_ID,
        ),
    ]
    try:
        for resp in stub.PublishBuildToolEventStream(iter(reqs), timeout=30):
            print(f"[bes] PublishBuildToolEventStream(finished) ack: "
                  f"invocation={resp.stream_id.invocation_id} seq={resp.sequence_number}")
    except grpc.RpcError as e:
        print(f"[bes] PublishBuildToolEventStream(finished): ERROR "
              f"code={e.code()} details={e.details()!r}")

    # --- Lifecycle: InvocationAttemptFinished, then BuildFinished ---
    inv_finished = pbe.PublishLifecycleEventRequest(
        project_id=PROJECT_ID,
        build_event=pbe.OrderedBuildEvent(
            stream_id=be.StreamId(
                build_id=build_id,
                invocation_id=invocation_uuid,
                component=be.StreamId.BuildComponent.CONTROLLER,
            ),
            sequence_number=3,
            event=be.BuildEvent(
                event_time=now_ts(),
                invocation_attempt_finished=be.BuildEvent.InvocationAttemptFinished(
                    invocation_status=bs.BuildStatus(result=result),
                ),
            ),
        ),
    )
    try:
        resp = stub.PublishLifecycleEvent(inv_finished, timeout=15)
        print(f"[bes] PublishLifecycleEvent(InvocationAttemptFinished): OK, response={resp}")
    except grpc.RpcError as e:
        print(f"[bes] PublishLifecycleEvent(InvocationAttemptFinished): ERROR "
              f"code={e.code()} details={e.details()!r}")

    build_finished = pbe.PublishLifecycleEventRequest(
        project_id=PROJECT_ID,
        build_event=pbe.OrderedBuildEvent(
            stream_id=be.StreamId(
                build_id=build_id,
                invocation_id=invocation_uuid,
                component=be.StreamId.BuildComponent.CONTROLLER,
            ),
            sequence_number=4,
            event=be.BuildEvent(
                event_time=now_ts(),
                build_finished=be.BuildEvent.BuildFinished(
                    status=bs.BuildStatus(result=result),
                ),
            ),
        ),
    )
    try:
        resp = stub.PublishLifecycleEvent(build_finished, timeout=15)
        print(f"[bes] PublishLifecycleEvent(BuildFinished): OK, response={resp}")
        ok = True
    except grpc.RpcError as e:
        print(f"[bes] PublishLifecycleEvent(BuildFinished): ERROR "
              f"code={e.code()} details={e.details()!r}")
        ok = False

    # This was missing before: without it, next_tool_seq/next_opaque_count in
    # the state file stay stale at their pre-finish values, so any later
    # call reusing this same state file (auto_trace_and_profile's `profile`
    # call right after `finish` in the same build run, or a standalone
    # `tools/rbe_build.sh trace` run afterwards) resends an already-consumed
    # sequence number on this StreamId -- the server acks it (no visible
    # error) but silently drops it as a duplicate/out-of-order event, which
    # is why an attached profile never showed up on the portal despite a
    # clean-looking ack. Confirmed: two events were sent here at `seq` and
    # `seq+1`, so the next call must start at `seq+2`.
    state["next_tool_seq"] = seq + 2
    state["next_opaque_count"] = opaque_count + 1
    save_state(state)

    channel.close()
    url = f"https://portal.bb-rbe.amd.com/invocation/{invocation_uuid}"
    print(f"[bes] portal url (unverified rendering): {url}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in (
        "start", "cmdline", "log", "profile", "configuration",
        "target-configured", "target-completed", "test-result", "test-summary", "finish",
    ):
        print(__doc__)
        sys.exit(2)
    if sys.argv[1] == "start":
        sys.exit(cmd_start())
    elif sys.argv[1] == "cmdline":
        if len(sys.argv) < 3:
            print(__doc__)
            sys.exit(2)
        sys.exit(cmd_cmdline(sys.argv[2:]))
    elif sys.argv[1] == "log":
        if len(sys.argv) != 3:
            print(__doc__)
            sys.exit(2)
        sys.exit(cmd_log(sys.argv[2]))
    elif sys.argv[1] == "profile":
        if len(sys.argv) != 3:
            print(__doc__)
            sys.exit(2)
        sys.exit(cmd_profile(sys.argv[2]))
    elif sys.argv[1] == "configuration":
        sys.exit(cmd_configuration())
    elif sys.argv[1] == "target-completed":
        if len(sys.argv) != 4:
            print(__doc__)
            sys.exit(2)
        sys.exit(cmd_target_completed(sys.argv[2], sys.argv[3].lower() in ("1", "true", "yes")))
    elif sys.argv[1] == "target-configured":
        if len(sys.argv) not in (3, 4):
            print(__doc__)
            sys.exit(2)
        kind = sys.argv[3] if len(sys.argv) == 4 else "test"
        sys.exit(cmd_target_configured(sys.argv[2], kind))
    elif sys.argv[1] == "test-result":
        if len(sys.argv) not in (6, 7):
            print(__doc__)
            sys.exit(2)
        log_path = sys.argv[6] if len(sys.argv) == 7 else None
        sys.exit(cmd_test_result(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], log_path))
    elif sys.argv[1] == "test-summary":
        if len(sys.argv) != 5:
            print(__doc__)
            sys.exit(2)
        sys.exit(cmd_test_summary(sys.argv[2], sys.argv[3], sys.argv[4]))
    else:
        success = "--failure" not in sys.argv[2:]
        sys.exit(cmd_finish(success))
